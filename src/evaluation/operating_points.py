# SPDX-License-Identifier: AGPL-3.0-only
"""Fit operating points on saved validation records and replay them on test."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.evaluation.onnx_eval import CLASSES


def curve(data, code):
    count = int((data["gt_cls"] == code).sum())
    indices = np.flatnonzero(data["pred_cls"] == code)
    indices = indices[np.argsort(-data["conf"][indices], kind="stable")]
    scores = data["conf"][indices]
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True]) if len(scores) else np.array([], dtype=int)
    tp = np.r_[0, data["tp"][indices, 0].cumsum()[ends]]
    fp = np.r_[0, ends + 1] - tp
    threshold = np.r_[1., scores[ends]]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(count, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    return {"threshold": threshold, "precision": precision, "recall": recall, "f1": f1, "f2": f2,
            "tp": tp, "fp": fp, "instances": count, "images": len(data["names"])}


def metrics_at(data, code, threshold):
    count = int((data["gt_cls"] == code).sum())
    selected = (data["pred_cls"] == code) & (data["conf"] >= threshold)
    tp = int(data["tp"][selected, 0].sum())
    fp = int(selected.sum()) - tp
    p, r = tp / max(tp + fp, 1), tp / max(count, 1)
    result = {"threshold": float(threshold), "instances": count, "tp": tp, "fp": fp, "fn": count - tp,
              "precision": p, "recall": r, "f1": 2*p*r / max(p+r, 1e-12), "fp_per_image": fp / len(data["names"])}
    if code == 1:
        result["warning"] = "insufficient data, do not compare models on it"
    return result


def operating_points(val_path, test_path, report, config_path):
    report.mkdir(parents=True, exist_ok=True)
    points = {"balanced": {}, "review": {}}
    results = {"val": {}, "test": {}}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    with np.load(val_path, allow_pickle=False) as val:
        for index, code in enumerate(CLASSES):
            values = curve(val, index)
            balanced = int(np.argmax(values["f1"]))
            eligible = values["threshold"] <= values["threshold"][balanced]
            review = int(np.argmax(np.where(eligible, values["f2"], -1)))
            for name, position in (("balanced", balanced), ("review", review)):
                points[name][code] = float(values["threshold"][position])
            axes[0, 0].plot(values["recall"], values["precision"], label=code)
            axes[0, 1].plot(values["threshold"], values["f1"], label=code)
            axes[1, 0].plot(values["threshold"], values["recall"], label=code)
            axes[1, 1].plot(values["threshold"], values["precision"], label=code)
        for name, thresholds in points.items():
            results["val"][name] = {code: metrics_at(val, index, thresholds[code]) for index, code in enumerate(CLASSES)}
    for ax, labels in zip(axes.ravel(), (("Recall", "Precision"), ("Confidence", "F1"), ("Confidence", "Recall"), ("Confidence", "Precision"))):
        ax.set(xlabel=labels[0], ylabel=labels[1], xlim=(0, 1), ylim=(0, 1))
        ax.legend()
    fig.suptitle("Validation only — IoU 0.50; D10: 8 instances, insufficient data, do not compare models on it", fontsize=10)
    fig.tight_layout()
    fig.savefig(report / "validation_operating_curves.png", dpi=140)
    plt.close(fig)
    # Freeze thresholds in the serving config before opening test records.
    config = {"model_path": "models/road_damage.onnx", "imgsz": 640, "threads": 4, "confidence": 0.001, "nms_iou": 0.7, "max_det": 300,
              "classes": list(CLASSES), "operating_point": "balanced", "operating_points": points}
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with np.load(test_path, allow_pickle=False) as test:
        for name, thresholds in points.items():
            results["test"][name] = {code: metrics_at(test, index, thresholds[code]) for index, code in enumerate(CLASSES)}
    document = {"rule": "Balanced maximizes F1 per class; review maximizes F2 at confidence no higher than balanced. IoU 0.50.",
                "validation_records": str(val_path), "test_records": str(test_path), "operating_points": points, **results}
    (report / "operating_points.json").write_text(json.dumps(document, indent=2), encoding="utf-8")
    lines = ["# Operating points", "", document["rule"], "", "Test numbers are descriptive and use saved records, without additional inference."]
    for split in ("val", "test"):
        lines.extend(["", f"## {split}", "", "| Point | Class | Instances | Threshold | Precision | Recall | F1 | False positives/image |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for name, rows in results[split].items():
            for code, row in rows.items():
                label = code + (" (insufficient data, do not compare models on it)" if code == "D10" else "")
                lines.append(f"| {name} | {label} | {row['instances']} | {row['threshold']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['fp_per_image']:.4f} |")
    (report / "operating_points.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    operating_points(args.validation, args.test, Path("reports/phase3"), Path("configs/inference.yaml"))
