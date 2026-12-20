# SPDX-License-Identifier: AGPL-3.0-only
"""Evaluate the torch-free detector on frozen labels and save reusable records."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.evaluation.bootstrap import ap_weighted, bootstrap
from src.evaluation.records import read_records, save_records
from src.inference.onnx_detector import OnnxDetector
from src.inference.export import digest, read_image

CLASSES = ("D00", "D10", "D20", "D40")


def match_detections(gt_boxes, gt_cls, predictions):
    thresholds = np.linspace(0.5, 0.95, 10)
    correct = np.zeros((len(predictions), len(thresholds)), dtype=np.int8)
    if not len(gt_boxes) or not len(predictions):
        return correct
    boxes = predictions[:, :4]
    intersection = np.maximum(np.minimum(gt_boxes[:, None, 2:], boxes[:, 2:]) -
                              np.maximum(gt_boxes[:, None, :2], boxes[:, :2]), 0).prod(2)
    gt_area = np.maximum(gt_boxes[:, 2:] - gt_boxes[:, :2], 0).prod(1)
    pred_area = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1)
    iou = intersection / np.maximum(gt_area[:, None] + pred_area - intersection, 1e-7)
    iou *= gt_cls[:, None] == predictions[:, 5]
    matched = np.zeros((len(gt_boxes), len(thresholds)), dtype=bool)
    columns = np.arange(len(thresholds))
    for j in np.flatnonzero((iou >= thresholds.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        hits = available[k, columns] >= thresholds
        correct[j] = hits
        matched[k, columns] |= hits
    return correct


def summarize(records_path, config):
    with np.load(records_path, allow_pickle=False) as data:
        classes = {}
        for code, name in enumerate(CLASSES):
            count = int((data["gt_cls"] == code).sum())
            indices = np.flatnonzero(data["pred_cls"] == code)
            indices = indices[np.argsort(-data["conf"][indices], kind="stable")]
            tp = data["tp"][indices]
            ap = [ap_weighted(tp[:, level], np.ones(len(indices), dtype=int), count) for level in range(10)]
            row = {"instances": count, "ap50": float(ap[0]), "ap50_95": float(np.mean(ap))}
            if name == "D10":
                row["warning"] = "insufficient data, do not compare models on it"
            classes[name] = row
    cluster, draws = bootstrap(records_path, config["bootstrap_draws"], config["bootstrap_seed"],
                               Path("data/prepared/similarity_groups.json"))
    image, image_draws = bootstrap(records_path, config["bootstrap_draws"], config["bootstrap_seed"])
    return {"classes": classes, **{name: row["point"] for name, row in cluster["metrics"].items()},
            "cluster": cluster, "image": image}, draws, image_draws


def evaluate(graph, reference_records, output, config, split):
    graph_hash = digest(graph)
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "image_records.npz"
    ledger = output / "evaluation.json"
    if ledger.exists():
        state = json.loads(ledger.read_text())
        if state["graph_sha256"] != graph_hash or state["reference_sha256"] != digest(reference_records):
            raise RuntimeError("Evaluation artifact identity mismatch")
        if state["status"] != "completed":
            raise RuntimeError("Evaluation already started. Inspect the saved artifacts before proceeding.")
    else:
        state = {"graph_sha256": graph_hash, "reference_sha256": digest(reference_records), "split": split,
                 "status": "started"}
        with ledger.open("x", encoding="utf-8") as stream:
            json.dump(state, stream)
        detector = OnnxDetector(graph, config)
        cv2.setNumThreads(1)
        records = []
        for record in read_records(reference_records):
            image = read_image(Path("data/prepared/images/India") / record["name"])
            if tuple(image.shape[:2]) != tuple(record["shape"]):
                raise ValueError(f"Image shape mismatch for {record['name']}")
            pred = detector.predict(image)
            records.append({**record, "pred_boxes": pred[:, :4], "pred_cls": pred[:, 5].astype(np.int16),
                            "conf": pred[:, 4], "tp": match_detections(record["gt_boxes"], record["gt_cls"], pred)})
            if len(records) % 200 == 0:
                print(f"{split}: {len(records)} images", flush=True)
        save_records(records_path, records)
        state["status"] = "completed"
        ledger.write_text(json.dumps(state, indent=2), encoding="utf-8")
    summary, draws, image_draws = summarize(records_path, config)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.save(output / "bootstrap_draws.npy", draws)
    np.save(output / "image_bootstrap_draws.npy", image_draws)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    args = parser.parse_args()
    evaluate(args.graph, args.reference, args.output, yaml.safe_load(Path("configs/phase4.yaml").read_text()), args.split)
