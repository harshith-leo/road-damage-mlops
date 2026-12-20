# SPDX-License-Identifier: AGPL-3.0-only
"""Build immutable reference distributions from combined train and saved validation predictions."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.monitoring.statistics import FEATURES, image_statistics
from src.monitoring.drift import histogram_reference, psi
from src.evaluation.records import read_records, verify_manifest_records

ROOT = Path("data/prepared")
REPORT = Path("reports/phase6/drift_reference_v1.json")


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_stats(manifest):
    rows = []
    for line in manifest.read_text().splitlines():
        relative = Path(line)
        image = cv2.imread(str(ROOT / relative))
        if image is None:
            raise ValueError(f"Unreadable image: {relative}")
        rows.append({"country": relative.parts[1], **image_statistics(image)})
    return rows


def columns(rows, names):
    return {name: [row[name] for row in rows] for name in names}


def confidence_columns(records, thresholds, classes):
    scores, detections = [], []
    minimum = np.array([thresholds[code] for code in classes])
    for row in records:
        selected = row["conf"][row["conf"] >= minimum[row["pred_cls"].astype(int)]]
        scores.extend(map(float, selected))
        detections.append(len(selected))
    return {"confidence": scores, "detections_per_image": detections}


def run():
    config = yaml.safe_load(Path("configs/monitoring.yaml").read_text(encoding="utf-8-sig"))
    model = yaml.safe_load(Path("configs/model.yaml").read_text())
    inference = yaml.safe_load(Path("configs/inference.yaml").read_text())
    pointer = yaml.safe_load(Path("data/prepared.dvc").read_text())
    if pointer["outs"][0]["md5"] != model["dvc_hash"]:
        raise RuntimeError("Frozen data provenance mismatch")
    cv2.setNumThreads(1)
    train_manifest = ROOT / "combined_train.txt"
    val_manifest = ROOT / "india_val.txt"
    rows = manifest_stats(train_manifest)
    validation = manifest_stats(val_manifest)
    val_columns = columns(validation, FEATURES)
    by_country = {country: [row for row in rows if row["country"] == country] for country in sorted({row["country"] for row in rows})}
    references = {}
    for name, group in {"combined": rows, **by_country}.items():
        references[name] = {feature: histogram_reference(values, config["psi_bins"]) for feature, values in columns(group, FEATURES).items()}
    # India validation can differ from India training due to the leakage-aware groups.
    # Account for this expected shift without accessing the test distribution.
    for feature, baseline in references["India"].items():
        baseline["validation_psi"] = psi(baseline, val_columns[feature], config["psi_smoothing"])
        baseline["alert_threshold"] = max(config["psi_threshold"], 2 * baseline["validation_psi"])
    records_path = Path("runs/phase4/final/fp32/val/image_records.npz")
    ledger = json.loads((records_path.parent / "evaluation.json").read_text())
    if ledger["status"] != "completed" or ledger["graph_sha256"] != model["onnx_sha256"]:
        raise RuntimeError("Validation records model provenance mismatch")
    verify_manifest_records(records_path, val_manifest)
    records = read_records(records_path)
    confidence = {}
    for mode, thresholds in inference["operating_points"].items():
        confidence[mode] = {feature: histogram_reference(values, config["psi_bins"]) for feature, values in confidence_columns(records, thresholds, inference["classes"]).items()}
    report = {"version": "phase6-v1", "model": model, "train_manifest_sha256": hash_file(train_manifest),
              "validation_manifest_sha256": hash_file(val_manifest), "validation_records_sha256": hash_file(records_path),
              "train_images": len(rows), "country_images": {country: len(group) for country, group in by_country.items()},
              "validation_images": len(records), "config": config, "operating_points": inference["operating_points"],
              "input": references, "confidence": confidence}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"train_images": len(rows), "country_images": report["country_images"], "India_thresholds": {k:v["alert_threshold"] for k,v in references["India"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    run()
