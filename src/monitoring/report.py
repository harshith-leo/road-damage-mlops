# SPDX-License-Identifier: AGPL-3.0-only
"""Produce a drift report on prediction metadata and selected serving-mode confidences."""
import argparse
import json
from pathlib import Path

from src.monitoring.drift import compare
from src.monitoring.statistics import FEATURES
from src.monitoring.reference import columns
from src.storage.store import Store
import yaml


def report_window(reference, input_columns, confidence_columns, image_count, confidence_image_count, mode):
    config = reference["config"]
    return {"images": image_count, "mode": mode, "reference_version": reference["version"],
            "model_version": reference["model"]["model_version"], "min_window_images": config["min_window_images"],
            "input_target": compare(reference["input"]["India"], input_columns, config, image_count),
            "input_combined": compare(reference["input"]["combined"], input_columns, {**config, "required_flags": 1}, image_count),
            "confidence_proxy": compare(reference["confidence"][mode], confidence_columns, {**config, "required_flags": config.get("confidence_required_flags", 1)}, confidence_image_count)}


def from_database(store, reference, window, mode):
    with store.connect() as db:
        rows = db.execute("SELECT * FROM predictions WHERE model_version=? ORDER BY timestamp DESC LIMIT ?",
                          (reference["model"]["model_version"], window)).fetchall()
        eligible = db.execute("SELECT * FROM predictions WHERE model_version=? AND mode=? AND confidence_override IS NULL ORDER BY timestamp DESC",
                              (reference["model"]["model_version"], mode))
        matching = []
        for row in eligible:
            if json.loads(row["thresholds"]) == reference["operating_points"][mode]:
                matching.append(row)
                if len(matching) == window:
                    break
        confidence = []
        for row in matching:
            confidence.extend(r[0] for r in db.execute("SELECT confidence FROM detections WHERE prediction_id=?", (row["id"],)))
    return report_window(reference, columns(rows, FEATURES), {"confidence": confidence,
                         "detections_per_image": [row["n_detections"] for row in matching]}, len(rows), len(matching), mode)


def render_reports(batches, output):
    first = next(iter(batches.values()))
    lines = ["# Drift report", "", f"Reference {first['reference_version']}, model {first['model_version']}, minimum window {first['min_window_images']} images.", "", "The target input alert compares with the India stratum of the combined training reference. Pooled combined PSI is a composition diagnostic, independent of the target alert. Confidence drift without labels is only a proxy signal. Confidence comparisons use matching frozen operating thresholds.", "",
             "| Window | Images | Target input alert | Pooled composition diagnostic | Confidence proxy |", "|---|---:|---|---|---|"]
    for name, result in batches.items():
        lines.append(f"| {name} | {result['images']} | {result['input_target']['status']} | {'difference' if result['input_combined']['status'] == 'shifted' else result['input_combined']['status']} | {result['confidence_proxy']['status']} |")

    for name, result in batches.items():
        lines.extend(["", f"## {name}", "", "| Comparison | Feature | PSI | Threshold | Flag |", "|---|---|---:|---:|---|"])
        for group in ("input_target", "input_combined", "confidence_proxy"):
            for feature, row in result[group]["features"].items():
                if "psi" in row:
                    lines.append(f"| {group} | {feature} | {row['psi']:.3f} | {row['threshold']:.3f} | {'yes' if row['flagged'] else 'no'} |")
                else:
                    lines.append(f"| {group} | {feature} | - | - | insufficient data |")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines)+"\n", encoding="utf-8")
    output.with_suffix(".json").write_text(json.dumps(batches, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--mode", choices=("balanced", "review"), default="balanced")
    parser.add_argument("--output", type=Path, default=Path("runs/service/drift_report.md"))
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/api.yaml").read_text())
    reference = json.loads(Path("reports/phase6/drift_reference.json").read_text())
    window = reference["config"]["window_images"]
    if args.window is not None and args.window != window:
        parser.error(f"Window must equal the calibrated size {window}")
    store = Store(config["demo_database_path" if config["public_demo"] else "database_path"])
    render_reports({"recent predictions": from_database(store, reference, window, args.mode)}, args.output)
