"""Unlabelled input corruption demo using frozen India test images and stored original predictions."""
import json
import hashlib
from pathlib import Path
import random

import cv2
import numpy as np
import yaml

from src.evaluation.records import read_records, verify_manifest_records
from src.inference.onnx_detector import OnnxDetector
from src.monitoring.reference import ROOT, columns, confidence_columns, hash_file
from src.monitoring.report import report_window, render_reports
from src.monitoring.statistics import FEATURES, image_statistics


def corrupt(image, kind, strength, rng):
    if kind == "darkening":
        return np.clip(image.astype(np.float32) * strength, 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), strength)
    if kind == "noise":
        return np.clip(image.astype(np.float32) + rng.normal(0, strength, image.shape), 0, 255).astype(np.uint8)
    if kind == "downscaling":
        return cv2.resize(image, None, fx=strength, fy=strength, interpolation=cv2.INTER_AREA)
    raise ValueError(kind)


def run():
    reference = json.loads(Path("reports/phase6/drift_reference.json").read_text())
    config = reference["config"]
    inference = yaml.safe_load(Path("configs/inference.yaml").read_text())
    if hash_file(inference["model_path"]) != reference["model"]["onnx_sha256"]:
        raise RuntimeError("Model hash mismatch")
    detector = OnnxDetector(inference["model_path"], inference)
    cv2.setNumThreads(1)
    manifest = ROOT / "india_test.txt"
    paths = [ROOT / line for line in manifest.read_text().splitlines() if line]
    sample = random.Random(config["seed"]).sample(paths, config["demo_images"])
    records_path = Path("runs/phase4/final/fp32/test/image_records.npz")
    verify_manifest_records(records_path, manifest)
    saved = {row["name"]: row for row in read_records(records_path)}
    images = [cv2.imread(str(path)) for path in sample]
    if any(image is None for image in images):
        raise RuntimeError("Missing test image")
    modes, classes = reference["operating_points"], inference["classes"]
    mode = "balanced"
    batches = {}
    normal_stats = columns([image_statistics(image) for image in images], FEATURES)
    normal_confidence = confidence_columns([saved[path.name] for path in sample], modes[mode], classes)
    batches["normal India test"] = report_window(reference, normal_stats, normal_confidence, len(images), len(images), mode)
    for kind, strengths in config["corruptions"].items():
        for strength in strengths:
            rng = np.random.default_rng(config["seed"])
            stats, confidence, counts = [], [], []
            for image in images:
                changed = corrupt(image, kind, strength, rng)
                stats.append(image_statistics(changed))
                predictions = detector.predict(changed, mode=mode)
                confidence.extend(map(float, predictions[:, 4]))
                counts.append(len(predictions))
            key = f"{kind} {strength}"
            batches[key] = report_window(reference, columns(stats, FEATURES), {"confidence": confidence, "detections_per_image": counts}, len(images), len(images), mode)
            print(key, batches[key]["input_target"]["status"], flush=True)
    batches["short window"] = report_window(reference, {k:v[:20] for k,v in normal_stats.items()}, {"confidence": [], "detections_per_image": []}, 20, 20, mode)
    render_reports(batches, Path("reports/phase6/drift_demo.md"))
    details = {"reference_sha256": hash_file("reports/phase6/drift_reference.json"),
               "test_manifest_sha256": hash_file(manifest), "original_records_sha256": hash_file(records_path),
               "sample_sha256": hashlib.sha256("\n".join(path.name for path in sample).encode()).hexdigest(),
               "seed": config["seed"], "images": len(sample), "corruptions": config["corruptions"], "mode": mode}
    Path("reports/phase6/drift_demo_provenance.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print("normal", batches["normal India test"]["input_target"]["status"], flush=True)


if __name__ == "__main__":
    run()
