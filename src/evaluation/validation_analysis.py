# SPDX-License-Identifier: AGPL-3.0-only
"""Evaluate the Phase 2 checkpoint on validation only and audit pothole errors."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("runs/ultralytics_config").resolve()))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import yaml
from ultralytics import YOLO

from src.evaluation.bootstrap import bootstrap
from src.evaluation.capture import CaptureValidator, read_records
from src.evaluation.potholes import analyze, plt
from src.training.metrics import summarize_metrics


def run(config_path):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    provenance = json.loads(Path("reports/phase2/baseline_provenance.json").read_text())
    view = Path("runs/phase2/views") / f"{provenance['data_hash']}_baseline"
    dataset = view / "train.yaml"
    if "test" in yaml.safe_load(dataset.read_text()):
        raise RuntimeError("Validation-only analysis requires a dataset YAML without test")
    checkpoint = Path("runs/phase2/baseline/weights/best.pt")
    classes = list(provenance["frozen_counts"]["val"])
    expected = provenance["frozen_counts"]["val"]
    output = Path("runs/phase3/validation_analysis")
    previews = Path("reports/previews/phase3_d40")
    reports = Path("reports/phase3")
    reports.mkdir(parents=True, exist_ok=True)
    results = {}
    for size in config["validation_sizes"]:
        name = f"baseline_{size}"
        directory = output / name
        metrics_path = directory / "metrics.json"
        records_path = directory / "image_records.npz"
        if metrics_path.exists() and records_path.exists():
            metrics = json.loads(metrics_path.read_text())
        else:
            model = YOLO(str(checkpoint))
            result = model.val(validator=CaptureValidator, data=str(dataset.resolve()), split="val",
                               imgsz=size, batch=config["validation_batch"], device=0, workers=2,
                               conf=config["conf_floor"], iou=config["nms_iou"], max_det=config["max_det"],
                               plots=True, save_json=False, project=str(output.resolve()), name=name, exist_ok=True)
            actual = {code:int(result.nt_per_class[i]) for i,code in enumerate(classes)}
            if actual != expected:
                raise RuntimeError(f"Validation counts mismatch: {actual}")
            metrics = summarize_metrics(result,classes,actual)
            metrics["end2end"] = bool(model.model.end2end)
            metrics_path.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
        intervals, samples = bootstrap(records_path, config["bootstrap_draws"], config["bootstrap_seed"],
                                       Path("data/prepared/similarity_groups.json"))
        image_intervals, image_samples = bootstrap(records_path, config["bootstrap_draws"], config["bootstrap_seed"])
        intervals["image_level"] = image_intervals
        for key, values in intervals["metrics"].items():
            if abs(values["point"] - metrics[key]) > 1e-6:
                raise RuntimeError(f"Bootstrap point estimate differs from official {key}: {values['point']} vs {metrics[key]}")
        np_path = directory / "bootstrap_draws.npy"
        import numpy as np
        np.save(np_path,samples)
        np.save(directory / "image_bootstrap_draws.npy", image_samples)
        error = analyze(read_records(records_path),config,previews,view/"images/India",size)
        results[str(size)] = {"metrics":metrics,"bootstrap":intervals,"pothole":error}
        (reports/"baseline_validation_analysis.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
        print(f"Validation {size}: mAP50-95_3={metrics['map50_95_3']:.4f}, D40 F2 point {error['recall_favouring']}",flush=True)
    fig, ax = plt.subplots(figsize=(7,5))
    for size, result in results.items():
        rows = result["pothole"]["grid"]
        ax.plot([row["recall"] for row in rows],[row["precision"] for row in rows],label=f"{size} px")
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="D40 recall",ylabel="D40 precision",
           title="Pothole precision-recall on India validation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports/"d40_validation_pr.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=Path("configs/phase3.yaml"))
    run(parser.parse_args().config)
