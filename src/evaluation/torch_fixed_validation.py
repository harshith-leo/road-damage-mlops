# SPDX-License-Identifier: AGPL-3.0-only
"""Validate the chosen PyTorch checkpoint on the exact fixed-shape CPU input."""
import json
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

from src.evaluation.capture import CaptureValidator
from src.training.metrics import summarize_metrics
from src.training.train import provenance


def run():
    torch.set_num_threads(4)
    selected = json.loads(Path("reports/phase3/selection.json").read_text())["selected"]
    config = yaml.safe_load(Path(f"configs/phase3_experiments/{selected}.yaml").read_text(encoding="utf-8-sig"))
    classes, counts, digest = provenance(config)
    view = Path("runs/phase3/views") / f"{digest}_{selected}"
    model = YOLO(str(Path("runs/phase3") / selected / "weights/best.pt"))
    settings = {"device": "cpu", "rect": False, "imgsz": 640, "conf": .001, "iou": .7, "max_det": 300,
                "batch": 8, "workers": 0}
    result = model.val(validator=CaptureValidator, data=str((view / "train.yaml").resolve()), split="val",
                       **settings, plots=False, project="runs/phase4", name="torch-fixed640-validation", exist_ok=True)
    summary = summarize_metrics(result, classes, counts["val"])
    summary["settings"] = settings
    Path("reports/phase4/torch_fixed640_validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    run()
