# SPDX-License-Identifier: AGPL-3.0-only
"""Validation-selected YOLO baseline with manual MLflow tracking."""
import argparse
from hashlib import sha256
import json
import importlib.metadata
import os
from pathlib import Path
import subprocess

# Isolate Ultralytics settings and avoid auto-installation of dependencies.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("runs/ultralytics_config").resolve()))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import mlflow
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import SETTINGS
import yaml

from src.training.data import copy_split, dataset_yaml, manifest_paths, training_view
from src.training.metrics import flatten_metrics, summarize_metrics


class ValidationTrainer(DetectionTrainer):
    """Select checkpoints and stop using three-class validation mAP50-95."""

    def validate(self):
        prior_best = self.best_fitness
        metrics, _ = super().validate()
        if metrics is None:
            return None, None
        classes = list(self.data["names"].values())
        counts = {code: int(self.validator.metrics.nt_per_class[i]) for i, code in enumerate(classes)}
        summary = summarize_metrics(self.validator.metrics, classes, counts)
        fitness = summary["map50_95_3"]
        if fitness is None:
            raise RuntimeError("Validation must contain each of D00, D20 and D40")
        self.best_fitness = fitness if prior_best is None else max(prior_best, fitness)
        metrics["metrics/mAP50_3(B)"] = summary["map50_3"]
        metrics["metrics/mAP50-95_3(B)"] = fitness
        return metrics, fitness


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def provenance(config):
    pointer = yaml.safe_load(Path(config["data_pointer"]).read_text())
    tag_pointer = yaml.safe_load(git("show", f"{config['dataset_tag']}:{config['data_pointer']}"))
    digest = pointer["outs"][0]["md5"]
    if digest != tag_pointer["outs"][0]["md5"]:
        raise RuntimeError("DVC pointer differs from the frozen dataset tag")
    report = json.loads(Path(config["data_report"]).read_text())
    classes = ["D00", "D10", "D20", "D40"]
    counts = {split: {code: int(stats["instances"][code]) for code in classes}
              for split, stats in report["india_splits"].items()}
    return classes, counts, digest


def training_country_counts(config, frozen):
    report = json.loads(Path(config["data_report"]).read_text())
    data_config = yaml.safe_load(Path(config.get("data_config", "configs/data.yaml")).read_text(encoding="utf-8-sig"))
    scope = config.get("scope", "india")
    if scope not in ("india", "combined"):
        raise ValueError(f"Unknown training scope: {scope}")
    countries = data_config["countries"] if scope == "india" else data_config["experiment_countries"]
    expected = {country: (frozen["train"] if country == data_config["holdout_country"]
                          else report["unique_by_country"][country]["instances"])
                for country in countries}
    paths = manifest_paths(Path(config["data_root"]), "train", scope)
    root = Path(config["data_root"])
    if scope == "combined":
        for split in ("val", "test"):
            heldout = manifest_paths(root, split)
            combined = [Path(line) for line in (root / f"combined_{split}.txt").read_text().splitlines() if line]
            if heldout != combined or any(path.parts[1] != "India" for path in heldout) or set(paths).intersection(heldout):
                raise RuntimeError(f"Combined {split} manifest violates India holdout isolation")
    actual_countries = {path.parts[1] for path in paths}
    if actual_countries != set(countries):
        raise RuntimeError("Training manifest differs from configured countries")
    return expected



def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def check_counts(metrics, classes, expected):
    actual = {code: int(metrics.nt_per_class[i]) for i, code in enumerate(classes)}
    if actual != expected:
        raise RuntimeError(f"Validation label counts differ from manifest counts: {actual} vs {expected}")


def log_artifacts(directory, artifact_path):
    # Local MLflow artifacts may include visualizations; never commit them to Git.
    for path in directory.iterdir():
        if path.is_file() and path.suffix in {".png", ".jpg", ".csv", ".yaml", ".json"}:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
    for path in (directory / "weights").glob("best.pt"):
        mlflow.log_artifact(str(path), artifact_path="weights")


def evaluate_test_once(checkpoint, config, view, classes, counts, digest, run_dir):
    checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
    ledger = Path(config.get("test_ledger_root", "runs/phase2/test_evaluations")) / f"{digest}_{checkpoint_hash}.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    if ledger.exists():
        result = json.loads(ledger.read_text())
        if result.get("status") != "completed":
            raise RuntimeError(f"Test evaluation already started for this checkpoint: {ledger}")
        return result["metrics"]
    # Exclusive creation prevents duplicate evaluation of the same checkpoint and dataset.
    with ledger.open("x", encoding="utf-8") as stream:
        json.dump({"status": "started", "checkpoint_sha256": checkpoint_hash}, stream)
    try:
        root = Path(config["data_root"])
        actual = copy_split(root, view, "test", manifest_paths(root, "test"), classes)
        if actual != counts:
            raise RuntimeError("Test label counts differ from frozen dataset")
        data = dataset_yaml(view, classes, include_test=True)
        model = YOLO(str(checkpoint))
        validator_kwargs = {}
        if config.get("bootstrap_draws"):
            from src.evaluation.capture import CaptureValidator
            validator_kwargs["validator"] = CaptureValidator
        result = model.val(data=str(data), split="test", imgsz=config["imgsz"],
                           batch=config["batch"], device=config["device"], workers=config["workers"],
                           conf=config["conf"], iou=config["iou"], max_det=config["max_det"],
                           plots=True, save_json=False, project=str(run_dir), name="test", exist_ok=True, **validator_kwargs)
        evaluated_counts = {code: int(result.nt_per_class[i]) for i, code in enumerate(classes)}
        summary = summarize_metrics(result, classes, evaluated_counts)
        if evaluated_counts != counts:
            summary["count_mismatch"] = {"expected": counts, "evaluated": evaluated_counts}
            print(f"Test evaluation count mismatch: {summary['count_mismatch']}", flush=True)
        # Persist the test result immediately, before further offline computations.
        write_json(ledger, {"status": "completed", "checkpoint_sha256": checkpoint_hash, "metrics": summary})
        write_json(run_dir / "test_metrics.json", summary)
        return summary
    except BaseException:
        # A failed attempt stays marked; do not silently re-evaluate the holdout.
        raise


def run(config_path, mode, name, resume=False):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    classes, frozen_counts, digest = provenance(config)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; run scripts/check_env.py")
    settings = ("mlflow", "clearml", "comet", "dvc", "raytune", "tensorboard", "wandb", "sync")
    for key in settings:
        if key in SETTINGS:
            dict.__setitem__(SETTINGS, key, False)  # process-local, no global settings mutation
    run_dir = (Path(config["runs_root"]) / name).resolve()
    metadata_path = run_dir / "run.json"
    if resume and not metadata_path.exists():
        raise FileNotFoundError(metadata_path)
    if not resume and metadata_path.exists():
        raise FileExistsError(f"Run already exists: {run_dir}. Choose a new name or --resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    view = (Path(config["runs_root"]) / "views" / f"{digest}_{name}").resolve()
    data, actual_counts = training_view(config, view, classes, mode)
    country_counts = training_country_counts(config, frozen_counts)
    expected_train = {code: sum(counts.get(code, 0) for counts in country_counts.values()) for code in classes}
    if mode in ("full", "probe") and (actual_counts["train"] != expected_train or actual_counts["val"] != frozen_counts["val"]):
        raise RuntimeError("Training view differs from frozen dataset counts")
    mlflow.set_tracking_uri(f"sqlite:///{Path(config['tracking']['database']).resolve().as_posix()}")
    mlflow.set_experiment(config["tracking"]["experiment"])
    mlflow.autolog(disable=True)
    last_checkpoint = run_dir / "weights" / "last.pt"
    resume_weights = resume and last_checkpoint.is_file()
    if resume and not resume_weights and (run_dir / "results.csv").exists():
        raise RuntimeError("Training history exists but last checkpoint is missing")
    checkpoint = last_checkpoint if resume_weights else Path(config["model"])
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    old = json.loads(metadata_path.read_text()) if resume else None
    if old and (old["data_hash"] != digest or old["mode"] != mode or old.get("scope", "india") != config.get("scope", "india") or old.get("config_sha256", sha256(config_path.read_bytes()).hexdigest()) != sha256(config_path.read_bytes()).hexdigest()):
        raise RuntimeError("Resume metadata differs from requested run")
    with mlflow.start_run(run_id=old["mlflow_run_id"] if old else None, run_name=None if old else name) as active:
        commit = old["git_commit"] if old else git("rev-parse", "HEAD")
        metadata = {"mlflow_run_id": active.info.run_id, "git_commit": commit,
                    "dataset_tag": config["dataset_tag"], "data_hash": digest, "mode": mode, "scope": config.get("scope", "india"),
                    "country_train_counts": country_counts, "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
                    "frozen_counts": frozen_counts, "actual_train_val_counts": actual_counts}
        write_json(metadata_path, metadata)
        mlflow.log_params({"dataset_tag": config["dataset_tag"], "dvc_hash": digest, "git_commit": commit,
                           "mode": mode, "scope": config.get("scope", "india"), "model": config["model"], "head_end2end": config["end2end"],
                           "checkpoint_selection": "validation_mAP50_95_3",
                           **{k: config[k] for k in ("seed", "imgsz", "batch", "amp", "workers",
                                                     "patience", "optimizer", "lr0", "lrf", "conf", "iou", "max_det")},
                           "epochs": config["smoke"]["epochs"] if mode == "smoke" else config["epochs"],
                           **{f"frozen_{split}_{code}_instances": n for split, counts in frozen_counts.items()
                              for code, n in counts.items()},
                           **{f"train_{country}_{code}_instances": n for country, counts in country_counts.items() for code, n in counts.items()},
                           **{f"actual_{split}_{code}_instances": n for split, counts in actual_counts.items()
                              for code, n in counts.items()}})
        mlflow.log_artifact(str(config_path), artifact_path="config")
        mlflow.log_artifact(str(data), artifact_path="dataset")
        mlflow.log_params({"pretrained_sha256": sha256(Path(config["model"]).read_bytes()).hexdigest(),
                           **{f"{package}_version": importlib.metadata.version(package)
                              for package in ("ultralytics", "torch", "torchvision", "mlflow")}})
        mlflow.log_dict(metadata, "provenance.json")
        mlflow.set_tag("D10_policy", "insufficient data, do not compare models on it")
        model = YOLO(str(checkpoint))
        if not resume_weights:
            model.model.yaml["end2end"] = config["end2end"]

        def log_epoch(trainer):
            check_counts(trainer.validator.metrics, classes, actual_counts["val"])
            summary = summarize_metrics(trainer.validator.metrics, classes, actual_counts["val"])
            loss = {key: float(value) for key, value in trainer.label_loss_items(trainer.tloss).items()}
            metrics = {**flatten_metrics(summary, "val"), **loss,
                       "val/selection_fitness": float(trainer.fitness),
                       **{key: float(value) for key, value in trainer.lr.items()}}
            mlflow.log_metrics(metrics, step=trainer.epoch + 1)
            print(f"MLflow epoch {trainer.epoch + 1}: val mAP50-95 4={summary['map50_95_4']}, "
                  f"3={summary['map50_95_3']}", flush=True)

        model.add_callback("on_model_save", log_epoch)
        if resume_weights:
            model.train(trainer=ValidationTrainer, resume=True, data=str(data))
        else:
            model.train(trainer=ValidationTrainer, data=str(data),
                        epochs=config["smoke"]["epochs"] if mode == "smoke" else config["epochs"],
                        imgsz=config["imgsz"], batch=config["batch"], device=config["device"],
                        workers=config["workers"], amp=config["amp"], deterministic=config["deterministic"],
                        seed=config["seed"], patience=config["patience"], optimizer=config["optimizer"],
                        lr0=config["lr0"], lrf=config["lrf"], save_period=config["save_period"],
                        val=True, plots=True, conf=config["conf"], iou=config["iou"], max_det=config["max_det"],
                        project=str(run_dir.parent), name=name, exist_ok=True, save=True)
        result = model.trainer.validator.metrics
        check_counts(result, classes, actual_counts["val"])
        val = summarize_metrics(result, classes, actual_counts["val"])
        write_json(run_dir / "val_metrics.json", val)
        mlflow.log_metrics(flatten_metrics(val, "final_val"))
        best = run_dir / "weights" / "best.pt"
        if mode == "full" and not config.get("defer_test", False):
            test = evaluate_test_once(best, config, view, classes, frozen_counts["test"], digest, run_dir)
            mlflow.log_metrics(flatten_metrics(test, "final_test"))
            log_artifacts(run_dir / "test", "test")
        log_artifacts(run_dir, "validation")
        print(f"Completed {mode} run {active.info.run_id}; metrics saved to {run_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--mode", choices=("smoke", "full", "probe"), required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.config, args.mode, args.name, args.resume)
