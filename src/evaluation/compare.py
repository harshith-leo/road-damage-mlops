"""Final comparison: capture validation, select, then evaluate test once."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
import mlflow
from ultralytics import YOLO

from src.training.train import evaluate_test_once, provenance, write_json
from src.training.metrics import summarize_metrics, flatten_metrics
from src.evaluation.capture import CaptureValidator, verify_manifest_records
from src.evaluation.bootstrap import bootstrap


def interval_metrics(directory, summary, config, manifest):
    verify_manifest_records(directory / "image_records.npz", manifest)
    intervals, draws = bootstrap(directory / "image_records.npz", config["bootstrap_draws"],
                                 config["bootstrap_seed"], Path(config["data_root"]) / "similarity_groups.json")
    for key, values in intervals["metrics"].items():
        if abs(values["point"] - summary[key]) > 1e-6:
            raise RuntimeError(f"AP mismatch for {key}: bootstrap {values['point']} vs official {summary[key]}")
    image_intervals, image_draws = bootstrap(directory / "image_records.npz", config["bootstrap_draws"],
                                             config["bootstrap_seed"])
    intervals["image_level"] = image_intervals
    np.save(directory / "image_bootstrap_draws.npy", image_draws)
    np.save(directory / "bootstrap_draws.npy", draws)
    write_json(directory / "bootstrap.json", intervals)
    return intervals


def capture_val(checkpoint, config, view, classes, counts, run_dir):
    directory = run_dir / "val_capture"
    metrics_path = directory / "metrics.json"
    if metrics_path.exists() and (directory / "image_records.npz").exists():
        return json.loads(metrics_path.read_text())
    result = YOLO(str(checkpoint)).val(
        validator=CaptureValidator, data=str(view / "train.yaml"), split="val",
        imgsz=config["imgsz"], batch=config["batch"], device=config["device"], workers=config["workers"],
        conf=config["conf"], iou=config["iou"], max_det=config["max_det"], plots=True, save_json=False,
        project=str(run_dir), name="val_capture", exist_ok=True)
    actual = {code: int(result.nt_per_class[i]) for i, code in enumerate(classes)}
    if actual != counts:
        raise RuntimeError("Validation capture label counts mismatch")
    summary = summarize_metrics(result,classes,actual)
    write_json(metrics_path,summary)
    return summary


def interval_log(intervals, split):
    return {**{f"{split}/{name}_ci_{bound}": row[bound] for name,row in intervals["metrics"].items()
               for bound in ("lower","upper")},
            **{f"{split}/{name}_image_ci_{bound}": row[bound] for name,row in intervals["image_level"]["metrics"].items()
               for bound in ("lower","upper")}}


def select_on_val(results):
    """Prefer smaller or India-only candidates if validation intervals overlap the top."""
    top = max(results, key=lambda row: row["val"]["map50_95_3"])
    reference = top["val_ci"]["metrics"]["map50_95_3"]
    scoped = [row for row in results if row["name"].startswith("scope-")]
    spreads = []
    for scope in ("india", "combined"):
        values = [row["val"]["map50_95_3"] for row in scoped if row["scope"] == scope]
        if len(values) >= 2:
            spreads.append(max(values)-min(values))
    observed_spread = max(spreads, default=0)
    comparable = []
    for row in results:
        ci = row["val_ci"]["metrics"]["map50_95_3"]
        if (ci["lower"] <= reference["upper"] and ci["upper"] >= reference["lower"]) or abs(top["val"]["map50_95_3"]-row["val"]["map50_95_3"]) <= observed_spread:
            comparable.append(row)
    chosen = min(comparable, key=lambda row: (
        row["model"] != "nano", row["scope"] != "india", row["imgsz"], -row["val"]["map50_95_3"]))
    return {"selected": chosen["name"], "highest_validation_map50_95_3": top["name"],
            "comparable_validation_candidates": [row["name"] for row in comparable], "observed_seed_spread":observed_spread,
            "rule": "Highest validation three-class mAP50-95; among overlapping CIs or differences within observed seed spread prefer nano, then India-only, then lower input size, then higher validation mAP."}


def run(plan_path):
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8-sig"))
    report_dir = Path("reports/phase3")
    report_dir.mkdir(parents=True,exist_ok=True)
    results = []
    configs = {}
    for experiment in plan["experiments"]:
        name = experiment["name"]
        config = yaml.safe_load(Path(experiment["config"]).read_text(encoding="utf-8-sig"))
        configs[name] = config
        classes, counts, digest = provenance(config)
        run_dir = Path(config["runs_root"])/name
        view = (Path(config["runs_root"])/"views"/f"{digest}_{name}").resolve()
        metadata = json.loads((run_dir/"run.json").read_text())
        checkpoint = run_dir/"weights/best.pt"
        summary = capture_val(checkpoint,config,view,classes,counts["val"],run_dir.resolve())
        intervals = interval_metrics(run_dir/"val_capture",summary,config,view/"val.txt")
        val_history = np.genfromtxt(run_dir/"results.csv",delimiter=",",names=True)
        val_history = np.atleast_1d(val_history)
        row = {"name":name,"scope":config["scope"],"model":experiment["model"],
               "seed":config["seed"],"epoch_budget":config["epochs"],"actual_epochs":len(val_history),
               "imgsz":config["imgsz"],"termination":"epoch cap" if len(val_history)>=config["epochs"] else "early stopping",
               "run_id":metadata["mlflow_run_id"],"checkpoint":str(checkpoint),
               "country_train_counts":metadata["country_train_counts"],
               "val":summary,"val_ci":intervals}
        results.append(row)
        write_json(report_dir/"validation_results.json",results)
    selection_file = report_dir/"selection.json"
    # This file is deliberately written before any call to the test evaluator.
    planned_selection = select_on_val(results)
    if selection_file.exists():
        selection=json.loads(selection_file.read_text())
        if selection != planned_selection:
            raise RuntimeError("Frozen validation selection differs; inspect before proceeding")
    else:
        selection=planned_selection
        write_json(selection_file,selection)
    print("Frozen validation selection:",selection,flush=True)

    for row in results:
        name = row["name"]
        config = configs[name]
        classes, counts, digest = provenance(config)
        run_dir = Path(config["runs_root"])/name
        view = (Path(config["runs_root"])/"views"/f"{digest}_{name}").resolve()
        mlflow.set_tracking_uri(f"sqlite:///{Path(config['tracking']['database']).resolve().as_posix()}")
        with mlflow.start_run(run_id=row["run_id"]):
            mlflow.log_metrics(interval_log(row["val_ci"],"final_val"))
            checkpoint = Path(row["checkpoint"])
            summary = evaluate_test_once(checkpoint,config,view,classes,counts["test"],digest,run_dir.resolve())
            intervals = interval_metrics(run_dir/"test",summary,config,view/"test.txt")
            client = mlflow.MlflowClient()
            if not client.get_metric_history(row["run_id"],"final_test/map50_95_3"):
                mlflow.log_metrics({**flatten_metrics(summary,"final_test"),**interval_log(intervals,"final_test")})
            for split, directory in (("val_capture",run_dir/"val_capture"),("test",run_dir/"test")):
                for path in directory.iterdir():
                    if path.is_file() and path.suffix in (".json",".png",".jpg",".npz",".npy"):
                        mlflow.log_artifact(str(path),artifact_path=split)
            row["test"] = summary
            row["test_ci"] = intervals
            write_json(report_dir/"model_results.json",results)
        print(f"Completed one-time evaluation of {name}",flush=True)
    for split in ("val","test"):
        scope_results = [row for row in results if row.get("model")=="nano" and row["name"].startswith("scope-")]
        for seed in sorted({row["seed"] for row in scope_results}):
            pair={row["scope"]:row for row in scope_results if row["seed"]==seed}
            if set(pair)!={"india","combined"}:
                continue
            files=[Path(configs[pair[scope]["name"]]["runs_root"])/pair[scope]["name"]/
                   ("val_capture" if split=="val" else "test")/"bootstrap_draws.npy" for scope in ("india","combined")]
            difference=np.load(files[1])-np.load(files[0])
            image_difference=np.load(files[1].with_name("image_bootstrap_draws.npy"))-np.load(files[0].with_name("image_bootstrap_draws.npy"))
            pair["india"].setdefault("scope_differences",{})[split]={
                metric:{"difference":pair["combined"][split][metric]-pair["india"][split][metric],
                        "lower":float(np.percentile(difference[:,index],2.5)),
                        "upper":float(np.percentile(difference[:,index],97.5)),
                        "image_lower":float(np.percentile(image_difference[:,index],2.5)),
                        "image_upper":float(np.percentile(image_difference[:,index],97.5))}
                for metric,index in (("map50_3",2),("map50_95_3",3))}
    write_json(report_dir/"model_results.json",results)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=Path("configs/phase3_plan.yaml"))
    run(parser.parse_args().plan)
