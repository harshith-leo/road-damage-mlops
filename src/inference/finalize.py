# SPDX-License-Identifier: AGPL-3.0-only
"""Finish CPU artifacts after the Phase 3 training/evaluation queue has exited."""
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from src.evaluation.onnx_eval import evaluate
from src.inference.benchmark import benchmark, benchmark_graph
from src.inference.export import prepare, digest
from src.evaluation.operating_points import operating_points
from src.evaluation.label_audit import audit
from src.evaluation.report import render
from src.evaluation.phase4_report import render as render_phase4


def run():
    phase3 = Path("reports/phase3")
    results = json.loads((phase3 / "model_results.json").read_text())
    selection = json.loads((phase3 / "selection.json").read_text())
    selected = next(row for row in results if row["name"] == selection["selected"])
    if not any(row["name"] == "size-small-combined-s42" and "test" in row for row in results):
        raise RuntimeError("New combined-small experiment has not completed its one-time test evaluation")
    checkpoint = Path(selected["checkpoint"])
    config = yaml.safe_load(Path("configs/phase4.yaml").read_text())
    output = Path("runs/phase4/final")
    report = Path("reports/phase4")
    report.mkdir(parents=True, exist_ok=True)
    preparation = output / "preparation.json"
    if not preparation.exists():
        prepare(checkpoint, output, config)
    metadata = json.loads(preparation.read_text())
    if metadata["checkpoint_sha256"] != digest(checkpoint):
        raise RuntimeError("Final graph preparation checkpoint differs from chosen checkpoint")
    shutil.copyfile(preparation, report / "preparation.json")
    run_dir = checkpoint.parent.parent
    metrics = {}
    for variant in ("fp32", "int8"):
        graph = output / f"{variant}.onnx"
        if digest(graph) != metadata["graphs"][variant]["sha256"]:
            raise RuntimeError("Graph hash mismatch")
        metrics[variant] = {"val": evaluate(graph, run_dir / "val_capture/image_records.npz",
                                            output / variant / "val", config, "val")}
    timings = {}
    for variant in ("fp32", "int8"):
        path = report / f"{variant}_benchmark.json"
        timings[variant] = json.loads(path.read_text()) if path.exists() else benchmark_graph(output / f"{variant}.onnx", path, config)
    # Use validation accuracy and CPU cost, independently of the test metrics.
    fp32, int8 = (metrics[v]["val"] for v in ("fp32", "int8"))
    loss = fp32["map50_95_3"] - int8["map50_95_3"]
    d40_loss = fp32["classes"]["D40"]["ap50"] - int8["classes"]["D40"]["ap50"]
    speedup = timings["fp32"]["latency_p50_ms"] / timings["int8"]["latency_p50_ms"]
    recommended = "int8" if loss <= .01 and d40_loss <= .03 and speedup >= 1.1 else "fp32"
    decision = {"checkpoint": selected["name"], "recommended": recommended,
                "rule": "Prefer INT8 when validation 3-class mAP50-95 loss <= 0.01, D40 AP50 loss <= 0.03, and end-to-end p50 speedup >= 1.1; otherwise FP32.",
                "val_map50_95_3_loss": loss, "val_d40_ap50_loss": d40_loss, "p50_speedup": speedup}
    decision_path = report / "variant_selection.json"
    if decision_path.exists():
        if json.loads(decision_path.read_text()) != decision:
            raise RuntimeError("Frozen ONNX variant choice differs from saved decision")
    else:
        decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    for variant in ("fp32", "int8"):
        metrics[variant]["test"] = evaluate(output / f"{variant}.onnx", run_dir / "test/image_records.npz",
                                            output / variant / "test", config, "test")
    (report / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    paired = {}
    for split in ("val", "test"):
        paired[split] = {}
        for label, filename in (("cluster", "bootstrap_draws.npy"), ("image", "image_bootstrap_draws.npy")):
            diff = np.load(output / "int8" / split / filename) - np.load(output / "fp32" / split / filename)
            paired[split][label] = {name: [float(x) for x in np.percentile(diff[:, i], [2.5, 97.5])]
                                   for name, i in (("map50_3", 2), ("map50_95_3", 3))}
    (report / "paired_cluster_differences.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    # Phase 3 CPU benchmark uses exactly the original harness/config for comparison.
    small = next(row for row in results if row["name"] == "size-small-combined-s42")
    benchmark_path = phase3 / f"{small['name']}_benchmark.json"
    if not benchmark_path.exists():
        benchmark(Path(small["checkpoint"]), benchmark_path, yaml.safe_load(Path("configs/onnx_benchmark.yaml").read_text(encoding="utf-8-sig")))
    render()
    # The deployed graph uses the same decoder and confidence-floor records as evaluation.
    graph_records = output / recommended
    operating_points(graph_records / "val/image_records.npz", graph_records / "test/image_records.npz",
                     phase3, Path("configs/inference.yaml"))
    shutil.copyfile(output / f"{recommended}.onnx", Path("models/road_damage.onnx"))
    audit(graph_records / "val/image_records.npz", Path("reports/label_audit"))
    render_phase4()
    print(json.dumps(decision, indent=2), flush=True)


if __name__ == "__main__":
    run()
