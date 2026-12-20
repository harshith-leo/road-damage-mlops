# SPDX-License-Identifier: AGPL-3.0-only
"""Export a fixed-input raw ONNX checkpoint and benchmark end-to-end CPU inference."""
import argparse
import json
import os
from pathlib import Path
import random
import time
import platform

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("runs/ultralytics_config").resolve()))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np
import yaml

from src.inference.onnx_detector import OnnxDetector, letterbox


def benchmark(checkpoint, report, config):
    from ultralytics import YOLO
    model = YOLO(str(checkpoint))
    if model.model.end2end:
        raise ValueError("Expected the traditional head used in Phase 2")
    model.fuse()
    _, params, _, gflops = model.info(imgsz=config["imgsz"])
    exported = Path(model.export(format="onnx", imgsz=config["imgsz"], batch=1, dynamic=False,
                                 simplify=False, opset=config["opset"], nms=None, device="cpu"))
    return benchmark_graph(exported, report, config, {"checkpoint": str(checkpoint), "end2end": bool(model.model.end2end),
                                                     "params": params, "gflops": gflops})


def benchmark_graph(exported, report, config, metadata=None):
    cv2.setNumThreads(1)
    detector = OnnxDetector(exported, config)
    root = Path("data/prepared")
    names = (root/"india_val.txt").read_text().splitlines()
    random.Random(config["seed"]).shuffle(names)
    images = [cv2.imread(str(root/name)) for name in names[:config["runs"]]]
    if len(images) != config["runs"] or any(image is None for image in images):
        raise RuntimeError("Benchmark validation images missing or unreadable")
    for image in images[:config["warmup"]]:
        detector.predict(image)
    times = []
    for image in images:
        start = time.perf_counter_ns()
        detector.predict(image)
        times.append((time.perf_counter_ns()-start)/1e6)
    blobs = [letterbox(image, config["imgsz"])[0] for image in images]
    for blob in blobs[:config["warmup"]]:
        detector.session.run(None, {detector.input_name: blob})
    model_times = []
    for blob in blobs:
        start = time.perf_counter_ns()
        detector.session.run(None, {detector.input_name: blob})
        model_times.append((time.perf_counter_ns()-start)/1e6)
    cpu = platform.processor()
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as registry:
            cpu = winreg.QueryValueEx(registry, "ProcessorNameString")[0].strip()
    result = {**(metadata or {}), "onnx":str(exported),
              "cpu":cpu,"threads":config["threads"],"imgsz":config["imgsz"],
              "warmup":config["warmup"],"runs":config["runs"],"confidence":config["confidence"],
              "nms_iou":config["nms_iou"],"input_shape":detector.session.get_inputs()[0].shape,
              "output_shape":detector.session.get_outputs()[0].shape,
              "latency_p50_ms":float(np.percentile(times,50)), "latency_p95_ms":float(np.percentile(times,95)),
              "latency_samples_ms":times,"model_only_p50_ms":float(np.percentile(model_times,50)),
              "model_only_p95_ms":float(np.percentile(model_times,95)),"model_only_samples_ms":model_times}
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if not k.endswith("samples_ms")},indent=2))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--report",required=True,type=Path)
    parser.add_argument("--config",type=Path,default=Path("configs/onnx_benchmark.yaml"))
    parser.add_argument("--imgsz",type=int)
    args=parser.parse_args()
    config=yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    if args.imgsz:
        config["imgsz"]=args.imgsz
    benchmark(args.checkpoint,args.report,config)
