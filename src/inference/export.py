# SPDX-License-Identifier: AGPL-3.0-only
"""Fixed CPU export, parity and static calibration of a selected checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
import yaml

from src.inference.onnx_detector import OnnxDetector, decode, letterbox

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("runs/ultralytics_config").resolve()))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def images_from_manifest(split, count, seed):
    root = Path("data/prepared")
    paths = sorted(root / line for line in (root / f"india_{split}.txt").read_text().splitlines() if line)
    return random.Random(seed).sample(paths, min(count, len(paths)))


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable image {path}")
    return image


class CalibrationImages(CalibrationDataReader):
    def __init__(self, paths, input_name, size):
        self.paths, self.input_name, self.size = paths, input_name, size
        self.rewind()

    def rewind(self):
        self.iterator = iter(self.paths)

    def get_next(self):
        path = next(self.iterator, None)
        if path is None:
            return None
        return {self.input_name: letterbox(read_image(path), self.size)[0]}


def prepare(checkpoint, output, config):
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(config["threads"])
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(checkpoint))
    if model.model.end2end:
        raise ValueError("Expected one-to-many training head")
    fp32 = output / "fp32.onnx"
    exported = Path(model.export(format="onnx", imgsz=config["imgsz"], batch=1, dynamic=False,
                                  simplify=False, opset=config["opset"], nms=None, device="cpu"))
    shutil.copyfile(exported, fp32)
    onnx.checker.check_model(str(fp32))
    detector = OnnxDetector(fp32, config)
    torch_model = model.model.to("cpu").float().eval()
    torch_model.fuse()
    if hasattr(torch_model.model[-1], "export"):
        torch_model.model[-1].export = True
    parity = []
    for path in images_from_manifest("val", config["parity_images"], config["seed"]):
        image = read_image(path)
        blob, gain, pad = letterbox(image, config["imgsz"])
        with torch.inference_mode():
            raw = torch_model(torch.from_numpy(blob))
            if isinstance(raw, (tuple, list)):
                raw = raw[0]
            expected = raw.detach().cpu().numpy()
        actual = detector.session.run(None, {detector.input_name: blob})[0]
        assert expected.shape == actual.shape
        score_error = float(np.max(np.abs(expected[:, 4:] - actual[:, 4:])))
        relevant = np.maximum(expected[:, 4:], actual[:, 4:]).max(axis=1)[0] >= config["parity_confidence"]
        box_error = float(np.max(np.abs(expected[0, :4, relevant] - actual[0, :4, relevant]))) if relevant.any() else 0.0
        assert score_error <= config["parity_score_atol"], (path, score_error)
        assert box_error <= config["parity_box_atol"], (path, box_error)
        args = (image.shape[:2], gain, pad, config["parity_confidence"], config["nms_iou"], config["max_det"])
        pt_boxes, ort_boxes = decode(expected, *args), decode(actual, *args)
        assert pt_boxes.shape == ort_boxes.shape, (path, pt_boxes.shape, ort_boxes.shape)
        np.testing.assert_allclose(pt_boxes[:, :4], ort_boxes[:, :4], atol=config["parity_box_atol"], rtol=0)
        np.testing.assert_allclose(pt_boxes[:, 4:], ort_boxes[:, 4:], atol=config["parity_score_atol"], rtol=0)
        parity.append({"image": path.name, "score_max_abs_error": score_error, "box_max_abs_error": box_error,
                       "detections": len(pt_boxes)})
    calibration = images_from_manifest("train", config["calibration_images"], config["seed"])
    int8 = output / "int8.onnx"
    # Conv-only QDQ preserves floating-point decoding and other sensitive operators.
    quantize_static(str(fp32), str(int8), CalibrationImages(calibration, detector.input_name, config["imgsz"]),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=True, op_types_to_quantize=["Conv"], calibration_providers=["CPUExecutionProvider"])
    onnx.checker.check_model(str(int8))
    OnnxDetector(int8, config).predict(read_image(calibration[0]))
    metadata = {"checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint), "parity": parity,
                "calibration": [path.name for path in calibration], "calibration_split": "India train",
                "config": config, "graphs": {name: {"sha256": digest(path), "bytes": path.stat().st_size}
                                              for name, path in (("fp32", fp32), ("int8", int8))}}
    (output / "preparation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"parity_images": len(parity), "graphs": metadata["graphs"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.checkpoint, args.output, yaml.safe_load(Path("configs/phase4.yaml").read_text()))
