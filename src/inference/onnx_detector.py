# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only raw YOLO detector with letterbox and external class-aware NMS."""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def letterbox(image, size):
    h, w = image.shape[:2]
    gain = min(size / h, size / w)
    new_w, new_h = round(w * gain), round(h * gain)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    left, right = round(dw - 0.1), round(dw + 0.1)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114,114,114))
    blob = np.ascontiguousarray(padded[:, :, ::-1].transpose(2,0,1), dtype=np.float32)[None] / 255
    return blob, gain, (left, top)


def decode(raw, shape, gain, pad, confidence, nms_iou, max_det, class_count=4):
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 4 + class_count:
        raise ValueError(f"Expected raw one-to-many output [1,{4+class_count},N], got {raw.shape}")
    candidates = raw[0].T
    anchors, classes = np.where(candidates[:, 4:] > confidence)
    xywh = candidates[anchors, :4]
    scores = candidates[anchors, 4 + classes]
    boxes = np.c_[xywh[:, :2]-xywh[:, 2:]/2, xywh[:, :2]+xywh[:, 2:]/2]
    retained = []
    for code in range(class_count):
        indices = np.flatnonzero(classes == code)
        if not len(indices):
            continue
        xy = boxes[indices]
        rectangles = np.c_[xy[:, :2], xy[:, 2:]-xy[:, :2]]
        kept = cv2.dnn.NMSBoxes(rectangles.tolist(), scores[indices].tolist(), float(confidence), float(nms_iou))
        if len(kept):
            retained.extend(indices[np.asarray(kept).reshape(-1)])
    retained = np.asarray(retained, dtype=int)
    retained = retained[np.argsort(-scores[retained], kind="stable")][:max_det]
    boxes = boxes[retained].copy()
    boxes[:, [0,2]] = np.clip((boxes[:, [0,2]]-pad[0])/gain, 0, shape[1])
    boxes[:, [1,3]] = np.clip((boxes[:, [1,3]]-pad[1])/gain, 0, shape[0])
    return np.c_[boxes, scores[retained], classes[retained]].astype(np.float32)


class OnnxDetector:
    def __init__(self, path, config):
        self.config = config
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = config["threads"]
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(Path(path)), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def thresholds(self, mode=None, confidence=None):
        config = self.config
        codes = config["classes"]
        if confidence is not None:
            if not config["confidence"] <= confidence <= 1:
                raise ValueError("Confidence override outside supported range")
            return {code: float(confidence) for code in codes}
        return dict(config["operating_points"][mode or config["operating_point"]])

    def predict(self, image, *, mode=None, confidence=None):
        config = self.config
        blob, gain, pad = letterbox(image, config["imgsz"])
        raw = self.session.run(None, {self.input_name: blob})[0]
        detections = decode(raw, image.shape[:2], gain, pad, config["confidence"], config["nms_iou"], config["max_det"])
        if "operating_point" in config or mode is not None or confidence is not None:
            thresholds = self.thresholds(mode, confidence)
            codes = config["classes"]
            minimum = np.array([thresholds[code] for code in codes])
            detections = detections[detections[:, 4] >= minimum[detections[:, 5].astype(int)]]
        return detections
