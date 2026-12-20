# SPDX-License-Identifier: AGPL-3.0-only
"""Capture image-level detections and match matrices during one validation pass."""
from pathlib import Path

import numpy as np
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops

from src.evaluation.records import save_records, read_records as read_records, verify_manifest_records as verify_manifest_records


class CaptureValidator(DetectionValidator):
    """Retain original-image boxes, confidence and official per-image AP matches."""

    def init_metrics(self, model):
        super().init_metrics(model)
        self.records = []

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        matches = self.metrics.stats["tp"][-len(preds):]
        for index, (pred, tp) in enumerate(zip(preds, matches)):
            target = self._prepare_batch(index, batch)
            height, width = target["ori_shape"]
            gt_boxes = ops.scale_boxes(
                target["imgsz"], target["bboxes"].clone(), target["ori_shape"], target["ratio_pad"]
            )
            boxes = ops.scale_boxes(
                target["imgsz"], pred["bboxes"].clone(), target["ori_shape"], target["ratio_pad"]
            )
            self.records.append({
                "name": Path(target["im_file"]).name,
                "shape": (height, width),
                "gt_boxes": gt_boxes.cpu().numpy(),
                "gt_cls": target["cls"].cpu().numpy().astype(np.int16),
                "pred_boxes": boxes.cpu().numpy(),
                "pred_cls": pred["cls"].cpu().numpy().astype(np.int16),
                "conf": pred["conf"].cpu().numpy(),
                "tp": np.asarray(tp, dtype=np.int8),
            })

    def get_stats(self):
        # Preserve inference order for stable AP ties. Image names establish bootstrap
        # membership across different checkpoints; all negatives are included.
        save_records(self.save_dir / "image_records.npz", self.records)
        return super().get_stats()


