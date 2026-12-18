"""Capture image-level detections and match matrices during one validation pass."""
from pathlib import Path

import numpy as np
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import ops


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


def save_records(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"names": np.array([r["name"] for r in records]),
              "shapes": np.array([r["shape"] for r in records])}
    for prefix, key in (("gt", "gt_cls"), ("pred", "pred_cls")):
        arrays[f"{prefix}_offsets"] = np.r_[0, np.cumsum([len(r[key]) for r in records])]
    for key in ("gt_boxes", "gt_cls", "pred_boxes", "pred_cls", "conf", "tp"):
        arrays[key] = np.concatenate([r[key] for r in records], axis=0)
    np.savez_compressed(path, **arrays)


def read_records(path):
    data = np.load(path, allow_pickle=False)
    records = []
    for i, name in enumerate(data["names"]):
        gt = slice(*data["gt_offsets"][i:i+2])
        pred = slice(*data["pred_offsets"][i:i+2])
        records.append({"name": str(name), "shape": tuple(data["shapes"][i]),
                        **{key: data[key][gt] for key in ("gt_boxes", "gt_cls")},
                        **{key: data[key][pred] for key in ("pred_boxes", "pred_cls", "conf", "tp")}})
    return records


def verify_manifest_records(record_path, manifest):
    expected = [Path(line).name for line in Path(manifest).read_text().splitlines() if line]
    with np.load(record_path, allow_pickle=False) as records:
        actual = records["names"].tolist()
    if len(actual) != len(expected) or sorted(actual) != sorted(expected):
        raise RuntimeError("Captured evaluation images differ from the frozen manifest")
