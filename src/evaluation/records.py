# SPDX-License-Identifier: AGPL-3.0-only
"""Portable per-image detection records."""
from pathlib import Path
import numpy as np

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
