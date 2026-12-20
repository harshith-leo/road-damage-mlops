# SPDX-License-Identifier: AGPL-3.0-only
"""Export human-reviewed boxes only when the corresponding upload was retained."""
import argparse
import json
from pathlib import Path
import shutil

import yaml

from src.storage.store import Store

CLASSES = ("D00", "D10", "D20", "D40")


def export_reviewed(store, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty export directory")
    output.mkdir(parents=True, exist_ok=True)
    with store.connect() as db:
        rows = db.execute("""SELECT d.*,p.image_hash,p.image_retained FROM detections d
            JOIN predictions p ON p.id=d.prediction_id WHERE review_status!='pending' AND p.is_demo=0
            ORDER BY reviewed_at DESC,d.id""").fetchall()
    counts = {"reviewed": len(rows), "exported": 0, "skipped_not_retained": 0, "skipped_missing_image": 0,
              "skipped_rejected": 0, "skipped_duplicate_box": 0, "skipped_invalid_box": 0, "images": 0}
    groups, seen = {}, set()
    for row in rows:
        if not row["image_retained"]:
            counts["skipped_not_retained"] += 1
            continue
        image = store.retained_images / f"{row['image_hash']}.png" if store.retained_images else None
        if image is None or not image.is_file():
            counts["skipped_missing_image"] += 1
            continue
        box = json.loads(row["box_normalized"])
        key = (row["image_hash"], *(box[k] for k in ("x1", "y1", "x2", "y2")))
        if key in seen:
            counts["skipped_duplicate_box"] += 1
            continue
        seen.add(key)
        if row["review_status"] == "rejected":
            counts["skipped_rejected"] += 1
            continue
        code = row["reviewed_class"] if row["review_status"] == "relabelled" else row["class_code"]
        x1, y1, x2, y2 = key[1:]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            counts["skipped_invalid_box"] += 1
            continue
        line = f"{CLASSES.index(code)} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}"
        groups.setdefault(row["image_hash"], []).append(line)
        counts["exported"] += 1
    (output / "images").mkdir(exist_ok=True)
    (output / "labels").mkdir(exist_ok=True)
    for image_hash, labels in groups.items():
        shutil.copyfile(store.retained_images / f"{image_hash}.png", output / "images" / f"{image_hash}.png")
        (output / "labels" / f"{image_hash}.txt").write_text("\n".join(labels)+"\n", encoding="utf-8")
    counts["images"] = len(groups)
    counts["skipped_total"] = counts["reviewed"] - counts["exported"]
    counts["class_order"] = list(CLASSES)
    (output / "export_summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/api.yaml").read_text())
    store = Store(config["database_path"], config["retained_images_path"])
    print(json.dumps(export_reviewed(store, args.output), indent=2))
