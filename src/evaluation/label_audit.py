# SPDX-License-Identifier: AGPL-3.0-only
"""Local contact sheets of high-confidence unmatched validation detections."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

from src.evaluation.records import read_records


def audit(records_path, directory):
    directory.mkdir(parents=True, exist_ok=True)
    records = read_records(records_path)
    summary = {}
    for code, name, size in ((3, "D40", 40), (0, "D00", 20), (2, "D20", 20)):
        candidates = [(record, int(index)) for record in records for index in
                      np.flatnonzero((record["pred_cls"] == code) & (record["conf"] >= 0.5) & (record["tp"][:, 0] == 0))]
        selected = random.Random(42).sample(candidates, min(size, len(candidates)))
        summary[name] = {"requested": size, "available": len(candidates), "sampled": len(selected), "samples": []}
        for offset in range(0, len(selected), 20):
            page = selected[offset:offset+20]
            sheet = Image.new("RGB", (320*4, 350*((len(page)+3)//4)), "white")
            sheet_draw = ImageDraw.Draw(sheet)
            for index, (record, pred_index) in enumerate(page):
                path = Path("data/prepared/images/India") / record["name"]
                with Image.open(path) as source:
                    image = source.convert("RGB")
                draw = ImageDraw.Draw(image)
                for box, cls in zip(record["gt_boxes"], record["gt_cls"]):
                    draw.rectangle(tuple(box), outline="lime", width=3)
                    draw.text((box[0], max(0, box[1]-12)), ("D00", "D10", "D20", "D40")[cls], fill="lime")
                box = record["pred_boxes"][pred_index]
                draw.rectangle(tuple(box), outline="red", width=4)
                image.thumbnail((320, 320))
                x, y = index%4*320, index//4*350
                sheet.paste(image, (x,y))
                number = offset+index+1
                score = float(record["conf"][pred_index])
                sheet_draw.text((x+2,y+320), f"{name} #{number} {score:.3f}", fill="black")
                sheet_draw.text((x+2,y+335), record["name"], fill="black")
                summary[name]["samples"].append({"number": number, "image": record["name"], "confidence": score,
                                                  "xyxy": box.tolist()})
            sheet.save(directory / f"{name}_{offset//20+1}.jpg", quality=93)
    (directory / "samples.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({code: {k:v for k,v in row.items() if k != "samples"} for code,row in summary.items()}, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    audit(args.validation, Path("reports/label_audit"))
