# SPDX-License-Identifier: AGPL-3.0-only
"""D40 operating-point analysis from a single captured validation pass per size."""
from collections import Counter
import random

import numpy as np
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def iou_matrix(a, b):
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(right - left, 0).prod(axis=2)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-12)


def match_potholes(record, threshold, match_iou):
    """Confidence-ranked, one-to-one D40 matching; no cross-image matching."""
    gt = np.flatnonzero(record["gt_cls"] == 3)
    pred = np.flatnonzero((record["pred_cls"] == 3) & (record["conf"] >= threshold))
    pred = pred[np.argsort(-record["conf"][pred], kind="stable")]
    overlaps = iou_matrix(record["pred_boxes"][pred], record["gt_boxes"][gt])
    matched_gt, matched_pred = set(), set()
    for row, pred_id in enumerate(pred):
        for column in np.argsort(-overlaps[row]):
            if overlaps[row, column] < match_iou:
                break
            gt_id = int(gt[column])
            if gt_id not in matched_gt:
                matched_gt.add(gt_id)
                matched_pred.add(int(pred_id))
                break
    return gt, pred, matched_gt, matched_pred


def counts_at(records, threshold, match_iou):
    tp = fp = fn = 0
    for record in records:
        gt, pred, matched_gt, matched_pred = match_potholes(record, threshold, match_iou)
        tp += len(matched_gt)
        fp += len(pred) - len(matched_pred)
        fn += len(gt) - len(matched_gt)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"confidence": float(threshold), "tp": tp, "fp": fp, "fn": fn,
            "precision": p, "recall": r, "fp_per_image": fp / len(records)}


def analyze(records, config, preview_dir, image_root, size):
    preview_dir.mkdir(parents=True, exist_ok=True)
    match_iou = config["match_iou"]
    beta2 = config["recall_beta"] ** 2
    # Computing exact greedy matches at each fixed confidence grid point permits
    # threshold curves without further model inference.
    grid = np.linspace(config["conf_floor"], 1.0, config["confidence_grid_steps"])
    rows = [counts_at(records, threshold, match_iou) for threshold in grid]
    for row in rows:
        p, r = row["precision"], row["recall"]
        row["f_beta"] = (1 + beta2) * p * r / max(beta2 * p + r, 1e-12)
    optimal = max(rows, key=lambda row: row["f_beta"])
    points = [counts_at(records, threshold, match_iou) for threshold in config["confidence_points"]]
    threshold = optimal["confidence"]
    boundaries = config["box_area_fraction_boundaries"]
    total = np.zeros(len(boundaries)+1, dtype=int)
    hits = np.zeros_like(total)
    errors = {"fn": [], "fp": []}
    labels = ["D00", "D10", "D20", "D40"]
    for record in records:
        gt, pred, matched_gt, matched_pred = match_potholes(record, threshold, match_iou)
        height, width = record["shape"]
        for index in gt:
            box = record["gt_boxes"][index]
            fraction = max(0, box[2]-box[0])*max(0, box[3]-box[1])/(height*width)
            group = np.searchsorted(boundaries, fraction, side="right")
            total[group] += 1
            if index in matched_gt:
                hits[group] += 1
                continue
            visible = np.flatnonzero(record["conf"] >= threshold)
            overlaps = iou_matrix(box[None], record["pred_boxes"][visible])[0]
            if overlaps.size and overlaps.max() >= match_iou:
                cls = int(record["pred_cls"][visible[overlaps.argmax()]])
                reason = "duplicate or unmatched overlap" if cls == 3 else f"confused with {labels[cls]}"
            elif overlaps.size and overlaps.max() >= 0.1:
                reason = "poor localization"
            else:
                reason = "no overlapping detection"
            errors["fn"].append((record, int(index), reason))
        for index in pred:
            if index in matched_pred:
                continue
            box = record["pred_boxes"][index]
            overlaps = iou_matrix(box[None], record["gt_boxes"])[0]
            if overlaps.size and overlaps.max() >= match_iou:
                cls = int(record["gt_cls"][overlaps.argmax()])
                reason = "duplicate or unmatched overlap" if cls == 3 else f"confused with {labels[cls]}"
            elif overlaps.size and overlaps.max() >= 0.1:
                reason = "poor localization"
            else:
                reason = "background"
            errors["fp"].append((record, int(index), reason))

    counts = {kind: dict(Counter(reason for _, _, reason in items)) for kind, items in errors.items()}
    samples = {}
    if size == 640:
        for kind, items in errors.items():
            chosen = random.Random(config["analysis_seed"]).sample(items, min(len(items), config["examples_per_error_type"]))
            samples[kind] = []
            sheet = Image.new("RGB", (4*280, ((len(chosen)+3)//4)*304), "white")
            draw_sheet = ImageDraw.Draw(sheet)
            for idx, (record, index, reason) in enumerate(chosen):
                image = Image.open(image_root / record["name"]).convert("RGB")
                draw = ImageDraw.Draw(image)
                for box, cls in zip(record["gt_boxes"], record["gt_cls"]):
                    if cls == 3:
                        draw.rectangle(tuple(box), outline="lime", width=3)
                for box, cls, conf in zip(record["pred_boxes"], record["pred_cls"], record["conf"]):
                    if cls == 3 and conf >= threshold:
                        draw.rectangle(tuple(box), outline="red", width=3)
                target = record["gt_boxes"][index] if kind == "fn" else record["pred_boxes"][index]
                draw.rectangle(tuple(target), outline="yellow", width=5)
                image.thumbnail((280, 280))
                x, y = (idx%4)*280, (idx//4)*304
                sheet.paste(image, (x,y))
                draw_sheet.text((x+2,y+280), record["name"], fill="black")
                draw_sheet.text((x+2,y+292), reason, fill="black")
                samples[kind].append({"image":record["name"],"reason":reason})
            if chosen:
                sheet.save(preview_dir / f"d40_{kind}.jpg", quality=90)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([row["recall"] for row in rows], [row["precision"] for row in rows])
    ax.scatter([optimal["recall"]], [optimal["precision"]], label=f"F2 at {threshold:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"D40 validation PR, {size} px", xlim=(0,1), ylim=(0,1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(preview_dir / f"d40_pr_{size}.png", dpi=150)
    plt.close(fig)
    return {"imgsz": size, "images":len(records), "grid":rows, "fixed_thresholds":points,
            "recall_favouring":optimal,
            "area_bins":[{"lower": ([0]+boundaries)[i], "upper": (boundaries+[1])[i],
                          "instances":int(total[i]),"matched":int(hits[i]),
                          "recall":float(hits[i]/total[i]) if total[i] else None}
                         for i in range(len(total))],
            "error_counts":counts,"samples":samples}
