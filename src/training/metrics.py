# SPDX-License-Identifier: AGPL-3.0-only
"""Explicit per-class AP and macro aggregation."""
from statistics import mean


def summarize_metrics(metrics, classes, counts):
    # Ultralytics arrays are indexed by ap_class_index, not by class ID.
    box = metrics.box
    indices = {int(code): i for i, code in enumerate(box.ap_class_index)}
    results = {}
    for index, code in enumerate(classes):
        count = int(counts[code])
        position = indices.get(index)
        if count == 0:
            values = (None, None, None, None)
        elif position is None:
            values = (0.0, 0.0, 0.0, 0.0)
        else:
            values = tuple(float(v) for v in box.class_result(position))
        results[code] = dict(zip(("precision", "recall", "ap50", "ap50_95"), values))
        results[code]["instances"] = count
        if code == "D10":
            results[code]["warning"] = "insufficient data, do not compare models on it"

    def macro(codes, key):
        values = [results[code][key] for code in codes]
        return None if any(value is None for value in values) else mean(values)

    three = [code for code in classes if code != "D10"]
    return {"classes": results,
            "map50_4": macro(classes, "ap50"), "map50_95_4": macro(classes, "ap50_95"),
            "map50_3": macro(three, "ap50"), "map50_95_3": macro(three, "ap50_95"),
            "precision_4": macro(classes, "precision"), "recall_4": macro(classes, "recall")}


def flatten_metrics(summary, split):
    values = {f"{split}/{key}": value for key, value in summary.items()
              if isinstance(value, (int, float))}
    for code, metrics in summary["classes"].items():
        values.update({f"{split}/{code}/{key}": value for key, value in metrics.items()
                       if key != "warning" and value is not None})
    return values
