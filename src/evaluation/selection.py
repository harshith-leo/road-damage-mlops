# SPDX-License-Identifier: AGPL-3.0-only
"""Validation-only family selection from aligned cluster-bootstrap draws."""
from pathlib import Path
from statistics import mean

import numpy as np

RULE = "Choose by mean validation 3-class mAP50-95 across seeds. A model is meaningfully better only if (a) the paired cluster-bootstrap 95% CI of the difference excludes zero AND (b) the difference exceeds the observed seed spread. Overlapping individual CIs are reported for information but are not a criterion. When a more expensive model (more CPU time) is better, it must also win by at least 0.01 on validation 3-class mAP50-95."


def select_on_val(results):
    groups = {}
    for row in results:
        key = (row["model"], row["scope"], row["imgsz"])
        groups.setdefault(key, []).append(row)
    metric = "map50_95_3"
    means = {key: mean(row["val"][metric] for row in rows) for key, rows in groups.items()}
    draws = {key: np.mean([np.load(Path("runs/phase3") / row["name"] / "val_capture/bootstrap_draws.npy")[:, 3] for row in rows], axis=0) for key, rows in groups.items()}
    image_draws = {key: np.mean([np.load(Path("runs/phase3") / row["name"] / "val_capture/image_bootstrap_draws.npy")[:, 3] for row in rows], axis=0) for key, rows in groups.items()}
    spreads = {key: float(np.ptp([row["val"][metric] for row in rows])) for key, rows in groups.items()}
    observed_spread = max(spreads.values())
    # Existing measured CPU costs establish ordering by architecture and input size.
    def cost(key):
        return (1 if key[0] == "nano" else 4) * (key[2] / 640) ** 2
    def label(key):
        return f"{key[0]}-{key[1]}-{key[2]}"
    comparisons = []
    chosen = min(groups, key=lambda key: (cost(key), key[1] != "india", -means[key]))
    # Compare candidates to the incumbent in increasing CPU-cost order.
    candidates = sorted((key for key in groups if key != chosen), key=lambda key: (cost(key), -means[key]))
    for candidate in candidates:
        delta = means[candidate] - means[chosen]
        low, high = np.percentile(draws[candidate] - draws[chosen], [2.5, 97.5])
        image_low, image_high = np.percentile(image_draws[candidate] - image_draws[chosen], [2.5, 97.5])
        a, b = np.percentile(draws[candidate], [2.5, 97.5]), np.percentile(draws[chosen], [2.5, 97.5])
        expensive = cost(candidate) > cost(chosen)
        supported = bool(low > 0 and delta > observed_spread and (not expensive or delta >= 0.01))
        comparisons.append({"candidate": label(candidate), "reference": label(chosen), "difference": delta,
                            "cluster_ci": [float(low), float(high)], "image_ci": [float(image_low), float(image_high)],
                            "individual_cluster_ci_overlap": bool(a[0] <= b[1] and b[0] <= a[1]),
                            "more_expensive": expensive, "supported": supported})
        if supported:
            chosen = candidate
    top = max(results, key=lambda row: row["val"][metric])
    checkpoint = max(groups[chosen], key=lambda row: row["val"][metric])
    return {"selected": checkpoint["name"], "highest_validation_map50_95_3": top["name"],
            "family_means": {label(key): means[key] for key in groups}, "observed_seed_spread": observed_spread,
            "comparisons": comparisons, "rule": RULE}
