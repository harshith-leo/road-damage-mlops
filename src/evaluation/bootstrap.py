# SPDX-License-Identifier: AGPL-3.0-only
"""Image-cluster bootstrap of macro AP using fixed per-image matching results."""
from pathlib import Path
import json

import numpy as np


def ap_weighted(tp, weights, targets):
    """COCO 101-point AP with multiplicities for resampled images.

    Duplicating an image repeats each detection with the same score and match.
    Group copies of each detection at its existing position in stable score order.
    """
    if targets == 0:
        return np.nan
    keep = (weights > 0) & (tp >= 0)
    tp, weights = tp[keep], weights[keep]
    if not len(tp):
        return 0.0
    ranks = weights.cumsum()
    positives = tp == 1
    if not positives.any():
        return 0.0
    true = weights[positives].cumsum()
    recall = true / targets
    precision = true / ranks[positives]
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    extended = np.r_[envelope, 0.0]
    return float(extended[np.searchsorted(recall, np.linspace(0, 1, 101))].mean())


def cluster_membership(names, group_file):
    groups = json.loads(Path(group_file).read_text())["groups"]
    owner = {}
    for idx, group in enumerate(groups):
        for name in group:
            if name in owner:
                raise ValueError(f"Duplicate group membership: {name}")
            owner[name] = idx
    missing = set(names) - owner.keys()
    if missing:
        raise ValueError(f"Missing similarity groups: {sorted(missing)[:5]}")
    # All images from a component must be present in the same split.
    members = set(names)
    used = sorted({owner[name] for name in names})
    if any(not set(groups[idx]) <= members for idx in used):
        raise ValueError("Similarity component crosses evaluation split")
    dense = {idx: i for i, idx in enumerate(used)}
    return np.array([dense[owner[name]] for name in names]), len(used)


def bootstrap(path, draws=1000, seed=2026, group_file=None):
    data = np.load(path, allow_pickle=False)
    names = data["names"]
    n = len(names)
    if len(set(names)) != n:
        raise ValueError("Expected one record per unique image")
    # Canonical image order ensures identical multinomial draws across models.
    canonical = np.argsort(np.argsort(names))
    pred_images = np.repeat(canonical, np.diff(data["pred_offsets"]))
    gt_images = np.repeat(canonical, np.diff(data["gt_offsets"]))
    cls, gt, conf, tp = data["pred_cls"], data["gt_cls"], data["conf"], data["tp"]
    target_counts = np.zeros((4, n), dtype=int)
    ranked = {}
    for code in range(4):
        target_counts[code] = np.bincount(gt_images[gt == code], minlength=n)
        ix = np.flatnonzero(cls == code)
        ix = ix[np.argsort(-conf[ix], kind="stable")]
        ranked[code] = (pred_images[ix], tp[ix])

    def evaluate(image_weights):
        aps = np.empty((4, tp.shape[1]), dtype=float)
        for code, (images, matches) in ranked.items():
            weights = image_weights[images]
            count = int(target_counts[code] @ image_weights)
            for level in range(tp.shape[1]):
                aps[code, level] = ap_weighted(matches[:, level], weights, count)
        three = aps[[0, 2, 3]]
        return np.array([aps[:, 0].mean(), aps.mean(), three[:, 0].mean(), three.mean()])

    point = evaluate(np.ones(n, dtype=int))
    rng = np.random.default_rng(seed)
    if group_file is None:
        membership, units = np.arange(n), n
        method = "image bootstrap percentile"
    else:
        membership, units = cluster_membership(sorted(names.tolist()), group_file)
        method = "similarity-group cluster bootstrap percentile"
    samples = np.array([evaluate(np.bincount(rng.integers(0, units, units), minlength=units)[membership])
                        for _ in range(draws)])
    keys = ("map50_4", "map50_95_4", "map50_3", "map50_95_3")
    result = {"images": n, "draws": draws, "seed": seed, "method": method, "resampling_units": units,
              "metrics": {}}
    for i, key in enumerate(keys):
        valid = samples[np.isfinite(samples[:, i]), i]
        result["metrics"][key] = {
            "point": float(point[i]), "lower": float(np.percentile(valid, 2.5)),
            "upper": float(np.percentile(valid, 97.5)), "valid_draws": len(valid),
        }
    return result, samples
