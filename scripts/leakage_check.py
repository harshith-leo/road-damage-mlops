# SPDX-License-Identifier: AGPL-3.0-only
"""Measure visual similarity across the India holdout using perceptual hashes."""
from pathlib import Path
import argparse
import json

import numpy as np
import yaml

from src.data.similarity import extract_features, similarity_edges

ROOT = Path("data/prepared")
CACHE = Path("data/leakage_features.npz")
REPORT = Path("reports/leakage_check.json")


def distances(values, query, reference):
    return np.bitwise_count(values[query, None] ^ values[reference])


def describe(values):
    values = np.asarray(values)
    return {"n": len(values), "p01": float(np.quantile(values, .01)),
            "p05": float(np.quantile(values, .05)), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95)), "mean": float(np.mean(values)),
            "at_most_6": int(np.sum(values <= 6)), "at_most_10": int(np.sum(values <= 10))}


def nearest(phash, dhash, queries, refs, blocks=None, components=None):
    best_p, best_d = [], []
    for start in range(0, len(queries), 256):
        query = queries[start:start+256]
        p, d = distances(phash, query, refs), distances(dhash, query, refs)
        if blocks is not None:
            allowed = np.abs(blocks[query, None] - blocks[refs]) >= 2
            p = np.where(allowed, p, 65)
            d = np.where(allowed, d, 65)
        if components is not None:
            allowed = components[query, None] != components[refs]
            p = np.where(allowed, p, 65)
            d = np.where(allowed, d, 65)
        best_p.extend(p.min(axis=1))
        best_d.extend(d.min(axis=1))
    return {"phash": describe(best_p), "dhash": describe(best_d)}


def candidates(phash, dhash, thumbnails, paths, groups, left, right):
    pairs = []
    for start in range(0, len(left), 256):
        query = left[start:start+256]
        p, d = distances(phash, query, right), distances(dhash, query, right)
        # Broad dual-hash filter, followed by color thumbnail error and visual review.
        rows, cols = np.where(((p <= 10) & (d <= 12)) | ((p <= 6) | (d <= 6)))
        for row, col in zip(rows, cols):
            i, j = query[row], right[col]
            mae = float(np.abs(thumbnails[i].astype(np.int16) - thumbnails[j]).mean())
            pairs.append({"first": paths[i], "second": paths[j], "first_split": groups[i],
                          "second_split": groups[j], "phash": int(p[row,col]),
                          "dhash": int(d[row,col]), "thumbnail_mae": mae})
    return sorted(pairs, key=lambda pair: pair["thumbnail_mae"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-features", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8-sig"))
    manifests = {split: (ROOT / f"india_{split}.txt").read_text().splitlines()
                 for split in ("train", "val", "test")}
    membership = {path: split for split, paths in manifests.items() for path in paths}
    paths = sorted(membership)
    groups = np.array([membership[p] for p in paths])
    indices = np.array([int(Path(p).stem.rsplit("_",1)[-1]) for p in paths])
    blocks = indices // config["block_size"]
    if args.reuse_features and CACHE.exists():
        cached = np.load(CACHE)
        if cached["paths"].tolist() != paths:
            raise ValueError("Feature cache paths differ from manifest; regenerate cache")
        phash, dhash, thumbnails = cached["phash"], cached["dhash"], cached["thumbnails"]
    else:
        phash, dhash, thumbnails = extract_features([ROOT / p for p in paths])
        np.savez_compressed(CACHE, paths=paths, phash=phash, dhash=dhash, thumbnails=thumbnails)
    rng = np.random.default_rng(config["seed"])
    train = np.flatnonzero(groups == "train")
    test = np.flatnonzero(groups == "test")
    val = np.flatnonzero(groups == "val")
    control = rng.choice(train, len(test), replace=False)
    report = {"nearest": {"test_to_train": nearest(phash, dhash, test, train),
                           "val_to_train": nearest(phash, dhash, val, train),
                           "train_to_distant_train": nearest(phash, dhash, control, train, blocks)}}
    gap_stats = {}
    for gap in (1, 2, 5, 10, 100):
        first = np.flatnonzero(np.isin(indices + gap, indices))
        second = np.searchsorted(indices, indices[first] + gap)
        gap_stats[str(gap)] = {"phash": describe(np.bitwise_count(phash[first] ^ phash[second])),
                               "dhash": describe(np.bitwise_count(dhash[first] ^ dhash[second]))}
    distant_a = rng.integers(len(paths), size=20000)
    distant_b = rng.integers(len(paths), size=20000)
    mask = abs(blocks[distant_a] - blocks[distant_b]) >= 2
    distant_a, distant_b = distant_a[mask], distant_b[mask]
    gap_stats["random_distant"] = {"phash": describe(np.bitwise_count(phash[distant_a] ^ phash[distant_b])),
                                    "dhash": describe(np.bitwise_count(dhash[distant_a] ^ dhash[distant_b]))}
    report["filename_gap"] = gap_stats
    edges = list(similarity_edges((phash, dhash, thumbnails), config["similarity_thresholds"]))
    report["grouping_rule"] = {
        "all_pairs_matching": len(edges),
        "cross_split_pairs": sum(groups[i] != groups[j] for i, j in edges),
        "by_split_pair": {
            f"{a}_to_{b}": sum({groups[i], groups[j]} == {a, b} for i, j in edges)
            for a, b in (("test","train"), ("val","train"), ("test","val"))
        },
    }
    geometry_cache = Path("data/leakage_geometry.json")
    group_file = ROOT / "similarity_groups.json"
    extra = []
    candidate_count = None
    if group_file.exists():
        evidence = json.loads(group_file.read_text())
        lookup = {Path(path).name: i for i, path in enumerate(paths)}
        extra = [(lookup[a], lookup[b]) for a, b in evidence["geometric_edges"]]
        candidate_count = evidence.get("geometry_candidates")
        reviewed = [(lookup[a], lookup[b]) for a, b in evidence["reviewed_edges"]]
        report["reviewed_pairs"] = {
            "count": len(reviewed),
            "cross_split_pairs": sum(groups[i] != groups[j] for i, j in reviewed),
        }
        component_ids = np.empty(len(paths), dtype=int)
        for component, names in enumerate(evidence["groups"]):
            component_ids[[lookup[name] for name in names]] = component
        report["nearest"]["train_to_other_components"] = nearest(
            phash, dhash, control, train, components=component_ids)
    elif geometry_cache.exists():
        geometry = json.loads(geometry_cache.read_text())
        if geometry["paths"] != paths or geometry["thresholds"] != config["similarity_thresholds"]:
            raise ValueError("Geometry cache differs from the input paths or thresholds")
        extra = geometry["edges"]
        candidate_count = geometry["candidate_count"]
    if extra:
        report["geometric_verification"] = {
            "candidates": candidate_count,
            "verified_pairs": len(extra),
            "cross_split_pairs": sum(groups[i] != groups[j] for i, j in extra),
            "by_split_pair": {
                f"{a}_to_{b}": sum({groups[i], groups[j]} == {a, b} for i, j in extra)
                for a, b in (("test","train"), ("val","train"), ("test","val"))
            },
        }
    report["cross_split_candidates"] = {}
    for first, second in (("test","train"), ("val","train"), ("test","val")):
        pairs = candidates(phash, dhash, thumbnails, paths, groups,
                           np.flatnonzero(groups == first), np.flatnonzero(groups == second))
        report["cross_split_candidates"][f"{first}_to_{second}"] = {
            "candidate_count": len(pairs),
            "mae_le_10": sum(p["thumbnail_mae"] <= 10 for p in pairs),
            "mae_le_15": sum(p["thumbnail_mae"] <= 15 for p in pairs),
            "closest": pairs[:50]}
        print(f"{first}->{second}: {len(pairs)} candidates, closest MAE "
              f"{pairs[0]['thumbnail_mae'] if pairs else None}", flush=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
