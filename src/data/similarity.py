# SPDX-License-Identifier: AGPL-3.0-only
"""Content-based grouping for road image splits."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import random

import cv2
import numpy as np
from PIL import Image
from scipy.fft import dctn


def extract_features(paths):
    phashes, dhashes, thumbnails = [], [], []
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            gray = image.convert("L")
            coefficients = dctn(np.asarray(gray.resize((32, 32)), dtype=float), norm="ortho")[:8, :8]
            bits = coefficients > np.median(coefficients.ravel()[1:])
            phashes.append(int.from_bytes(np.packbits(bits).tobytes(), "big"))
            pixels = np.asarray(gray.resize((9, 8)))
            dhashes.append(int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "big"))
            thumbnails.append(np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.uint8))
        if (i + 1) % 1000 == 0:
            print(f"Hashed {i+1}/{len(paths)} images", flush=True)
    return np.array(phashes, dtype=np.uint64), np.array(dhashes, dtype=np.uint64), np.array(thumbnails)


def similarity_edges(features, thresholds, batch_size=256):
    """Enumerate all pairs meeting the conservative visual-similarity rule."""
    phash, dhash, thumbnails = features
    pixels = thumbnails.reshape(len(thumbnails), -1).astype(np.float32)
    norms = (pixels * pixels).sum(axis=1)
    for start in range(0, len(pixels), batch_size):
        query = np.arange(start, min(start + batch_size, len(pixels)))
        reference = np.arange(start, len(pixels))
        pd = np.bitwise_count(phash[query, None] ^ phash[reference])
        dd = np.bitwise_count(dhash[query, None] ^ dhash[reference])
        hash_ok = ((pd <= thresholds["phash"]) & (dd <= thresholds["dhash"])) | (
            (pd <= thresholds["either_hash"]) | (dd <= thresholds["either_hash"]))
        squared = norms[query, None] + norms[reference] - 2 * pixels[query] @ pixels[reference].T
        color_ok = squared <= thresholds["thumbnail_rmse"] ** 2 * pixels.shape[1]
        rows, cols = np.where((hash_ok | color_ok) & (query[:, None] < reference))
        for row, col in zip(rows, cols):
            i, j = int(query[row]), int(reference[col])
            mae = float(np.abs(thumbnails[i].astype(np.int16) - thumbnails[j]).mean())
            if ((hash_ok[row, col] and mae <= thresholds["hash_thumbnail_mae"])
                    or (color_ok[row, col] and mae <= thresholds["color_thumbnail_mae"])):
                yield i, j



def geometry_candidates(features, groups, thresholds, batch_size=256):
    """Broader search for shifted frames, excluding already connected pairs."""
    phash, dhash, thumbnails = features
    membership = np.empty(len(thumbnails), dtype=int)
    for group_id, group in enumerate(groups):
        membership[group] = group_id
    pixels = thumbnails.reshape(len(thumbnails), -1).astype(np.float32)
    norms = (pixels * pixels).sum(axis=1)
    for start in range(0, len(pixels), batch_size):
        query = np.arange(start, min(start + batch_size, len(pixels)))
        reference = np.arange(start, len(pixels))
        pd = np.bitwise_count(phash[query, None] ^ phash[reference])
        dd = np.bitwise_count(dhash[query, None] ^ dhash[reference])
        squared = norms[query, None] + norms[reference] - 2 * pixels[query] @ pixels[reference].T
        broad = ((pd <= thresholds["geometry_phash"]) | (dd <= thresholds["geometry_dhash"]) |
                 (squared <= thresholds["geometry_rmse"] ** 2 * pixels.shape[1]))
        rows, cols = np.where(broad & (query[:, None] < reference) &
                             (membership[query, None] != membership[reference]))
        yield from ((int(query[row]), int(reference[col])) for row, col in zip(rows, cols))


def geometric_edges(paths, pairs, thresholds):
    """Verify candidates using local keypoints and spatially consistent matches."""
    cv2.setNumThreads(1)

    def describe(path):
        with Image.open(path) as image:
            gray = np.asarray(image.convert("L").resize((512, 512)))
        orb = cv2.ORB_create(nfeatures=thresholds["orb_features"])
        keypoints, descriptors = orb.detectAndCompute(gray, None)
        return np.array([point.pt for point in keypoints], dtype=np.float32), descriptors

    with ThreadPoolExecutor(max_workers=thresholds["geometry_workers"]) as pool:
        local = list(pool.map(describe, paths))
        print(f"Extracted ORB features for {len(local)} images; verifying {len(pairs)} candidate pairs", flush=True)

        def verify(pair):
            first, second = pair
            xy1, desc1 = local[first]
            xy2, desc2 = local[second]
            if desc1 is None or desc2 is None or len(desc2) < 2:
                return None
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
            neighbors = matcher.knnMatch(desc1, desc2, k=2)
            good = [m for matches in neighbors if len(matches) == 2
                    for m, n in [matches] if m.distance < thresholds["orb_ratio"] * n.distance]
            if len(good) < thresholds["orb_min_inliers"]:
                return None
            cv2.setRNGSeed(42)
            _, mask = cv2.findHomography(np.array([xy1[m.queryIdx] for m in good]),
                                         np.array([xy2[m.trainIdx] for m in good]),
                                         cv2.RANSAC, thresholds["orb_ransac_pixels"])
            if mask is not None:
                inliers = int(mask.sum())
                if inliers >= thresholds["orb_min_inliers"] and inliers / len(good) >= thresholds["orb_min_fraction"]:
                    return pair
            return None

        return [pair for pair in pool.map(verify, pairs) if pair is not None]

def connected_groups(count, edges):
    parents = list(range(count))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for first, second in edges:
        parents[root(first)] = root(second)
    groups = defaultdict(list)
    for index in range(count):
        groups[root(index)].append(index)
    return list(groups.values())


def assign_groups(groups, seed, fractions):
    """Seeded size-aware allocation, without examining labels."""
    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)
    shuffled.sort(key=len, reverse=True)
    total = sum(map(len, shuffled))
    targets = [round(total * fractions[0]), round(total * fractions[1])]
    targets.append(total - sum(targets))
    splits = [[], [], []]
    for group in shuffled:
        remaining = [target - len(split) for target, split in zip(targets, splits)]
        chosen = max(range(3), key=lambda i: remaining[i] / targets[i])
        splits[chosen].extend(group)
    return dict(zip(("train", "val", "test"), splits))


def content_split(samples, config, features=None, extra_edges=None, geometry_candidate_count=None):
    """Return a deterministic split and evidence about grouped image pairs."""
    ordered = sorted(samples, key=lambda sample: sample.image.name)
    if features is None:
        features = extract_features([sample.image for sample in ordered])
    edges = list(similarity_edges(features, config["similarity_thresholds"]))
    groups = connected_groups(len(ordered), edges)
    if extra_edges is None:
        candidates = list(geometry_candidates(features, groups, config["similarity_thresholds"]))
        geometry_candidate_count = len(candidates)
        extra_edges = geometric_edges([sample.image for sample in ordered], candidates, config["similarity_thresholds"])
    index_by_name = {sample.image.name: i for i, sample in enumerate(ordered)}
    reviewed_edges = [(index_by_name[first], index_by_name[second])
                      for first, second in config.get("reviewed_similarity_pairs", [])]
    groups = connected_groups(len(ordered), [*edges, *extra_edges, *reviewed_edges])
    assignments = assign_groups(groups, config["seed"], config["fractions"])
    splits = {split: [ordered[i] for i in indices] for split, indices in assignments.items()}
    membership = {index: split for split, indices in assignments.items() for index in indices}
    summary = {"candidate_edges": len(edges), "geometry_candidates": geometry_candidate_count, "geometric_edges": len(extra_edges), "reviewed_edges": len(reviewed_edges), "components": len(groups),
               "largest_component": max(map(len, groups)),
               "images_in_multiframe_components": sum(len(g) for g in groups if len(g) > 1),
               "cross_split_edges": sum(membership[i] != membership[j] for i, j in [*edges, *extra_edges, *reviewed_edges])}
    evidence = {
        "groups": [[ordered[i].image.name for i in group] for group in groups],
        "geometry_candidates": geometry_candidate_count,
        "geometric_edges": [[ordered[i].image.name, ordered[j].image.name] for i, j in extra_edges],
        "reviewed_edges": config.get("reviewed_similarity_pairs", []),
    }
    return splits, summary, evidence
