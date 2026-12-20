# SPDX-License-Identifier: AGPL-3.0-only
"""Dataset views keep Ultralytics cache files outside the DVC snapshot."""
from collections import Counter
from pathlib import Path
from shutil import copyfile
import random

import yaml


def label_path(image):
    parts = list(image.parts)
    parts[parts.index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def classes_in_label(path):
    return [int(line.split()[0]) for line in path.read_text().splitlines() if line.strip()]


def manifest_paths(root, split, scope="india"):
    # India is always the held-out domain, regardless of training scope.
    prefix = scope if split == "train" else "india"
    return [Path(line) for line in (root / f"{prefix}_{split}.txt").read_text().splitlines() if line]


def choose_smoke(root, paths, limit, seed, class_count):
    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    selected = []
    remaining = set(range(class_count))
    # Cover each available class before filling the random smoke subset.
    for path in shuffled:
        present = set(classes_in_label(root / label_path(path))) & remaining
        if present:
            selected.append(path)
            remaining -= present
        if not remaining:
            break
    chosen = set(selected)
    selected.extend(path for path in shuffled if path not in chosen)
    return selected[:limit]


def copy_split(root, view, split, paths, classes):
    counts = Counter()
    for path in paths:
        for relative in (path, label_path(path)):
            target = view / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            # The source is a validated DVC snapshot and the view is local.
            if not target.exists():
                copyfile(root / relative, target)
        counts.update(classes[index] for index in classes_in_label(view / label_path(path)))
    manifest = view / f"{split}.txt"
    manifest.write_text("".join(f"{(view / path).resolve().as_posix()}\n" for path in paths), encoding="utf-8")
    return {code: counts[code] for code in classes}


def dataset_yaml(view, classes, include_test=False):
    path = view / ("evaluation.yaml" if include_test else "train.yaml")
    data = {"path": view.resolve().as_posix(), "train": "train.txt", "val": "val.txt",
            "names": dict(enumerate(classes))}
    if include_test:
        data["test"] = "test.txt"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path.resolve()


def training_view(config, view, classes, mode):
    root = Path(config["data_root"])
    counts = {}
    for split in ("train", "val"):
        paths = manifest_paths(root, split, config.get("scope", "india"))
        if mode == "smoke":
            paths = choose_smoke(root, paths, config["smoke"][f"{split}_images"],
                                 config["seed"], len(classes))
        counts[split] = copy_split(root, view, split, paths, classes)
    return dataset_yaml(view, classes), counts
