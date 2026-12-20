# SPDX-License-Identifier: AGPL-3.0-only
"""Audit RDD2022 and prepare deterministic YOLO datasets."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import random
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import yaml

from src.data.similarity import content_split


@dataclass
class Sample:
    image: Path
    country: str
    digest: str
    fingerprint: int
    boxes: list
    size: tuple


def parse_boxes(xml, size, classes):
    root = ET.parse(xml).getroot()
    width, height = size
    declared = tuple(int(root.findtext(f"size/{axis}")) for axis in ("width", "height"))
    if declared != size:
        raise ValueError(f"XML dimensions {declared} differ from image {size}")
    boxes, extras = [], Counter()
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in classes:
            extras[name] += 1
            continue
        x1, y1, x2, y2 = (float(obj.findtext(f"bndbox/{axis}"))
                          for axis in ("xmin", "ymin", "xmax", "ymax"))
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Invalid bounding box {name}: {x1,y1,x2,y2}")
        boxes.append((classes.index(name), (x1+x2)/2/width, (y1+y2)/2/height,
                      (x2-x1)/width, (y2-y1)/height))
    return boxes, extras


def block_split(samples, seed, block_size, fractions):
    groups = defaultdict(list)
    for sample in samples:
        index = int(sample.image.stem.rsplit("_", 1)[-1])
        groups[index // block_size].append(sample)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    first = round(len(keys) * fractions[0])
    second = round(len(keys) * sum(fractions[:2]))
    return {name: [sample for key in subset for sample in groups[key]]
            for name, subset in zip(("train", "val", "test"),
                                    (keys[:first], keys[first:second], keys[second:]))}


def fingerprint(image):
    pixels = np.asarray(image.convert("L").resize((9, 8)))
    bits = pixels[:, 1:] > pixels[:, :-1]
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def audit_country(directory, classes):
    country = directory.name
    images = {p.stem: p for p in sorted((directory / "train/images").glob("*.jpg"))}
    annotations = {p.stem: p for p in (directory / "train/annotations/xmls").glob("*.xml")}
    stats = {"train_images": len(images), "xmls": len(annotations),
             "missing_xml": sorted(images.keys() - annotations.keys()),
             "missing_image": sorted(annotations.keys() - images.keys()),
             "errors": [], "resolutions": Counter(), "instances": Counter(),
             "extra_classes": Counter(), "no_target": 0, "empty_xml": 0}
    samples = []
    for stem in sorted(images.keys() & annotations.keys()):
        path = images[stem]
        try:
            with Image.open(path) as image:
                image.load()
                size = image.size
                visual_hash = fingerprint(image)
            boxes, extras = parse_boxes(annotations[stem], size, classes)
            digest = sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError, TypeError, ET.ParseError) as exc:
            stats["errors"].append(f"{stem}: {exc}")
            continue
        stats["resolutions"][f"{size[0]}x{size[1]}"] += 1
        stats["extra_classes"].update(extras)
        stats["instances"].update(classes[box[0]] for box in boxes)
        stats["no_target"] += not boxes
        stats["empty_xml"] += not boxes and not extras
        samples.append(Sample(path, country, digest, visual_hash, boxes, size))
    test = sorted((directory / "test/images").glob("*.jpg"))
    stats["official_test_images"] = len(test)
    stats["official_test_errors"] = []
    stats["official_test_resolutions"] = Counter()
    for path in test:
        try:
            with Image.open(path) as image:
                image.load()
                stats["official_test_resolutions"][f"{image.width}x{image.height}"] += 1
        except OSError as exc:
            stats["official_test_errors"].append(f"{path.name}: {exc}")
    print(f"Audited {country}: {len(samples)} valid labeled images", flush=True)
    return samples, stats


def summarize(samples, classes):
    result = {"images": len(samples), "no_target": sum(not s.boxes for s in samples),
              "instances": Counter(), "box_distribution": {}}
    for index, name in enumerate(classes):
        boxes = [box for s in samples for box in s.boxes if box[0] == index]
        result["instances"][name] = len(boxes)
        if boxes:
            widths = np.array([b[3] for b in boxes])
            heights = np.array([b[4] for b in boxes])
            result["box_distribution"][name] = {
                "area_fraction_p10_p50_p90": np.quantile(widths * heights, [.1,.5,.9]).tolist(),
                "short_side_fraction_p10_p50_p90": np.quantile(np.minimum(widths, heights), [.1,.5,.9]).tolist()}
    return result



def write_split_outputs(output, config, unique, splits):
    india = config["holdout_country"]
    classes = config["classes"]
    for name, train_countries in (("india", config["countries"]),
                                  ("combined", config["experiment_countries"])):
        train = [s for c in train_countries for s in (splits["train"] if c == india else unique[c])]
        dataset_splits = {**splits, "train": train}
        manifest = {}
        for split, samples in dataset_splits.items():
            filename = f"{name}_{split}.txt"
            (output / filename).write_text("".join(f"./images/{s.country}/{s.image.name}\n"
                                                   for s in samples), encoding="utf-8")
            manifest[split] = filename
        (output / f"{name}.yaml").write_text(yaml.safe_dump(
            {**manifest, "names": dict(enumerate(classes))}, sort_keys=False), encoding="utf-8")
    previews = Path("reports/previews")
    previews.mkdir(parents=True, exist_ok=True)
    for sample in random.Random(config["seed"]).sample(
            [s for s in splits["train"] if s.boxes], config["preview_count"]):
        with Image.open(sample.image) as image:
            draw = ImageDraw.Draw(image)
            width, height = image.size
            for index, x, y, w, h in sample.boxes:
                rect = ((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height)
                draw.rectangle(rect, outline="red", width=3)
                draw.text(rect[:2], classes[index], fill="yellow", stroke_width=1, stroke_fill="black")
            image.save(previews / sample.image.name)

def prepare(config):
    raw, output = Path(config["raw_root"]), Path(config["output_root"])
    classes = config["classes"]
    countries = list(dict.fromkeys([config["holdout_country"], *config["countries"],
                                   *config["experiment_countries"]]))
    audit, unique, seen = {}, {}, {}
    duplicates = []
    for country in countries:
        samples, audit[country] = audit_country(raw / country, classes)
        unique[country] = []
        for sample in samples:
            if sample.digest in seen:
                previous = seen[sample.digest]
                duplicates.append({"first": previous.image.name, "duplicate": sample.image.name,
                                   "label_conflict": sorted(previous.boxes) != sorted(sample.boxes)})
                continue
            seen[sample.digest] = sample
            unique[country].append(sample)
    india = config["holdout_country"]
    splits, similarity, evidence = content_split(unique[india], config)
    assignments = {s.image.name: split for split, samples in splits.items() for s in samples}
    adjacent = []
    ordered = sorted(unique[india], key=lambda s: s.image.stem)
    for first, second in zip(ordered, ordered[1:]):
        gap = int(second.image.stem.rsplit("_", 1)[-1]) - int(first.image.stem.rsplit("_", 1)[-1])
        distance = (first.fingerprint ^ second.fingerprint).bit_count()
        if (gap <= config["near_duplicate_index_gap"] and
                distance <= config["near_duplicate_hash_distance"]):
            adjacent.append(assignments[first.image.name] != assignments[second.image.name])
    if output.exists():
        raise FileExistsError(f"{output} already exists; use a new output_root for regeneration")
    output.mkdir(parents=True)
    for country, samples in unique.items():
        image_dir = output / "images" / country
        label_dir = output / "labels" / country
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for sample in samples:
            shutil.copyfile(sample.image, image_dir / sample.image.name)
            (label_dir / f"{sample.image.stem}.txt").write_text(
                "".join(f"{b[0]} " + " ".join(f"{v:.8f}" for v in b[1:]) + "\n"
                        for b in sample.boxes), encoding="utf-8")
    write_split_outputs(output, config, unique, splits)
    (output / "similarity_groups.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    report = {"countries": audit, "exact_duplicates": duplicates,
              "near_adjacent_pairs": len(adjacent), "cross_split_near_adjacent_pairs": sum(adjacent),
              "similarity_groups": similarity,
              "india_splits": {k: summarize(v, classes) for k, v in splits.items()},
              "unique_by_country": {k: summarize(v, classes) for k, v in unique.items()}}
    Path("reports/eda.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    prepare(yaml.safe_load(Path(args.config).read_text(encoding="utf-8-sig")))

