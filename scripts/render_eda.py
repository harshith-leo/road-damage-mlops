# SPDX-License-Identifier: AGPL-3.0-only
"""Render the data audit as Markdown from saved measurements."""
import json
from pathlib import Path

import yaml


def main():
    report = json.loads(Path("reports/eda.json").read_text(encoding="utf-8"))
    config = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8-sig"))
    classes = config["classes"]
    lines = ["# RDD2022 exploratory data analysis", "",
             "Measurements are from [eda.json](eda.json). Official test images have no labels.", "",
             "## Source audit", "",
             "| Country | Train images | XMLs | Official test | Valid empty XML | No target labels | Missing pairs | Audit errors |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for country, stats in report["countries"].items():
        lines.append(f"| {country} | {stats['train_images']} | {stats['xmls']} | "
                     f"{stats['official_test_images']} | {stats['empty_xml']} | {stats['no_target']} | "
                     f"{len(stats['missing_xml']) + len(stats['missing_image'])} | "
                     f"{len(stats['errors']) + len(stats['official_test_errors'])} |")
    lines.extend(["", "| Country | " + " | ".join(classes) + " | Extra label codes |",
                  "|---|" + "---:|" * len(classes) + "---|"])
    for country, stats in report["countries"].items():
        counts = " | ".join(str(stats["instances"].get(c, 0)) for c in classes)
        extras = ", ".join(f"{c} ({n})" for c, n in sorted(stats["extra_classes"].items()))
        lines.append(f"| {country} | {counts} | {extras or 'None'} |")
    lines.extend(["", "Non-target codes are dropped from labels. Images are retained if valid, including those with only excluded labels.",
                  "", "### Resolutions"])
    for country, stats in report["countries"].items():
        lines.extend(["", f"- {country} train: {stats['resolutions']}; official test: {stats['official_test_resolutions']}."])
    duplicates = report["exact_duplicates"]
    lines.extend(["", "## Split and leakage audit", "",
                  f"Byte-identical duplicates removed: {len(duplicates)}. Conflicting labels among those duplicates: "
                  f"{sum(d['label_conflict'] for d in duplicates)}. India takes priority over the other countries.",
                  f"Suspected visually similar adjacent India pairs: {report['near_adjacent_pairs']}. "
                  f"These include {report['cross_split_near_adjacent_pairs']} across split boundaries. "
                  f"A suspicion is a pair within {config['near_duplicate_index_gap']} filename indices and "
                  f"{config['near_duplicate_hash_distance']} differing bits of a 64-bit difference hash.",
                  "This historical adjacent-file heuristic is insufficient because filenames do not encode collection order. See [leakage_check.md](leakage_check.md).",
                  f"Content grouping found {report['similarity_groups']['candidate_edges']} perceptual/color-similarity pairs, "
                  f"{report['similarity_groups']['geometric_edges']} additional geometrically verified pairs, "
                  f"and {report['similarity_groups']['reviewed_edges']} manually reviewed links.",
                  f"The {report['similarity_groups']['components']} connected components were split together; "
                  f"{report['similarity_groups']['cross_split_edges']} detected links cross splits. "
                  f"The largest component contains {report['similarity_groups']['largest_component']} images, so the class mix differs across splits.",
                  "Unknown route IDs and imperfect visual matching leave residual geographic overlap possible.",
                  "", "| Split | Images | Share | No target | " + " | ".join(classes) + " |",
                  "|---|---:|---:|---:|" + "---:|" * len(classes)])
    total = sum(s["images"] for s in report["india_splits"].values())
    for name, stats in report["india_splits"].items():
        counts = " | ".join(str(stats["instances"].get(c, 0)) for c in classes)
        lines.append(f"| {name} | {stats['images']} | {stats['images']/total:.1%} | {stats['no_target']} | {counts} |")
    lines.extend(["", "The combined manifest adds the unique Japan and Czech samples to India training only.",
                  "", "### Rare classes"])
    rare = [(split, c) for split, stats in report["india_splits"].items() if split != "train"
            for c in classes if stats["instances"].get(c, 0) < config["rare_class_instances"]]
    lines.append(", ".join(f"{split}/{c}" for split, c in rare) if rare else
                 "No class falls below the configured annotation-count warning threshold. Counts alone do not establish statistical reliability.")
    if rare:
        lines.append("Per-class AP and recall for these classes are unreliable with low annotation support. Preserve the held-out set across model comparisons.")
    d10 = report["countries"]["India"]["instances"]["D10"]
    lines.append(f"India D10 total: {d10} instances. D10 status: insufficient data, do not compare models on it. "
                 "All future model-result tables report four-class and D00/D20/D40 macro-average mAP50 and mAP50-95.")
    for stats in report["countries"].values():
        for error in stats["errors"]:
            lines.append(f"Excluded annotation or image: {error}.")
    lines.append("Extracted counts agree with the published file list; see [metadata_counts.csv](metadata_counts.csv).")
    lines.extend(["", "## Box sizes", "",
                  "Percentiles of box area and shorter side as fractions of image area and corresponding dimension. Small values indicate difficult small or thin targets.",
                  "", "| Country | Class | Area p10 / p50 / p90 | Short side p10 / p50 / p90 |",
                  "|---|---|---|---|"])
    for country, stats in report["unique_by_country"].items():
        for c, values in stats["box_distribution"].items():
            area = " / ".join(f"{v:.2%}" for v in values["area_fraction_p10_p50_p90"])
            side = " / ".join(f"{v:.2%}" for v in values["short_side_fraction_p10_p50_p90"])
            lines.append(f"| {country} | {c} | {area} | {side} |")
    lines.extend(["", "## Domain gap and licence", "",
                  "India images come from Delhi, Gurugram and Haryana, outside Mumbai. Vehicle-mounted smartphone imagery can differ from pedestrian phone images in viewpoint, distance, motion and lighting.",
                  "", "The [authors' repository](https://github.com/sekilab/RoadDamageDetector) states CC BY-SA 4.0 for images. "
                  "The [Figshare record](https://doi.org/10.6084/m9.figshare.21431547.v1) could not be opened using the available browser tool, so its license field remains unverified. "
                  "CC BY-SA requires attribution and share-alike terms for shared adaptations; keep all source and derived image previews local.",
                  "", "Arya et al. (2024). RDD2022: A multi-national image dataset for automatic road damage detection. "
                  "Geoscience Data Journal, 11(4), 846–862. [DOI](https://doi.org/10.1002/gdj3.260).", ""])
    Path("reports/eda.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

