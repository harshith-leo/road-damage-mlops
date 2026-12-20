# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path

import pytest

from src.data.prepare import Sample, block_split, parse_boxes


def test_voc_conversion(tmp_path):
    annotation = tmp_path / "sample.xml"
    annotation.write_text(
        "<annotation><size><width>100</width><height>200</height></size>"
        "<object><name>D40</name><bndbox><xmin>10</xmin><ymin>20</ymin>"
        "<xmax>30</xmax><ymax>60</ymax></bndbox></object>"
        "<object><name>D99</name></object></annotation>"
    )
    boxes, extras = parse_boxes(annotation, (100, 200), ["D00", "D40"])
    assert boxes[0] == pytest.approx((1, .2, .2, .2, .2))
    assert extras == {"D99": 1}
    with pytest.raises(ValueError):
        parse_boxes(annotation, (200, 200), ["D00", "D40"])


def test_block_split_disjoint_and_reproducible():
    samples = [Sample(Path(f"India_{i:06}.jpg"), "India", str(i), 0, [], (100,100))
               for i in range(1000)]
    first = block_split(samples, 42, 20, [.7,.15,.15])
    assert first == block_split(samples, 42, 20, [.7,.15,.15])
    groups = [{int(s.image.stem.split("_")[1]) // 20 for s in subset}
              for subset in first.values()]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    assert sum(map(len, first.values())) == len(samples)

@pytest.mark.real_data
def test_prepared_manifests_share_holdout():
    root = Path("data/prepared")
    if not (root / "combined_test.txt").is_file():
        pytest.skip("Run data preparation to validate real manifests")
    sets = {}
    for variant in ("india", "combined"):
        for split in ("train", "val", "test"):
            paths = (root / f"{variant}_{split}.txt").read_text().splitlines()
            assert len(paths) == len(set(paths))
            sets[variant, split] = set(paths)
            for path in paths:
                assert (root / path).is_file()
                label = root / path.replace("/images/", "/labels/").replace(".jpg", ".txt")
                assert label.is_file()
    for split in ("val", "test"):
        assert sets["india", split] == sets["combined", split]
        assert all("/India/" in p for p in sets["combined", split])
    assert not sets["india", "val"] & sets["india", "test"]
    assert not sets["combined", "train"] & (sets["india", "val"] | sets["india", "test"])
    assert sets["india", "train"] <= sets["combined", "train"]

@pytest.mark.parametrize("class_index,code", list(enumerate(["D00", "D10", "D20", "D40"])))
def test_all_class_ids_and_edge_box(tmp_path, class_index, code):
    annotation = tmp_path / "sample.xml"
    annotation.write_text(
        f"<annotation><size><width>100</width><height>200</height></size>"
        f"<object><name>{code}</name><bndbox><xmin>0</xmin><ymin>0</ymin>"
        "<xmax>100</xmax><ymax>200</ymax></bndbox></object></annotation>"
    )
    boxes, _ = parse_boxes(annotation, (100, 200), ["D00", "D10", "D20", "D40"])
    assert boxes == [(class_index, .5, .5, 1., 1.)]


@pytest.mark.parametrize("xmin,xmax", [(10, 10), (-1, 30), (30, 20), (20, 101)])
def test_invalid_boxes_rejected(tmp_path, xmin, xmax):
    annotation = tmp_path / "sample.xml"
    annotation.write_text(
        "<annotation><size><width>100</width><height>200</height></size>"
        f"<object><name>D00</name><bndbox><xmin>{xmin}</xmin><ymin>20</ymin>"
        f"<xmax>{xmax}</xmax><ymax>60</ymax></bndbox></object></annotation>"
    )
    with pytest.raises(ValueError, match="Invalid bounding box"):
        parse_boxes(annotation, (100, 200), ["D00", "D10", "D20", "D40"])


def test_similarity_components_are_transitive_and_reproducible():
    from src.data.similarity import assign_groups, connected_groups

    groups = connected_groups(20, [(0, 4), (4, 9), (12, 17)])
    first = assign_groups(groups, 42, [.7, .15, .15])
    assert first == assign_groups(groups, 42, [.7, .15, .15])
    membership = {index: split for split, indices in first.items() for index in indices}
    assert len(membership) == sum(map(len, first.values())) == 20
    assert membership[0] == membership[4] == membership[9]
    assert membership[12] == membership[17]
    assert set(membership) == set(range(20))


@pytest.mark.real_data
def test_prepared_similarity_groups_disjoint_and_reproducible():
    import json
    import yaml
    from src.data.similarity import assign_groups

    root = Path("data/prepared")
    evidence_path = root / "similarity_groups.json"
    if not evidence_path.is_file():
        pytest.skip("Run updated content-based preparation")
    evidence = json.loads(evidence_path.read_text())
    config = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8-sig"))
    names = sorted(p.name for p in (root / "images/India").glob("*.jpg"))
    index = {name: i for i, name in enumerate(names)}
    groups = [[index[name] for name in group] for group in evidence["groups"]]
    flat = [i for group in groups for i in group]
    assert sorted(flat) == list(range(len(names)))
    expected = assign_groups(groups, config["seed"], config["fractions"])
    membership = {}
    for split, indices in expected.items():
        actual = [Path(p).name for p in (root / f"india_{split}.txt").read_text().splitlines()]
        assert actual == [names[i] for i in indices]
        for name in actual:
            assert name not in membership
            membership[name] = split
    for first, second in evidence["geometric_edges"] + evidence["reviewed_edges"]:
        assert membership[first] == membership[second]

def test_similarity_rule_matches_visual_pairs():
    import numpy as np
    import yaml
    from src.data.similarity import similarity_edges

    config = yaml.safe_load(Path("configs/data.yaml").read_text(encoding="utf-8-sig"))
    phash = np.array([0, 1, (1 << 64) - 1], dtype=np.uint64)
    dhash = np.array([0, 3, (1 << 64) - 1], dtype=np.uint64)
    thumbnails = np.stack([np.full((32, 32, 3), level, dtype=np.uint8)
                           for level in (100, 105, 230)])
    assert list(similarity_edges((phash, dhash, thumbnails), config["similarity_thresholds"])) == [(0, 1)]


def test_empty_annotation_remains_negative(tmp_path):
    annotation = tmp_path / "empty.xml"
    annotation.write_text("<annotation><size><width>100</width><height>200</height></size></annotation>")
    boxes, extras = parse_boxes(annotation, (100, 200), ["D00", "D10", "D20", "D40"])
    assert boxes == []
    assert not extras
