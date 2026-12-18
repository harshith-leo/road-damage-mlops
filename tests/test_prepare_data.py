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
