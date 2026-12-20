# SPDX-License-Identifier: AGPL-3.0-only
from types import SimpleNamespace

import pytest

from src.training.metrics import summarize_metrics
from src.training.data import label_path


def test_macro_averages_map_class_indices_correctly():
    box = SimpleNamespace(ap_class_index=[2, 0, 3, 1],
                          class_result=lambda i: [(0.8, 0.7, .8, .4),
                                                  (0.6, 0.5, .6, .3),
                                                  (0.4, 0.3, .4, .2),
                                                  (0.0, 0.0, .0, .0)][i])
    result = summarize_metrics(SimpleNamespace(box=box), ["D00", "D10", "D20", "D40"],
                               {"D00": 20, "D10": 8, "D20": 30, "D40": 40})
    assert result["map50_4"] == pytest.approx(.45)
    assert result["map50_3"] == pytest.approx(.6)
    assert result["map50_95_3"] == pytest.approx(.3)
    assert result["classes"]["D10"]["instances"] == 8
    assert result["classes"]["D10"]["warning"] == "insufficient data, do not compare models on it"


def test_label_path():
    from pathlib import Path
    assert label_path(Path("images/India/example.jpg")) == Path("labels/India/example.txt")

def test_training_view_does_not_require_test_files(tmp_path):
    import yaml
    from src.training.data import training_view

    root = tmp_path / "prepared"
    view = tmp_path / "view"
    (root / "images/India").mkdir(parents=True)
    (root / "labels/India").mkdir(parents=True)
    classes = ["D00", "D10", "D20", "D40"]
    for split in ("train", "val"):
        rel = f"images/India/{split}.jpg"
        (root / rel).write_bytes(b"fixture")
        (root / f"labels/India/{split}.txt").write_text("0 .5 .5 .2 .2\n")
        (root / f"india_{split}.txt").write_text(rel + "\n")
    data, counts = training_view({"data_root": str(root)}, view, classes, "full")
    assert counts["train"] == {"D00": 1, "D10": 0, "D20": 0, "D40": 0}
    assert counts["val"] == counts["train"]
    assert "test" not in yaml.safe_load(data.read_text())
    assert not (view / "test.txt").exists()
