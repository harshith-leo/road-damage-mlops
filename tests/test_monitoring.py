import numpy as np
from src.monitoring.drift import histogram_reference, compare, psi
from src.monitoring.statistics import image_statistics
from src.monitoring.demo import corrupt


def test_drift_identical_shift_and_minimum_window():
    values = np.linspace(10, 100, 200)
    baseline = histogram_reference(values, 10)
    config = {"min_window_images":100,"psi_threshold":.25,"psi_smoothing":.5}
    reference = {"brightness":baseline}
    assert psi(baseline, values, .5) == 0
    assert compare(reference, {"brightness":values}, config, 200)["status"] == "normal"
    assert compare(reference, {"brightness":values + 200}, config, 200)["status"] == "shifted"
    assert compare(reference, {"brightness":values[:20]}, config, 20)["status"] == "insufficient data"


def test_corruptions_and_input_statistics():
    rng = np.random.default_rng(42)
    image = rng.integers(50, 200, (80, 100, 3), dtype=np.uint8)
    original = image_statistics(image)
    assert image_statistics(corrupt(image,"darkening",.5,rng))["brightness"] < original["brightness"]
    assert image_statistics(corrupt(image,"blur",3,rng))["blur"] < original["blur"]
    assert image_statistics(corrupt(image,"noise",30,rng))["contrast"] > original["contrast"]
    assert image_statistics(corrupt(image,"downscaling",.5,rng))["width"] == 50
