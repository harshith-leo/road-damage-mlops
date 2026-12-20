# SPDX-License-Identifier: AGPL-3.0-only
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


def test_calibrated_thresholds_and_two_feature_agreement():
    from src.monitoring.drift import calibrated_reference
    values = np.linspace(0, 100, 250)
    base = histogram_reference(values, 10)
    thresholds = calibrated_reference({"a":base,"b":base,"c":base},
                                      {"a":[0,.1,.2],"b":[0,.1,.2],"c":[0,.1,.2]})
    assert thresholds["a"]["alert_threshold"] == np.percentile([0,.1,.2],99)
    config={"min_window_images":250,"window_images":250,"psi_threshold":.25,"psi_smoothing":.5,
            "required_flags":2,"strict_threshold":True}
    one=compare(thresholds,{"a":values+300,"b":values,"c":values},config,250)
    two=compare(thresholds,{"a":values+300,"b":values+300,"c":values},config,250)
    assert one["status"]=="normal" and two["status"]=="shifted"
    tied=calibrated_reference({"a":base,"b":base},{"a":[0,0],"b":[0,0]})
    assert compare(tied,{"a":values,"b":values},config,250)["status"]=="normal"
    assert compare(thresholds,{"a":[],"b":[],"c":[]},config,249)["status"]=="insufficient data"
    import pytest
    with pytest.raises(ValueError,match="calibrated window"):
        compare(thresholds,{"a":values,"b":values,"c":values},config,500)
    proxy={**config,"required_flags":1}
    assert compare(thresholds,{"a":values+300,"b":values,"c":values},proxy,250)["status"]=="shifted"
