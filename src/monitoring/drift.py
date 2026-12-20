# SPDX-License-Identifier: AGPL-3.0-only
"""Versioned histogram references and drift scores, with no image dependencies in artifacts."""
import numpy as np


def histogram_reference(values, bins):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Reference requires finite observations")
    # Include the reference extremes as boundary bins, even for constant dimensions.
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
    if len(edges) == 1:
        edges = np.array([edges[0] - .5, edges[0] + .5])
    counts = np.histogram(values, bins=np.r_[-np.inf, edges, np.inf])[0]
    return {"edges": edges.tolist(), "counts": counts.tolist(), "n": len(values)}


def psi(reference, values, smoothing):
    observed = np.histogram(values, bins=np.r_[-np.inf, reference["edges"], np.inf])[0]
    expected = np.asarray(reference["counts"], dtype=float)
    p = (expected + smoothing) / (expected.sum() + smoothing * len(expected))
    q = (observed + smoothing) / (observed.sum() + smoothing * len(observed))
    return float(np.sum((q - p) * np.log(q / p)))


def calibrated_reference(reference, scores, percentile=99):
    """Freeze feature thresholds from clean windows, without changing their histograms."""
    return {name: {**baseline, "alert_threshold": float(np.percentile(scores[name], percentile))}
            for name, baseline in reference.items()}


def compare(reference, observations, config, image_count):
    if image_count < config["min_window_images"]:
        return {"status": "insufficient data", "images": image_count, "features": {}}
    if config.get("window_images") and image_count != config["window_images"]:
        raise ValueError("Drift thresholds require the calibrated window size")
    features = {}
    for name, baseline in reference.items():
        values = observations[name]
        if not len(values):
            features[name] = {"status": "insufficient data", "observations": 0}
            continue
        score = psi(baseline, values, config["psi_smoothing"])
        threshold = baseline.get("alert_threshold", config["psi_threshold"])
        features[name] = {"psi": score, "threshold": threshold, "flagged": score > threshold if config.get("strict_threshold") else score >= threshold, "observations": len(values)}
    required = config.get("required_flags", 1)
    flagged = sum(row.get("flagged", False) for row in features.values()) >= required
    return {"status": "shifted" if flagged else "normal", "images": image_count, "features": features, "required_flags": required}
