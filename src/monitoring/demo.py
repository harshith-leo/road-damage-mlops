# SPDX-License-Identifier: AGPL-3.0-only
"""Unlabelled input corruptions and calibrated demo entry point."""
import cv2
import numpy as np


def corrupt(image, kind, strength, rng):
    if kind == "darkening":
        return np.clip(image.astype(np.float32) * strength, 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), strength)
    if kind == "noise":
        return np.clip(image.astype(np.float32) + rng.normal(0, strength, image.shape), 0, 255).astype(np.uint8)
    if kind == "downscaling":
        return cv2.resize(image, None, fx=strength, fy=strength, interpolation=cv2.INTER_AREA)
    raise ValueError(kind)



def run():
    from src.monitoring.recalibrate import evaluate
    from src.monitoring.recalibration_report import render
    evaluate()
    render()


if __name__ == "__main__":
    run()
