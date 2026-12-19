"""Shared image statistics on oriented BGR pixels before model preprocessing."""
import cv2
import numpy as np

FEATURES = ("width", "height", "brightness", "contrast", "blur")


def image_statistics(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    return {"width": width, "height": height, "brightness": float(gray.mean()),
            "contrast": float(gray.std()), "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var())}
