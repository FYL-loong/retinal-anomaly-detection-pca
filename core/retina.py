import cv2
import numpy as np


def normalize(small, matrix, valid, reference):
    raw = cv2.warpAffine(small, matrix, (512, 512))
    pixels = raw[valid].astype(float)
    if len(pixels) < 2:
        raise ValueError("empty FOV")
    raw[valid] = np.clip(
        (pixels - pixels.mean(0)) / pixels.std(0).clip(1e-6) * reference.std(0)
        + reference.mean(0),
        0,
        255,
    )
    raw[~valid] = 0
    return raw
