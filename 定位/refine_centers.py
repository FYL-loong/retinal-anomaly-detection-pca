"""Prediction-time functions. Configuration is a small set of fixed coefficients."""

import json
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def shift(small, point, target):
    """Estimate a local update from brightness, vessel-suppressed macular darkness or disc boundary contrast."""
    x, y = point
    patch = cv2.getRectSubPix(small, (123, 123), (float(x), float(y))).astype("float32")
    grid = np.arange(-61, 62, dtype="float32")
    xx, yy = np.meshgrid(grid, grid)
    g = patch[:, :, 1]
    if target == "disc":
        # Use the fastest outward intensity drop on each ray after closing narrow vessels.
        filtered = cv2.morphologyEx(
            0.65 * g + 0.35 * patch[:, :, 2],
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        )
        filtered = cv2.GaussianBlur(filtered, (0, 0), 2.0)
        angles = np.arange(72, dtype="float32") * np.pi / 36
        rays = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        radii = np.arange(11, 44, dtype="float32")
        samples = 61 + rays[:, None, :] * radii[None, :, None]
        intensities = cv2.remap(filtered, samples.astype("float32"), None, cv2.INTER_LINEAR)
        drop = intensities[:, :-5] - intensities[:, 5:]
        strength = drop.max(1)
        r = radii[drop.argmax(1)] + 2.5
        # Opposite-ray half differences approximate the offset in that direction.
        weights = np.minimum(strength[:36], strength[36:]).clip(0, 40)
        delta = (r[:36] - r[36:]) / 2
        direction = rays[:36]
        step = np.linalg.solve(
            (direction.T * weights) @ direction + 15 * np.eye(2),
            (direction.T * weights) @ delta,
        )
        cleaned = cv2.GaussianBlur(filtered, (0, 0), 9)
        smooth = cleaned
        support = 26
    else:
        closed = cv2.morphologyEx(
            g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )
        smooth = -cv2.GaussianBlur(closed, (0, 0), 5)
        support = 18
        response = smooth - cv2.GaussianBlur(smooth, (0, 0), 12)
        peak = response - 0.025 * (xx * xx + yy * yy)
        idx = np.unravel_index(peak.argmax(), peak.shape)
        step = np.array([xx[idx], yy[idx]], float)
    center = (xx * xx + yy * yy) <= support**2
    mass = (smooth - np.percentile(smooth[center], 60)).clip(0) * center
    delta = np.array([(mass * xx).sum(), (mass * yy).sum()]) / max(1.0, float(mass.sum()))
    return np.array([step, delta])


def build(small, values):
    base, flip = values[:2]
    left = 0.5 * (base[0] + flip[0])
    if np.linalg.norm(base[0] - flip[0]) > 30:
        left = base[0]
    return dict(
        raw=base,
        flip=flip,
        disc=shift(small, left, "disc"),
        fovea=shift(small, base[1], "fovea"),
    )


def refine(features, params):
    raw, flip = features["raw"], features["flip"]
    result = raw.copy()
    for j, name in enumerate(("disc", "fovea")):
        weight, cap, radial, moment = params[name]
        step = flip[j] - raw[j]
        if np.linalg.norm(step) <= cap:
            result[j] += weight * step
        result[j] += np.array([radial, moment]) @ features[name]
    return result


def detect(small, detector, params=None):
    if params is None:
        params = json.loads((HERE / "locked.json").read_text(encoding="utf8"))
    base = np.asarray(detector.detect(small))
    mirrored = np.asarray(detector.detect(cv2.flip(small, 1)))
    mirrored[:, 0] = 511 - mirrored[:, 0]
    return refine(build(small, [base, mirrored]), params)
