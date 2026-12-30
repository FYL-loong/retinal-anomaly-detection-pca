"""CPU inference helpers. Input is uint8 BGR and an aligned bool field of view."""

from pathlib import Path
import json
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
PRESETS = {"flip": (512, True), "large": (640, False)}


def probability(net, bgr, variant):
    import torch

    size, reverse = PRESETS[variant]
    x = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    if reverse:
        x = cv2.flip(x, 1)
    with torch.inference_mode():
        tensor = torch.from_numpy(x.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        prob = torch.sigmoid(net(tensor.to(next(net.parameters()).device)))[0, 0].cpu().numpy()
    return cv2.flip(prob, 1) if reverse else prob


def resize(probability, shape):
    return cv2.resize(probability, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def combine(sources, shape, weights):
    score = np.zeros(shape, np.float32)
    for source, weight in weights.items():
        score += resize(sources[source], shape) * weight
    return score


def segment(net, bgr, fov):
    spec = json.loads((HERE / "segment_lock.json").read_text(encoding="utf8"))
    predictions = {key: probability(net, bgr, key) for key in spec["weights"]}
    score = combine(predictions, fov.shape, spec["weights"])
    return (score > spec["cut"]) & fov, score


def restore(image, mask, method, radius):
    """Mask values are erased before reconstruction. Valid source pixels remain unchanged."""
    mask = mask.astype(bool)
    result = image.copy()
    result[mask] = 0
    if method not in ("gaussian", "harmonic"):
        raise ValueError(method)
    valid = (~mask).astype(np.float32)
    data = result.astype(np.float32)

    def interpolation(sigma):
        support = cv2.GaussianBlur(valid, (0, 0), sigma)
        values = cv2.GaussianBlur(data, (0, 0), sigma)
        return values / np.maximum(1e-7, support[:, :, None]), support

    guess, support = interpolation(radius)
    if (support[mask] < 1e-4).any():
        larger, _ = interpolation(6)
        guess[support < 1e-4] = larger[support < 1e-4]
    data[mask] = guess[mask]
    if method == "harmonic":
        locations = mask.nonzero()
        for _ in range(12):
            data[locations] = cv2.GaussianBlur(data, (3, 3), 0)[locations]
    return np.rint(data).clip(0, 255).astype(np.uint8)


def fill(bgr, vessels):
    spec = json.loads((HERE / "fill_lock.json").read_text(encoding="utf8"))
    mask = cv2.dilate(
        vessels.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    return restore(bgr, mask, spec["method"], spec["radius"]), mask
