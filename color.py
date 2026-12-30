import cv2
import numpy as np


def distribution(pix):
    return np.array([np.bincount(c, minlength=256) / len(c) for c in pix.T])


def lut_for(hist, ref, alpha):
    target = np.arange(256)
    table = []
    for source, goal in zip(hist, ref):
        support = goal > 0
        mapped = np.interp(
            source.cumsum() - 0.5 * source,
            (goal.cumsum() - 0.5 * goal)[support],
            target[support],
        )
        table.append(np.rint((1 - alpha) * target + alpha * mapped))
    return np.array(table, dtype="uint8").T.copy()


def transfer(im, valid, reference, alpha):
    lut = lut_for(distribution(im[valid]), distribution(reference), alpha)
    frame = cv2.LUT(im, lut.reshape(1, 256, 3))
    frame[~valid] = 0
    return frame, lut
