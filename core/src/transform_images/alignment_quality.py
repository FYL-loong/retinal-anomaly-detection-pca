"""把原始视野投到配准网格，边缘内缩 3 个像素。"""

import cv2
import numpy as np


def transform_mask(mask, trace):
    top, bottom, left, right = trace["padding_tblr"]
    mask = cv2.copyMakeBorder(mask, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST_EXACT)
    return cv2.warpAffine(
        mask,
        np.asarray(trace["matrix"], dtype=float),
        (512, 512),
        flags=cv2.INTER_NEAREST,
        borderValue=0,
    )
