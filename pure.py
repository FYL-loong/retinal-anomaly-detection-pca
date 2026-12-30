import cv2
import numpy as np


def filter_regions(candidates, g, v, beta, ring):
    """对每个八连通区域比较自身亮度和膨胀外环的平均亮度。"""
    n, ids, stats, _ = cv2.connectedComponentsWithStats(
        candidates.astype("uint8"), connectivity=8
    )
    if n == 1:
        return candidates
    sizes = stats[:, 4]
    keep = sizes >= 1
    keep[0] = False
    if beta:
        inner = np.bincount(ids.ravel(), g.ravel(), minlength=n) / np.maximum(sizes, 1)
        bg = np.zeros(n)
        single = np.flatnonzero(keep & (sizes == 1))
        if single.size:
            x, y = stats[single, :2].T
            rk = (2 * ring + 1,) * 2
            sums = (
                cv2.boxFilter(
                    g * v, cv2.CV_32F, rk, normalize=False, borderType=cv2.BORDER_CONSTANT
                )[y, x]
                - inner[single]
            )
            den = (
                cv2.boxFilter(
                    v.astype("uint8"),
                    cv2.CV_32F,
                    rk,
                    normalize=False,
                    borderType=cv2.BORDER_CONSTANT,
                )[y, x]
                - 1
            )
            bg[single] = np.divide(sums, den, out=inner[single].copy(), where=den > 0)
        kernel = np.ones((3, 3), np.uint8)
        for i in np.flatnonzero(keep & (sizes > 1)):
            x, y, w, h = stats[i, :4]
            box = np.s_[max(y - ring, 0) : y + h + ring, max(x - ring, 0) : x + w + ring]
            comp = ids[box] == i
            outside = (
                (cv2.dilate(comp.astype("uint8"), kernel, iterations=ring) > 0) & ~comp & v[box]
            )
            sample = g[box][outside]
            bg[i] = sample.mean() if sample.size else inner[i]
        limit = beta * np.clip(bg, 30, 180) * 10 ** np.maximum(0, 10 / (256.0 - bg) - 10 / 76.0)
        keep &= abs(inner - bg) >= limit
    return keep[ids]


def inverse(crop, m, common):
    out = np.zeros((512, 512), np.uint8)
    out[90:, 8:444] = crop
    return (
        cv2.warpAffine(out, m[:2], (512, 512), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        > 0
    ) & common
