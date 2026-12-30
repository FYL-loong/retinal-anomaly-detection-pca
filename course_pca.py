"""Course task six. One conventional PCA projection plus the thesis visual check."""

from pathlib import Path
import numpy as np
from pure import filter_regions, inverse

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "模型"
SCHEME = "三库联合＋重训PCA90均衡版"
THRESHOLD = 10.55
BETA = 0.1035


def model():
    with np.load(WEIGHTS / "pca90.npz") as z:
        return {k: z[k] for k in ("roi", "mean", "basis")}


def detect(a, m):
    """对绿色通道投影一次，返回输入坐标的掩膜和窗口内的中间结果。"""
    if a is None:
        return np.zeros((512, 512), bool), None
    g = a["fixed"][90:, 8:444, 1]
    v = a["fov"][90:, 8:444]
    roi = m["roi"]
    visible = v[roi]
    mu = m["mean"]
    u = m["basis"]
    y = g[roi].astype("float32")
    x = (y - mu) * visible
    estimate = mu + (u @ x) @ u
    src = estimate[visible]
    target = y[visible]
    # Match brightness and contrast within the visible part of the reconstruction.
    reconstructed = (src - src.mean()) * (
        target.std() / max(1.0e-6, float(src.std()))
    ) + target.mean()
    background = np.zeros_like(g, dtype=np.float32)
    background[roi & v] = reconstructed
    residual = np.abs(g - background) * (v & roi)
    candidates = residual > THRESHOLD
    accepted = filter_regions(candidates, g, v, BETA, 2)
    return inverse(accepted, a["m"], a["common"]), dict(
        background=background, residual=residual, candidates=candidates, accepted=accepted
    )
