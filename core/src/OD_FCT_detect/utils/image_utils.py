import cv2
import numpy as np

_REF_CACHE = {}


def imread_unicode(path: str, flags=cv2.IMREAD_COLOR):
    """兼容中文路径的图像读取。"""
    try:
        with open(path, "rb") as f:
            data = f.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, flags)
    except (OSError, IOError):
        return None


def _get_ref_stats(ref_image_path: str):
    """缓存参考图的均值和标准差，避免每次重复读取。"""
    if ref_image_path in _REF_CACHE:
        return _REF_CACHE[ref_image_path]
    ref_image = imread_unicode(ref_image_path)
    if ref_image is None:
        return None
    ref_f = ref_image.astype(np.float32)
    ref_mean, ref_std = cv2.meanStdDev(ref_f)
    _REF_CACHE[ref_image_path] = (ref_mean, ref_std)
    return _REF_CACHE[ref_image_path]


def color_normalization(test_image: np.ndarray, ref_image_path: str) -> np.ndarray:
    """
    逐通道均值-标准差颜色归一化。

    公式: pixel_new = (pixel - μ_test) / σ_test * σ_ref + μ_ref
    若参考图不存在则跳过归一化，直接返回原图。
    """
    stats = _get_ref_stats(ref_image_path)
    if stats is None:
        return test_image
    ref_mean, ref_std = stats

    test_f = test_image.astype(np.float32)
    test_mean, test_std = cv2.meanStdDev(test_f)

    out = np.zeros_like(test_f)
    for i in range(3):
        ratio = ref_std[i] / (test_std[i] + 1e-6)
        out[:, :, i] = (test_f[:, :, i] - test_mean[i]) * ratio + ref_mean[i]

    return np.clip(out, 0, 255).astype(np.uint8)
