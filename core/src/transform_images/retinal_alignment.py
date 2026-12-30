"""从固定的参考地标和预测的双中心计算一次几何变换。"""

import os, json, hashlib
import cv2
import numpy as np

_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_dual_reference(reference_path):
    """读取随工程固定的人工参考点，并防止图片被替换后仍套用原有坐标。"""
    config_path = os.path.join(_project_root, "interface", "dual_center_reference.json")
    with open(config_path, encoding="utf8") as stream:
        config = json.load(stream)
    with open(reference_path, "rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    if digest != config["reference_sha256"]:
        raise ValueError("参考图与固定人工参考点的SHA256不一致")
    return config


class ImagePreprocessor:
    """图像预处理工具类"""

    DEFAULT_SIZE = 512

    @staticmethod
    def pad_to_square(image: np.ndarray, target_size: int = DEFAULT_SIZE) -> np.ndarray:
        """
        将矩形图像填充为正方形并缩放到目标尺寸

        参数：
            image: 输入的BGR彩色图像
            target_size: 输出的正方形边长，默认512

        返回：
            正方形图像，尺寸为target_size x target_size x 3
        """
        height, width = image.shape[:2]

        if height > width:
            padding = (height - width) // 2
            padding_extra = (height - width) % 2
            padded = cv2.copyMakeBorder(
                image,
                0,
                0,
                padding,
                padding + padding_extra,
                cv2.BORDER_CONSTANT,
                value=[0, 0, 0],
            )
        elif width > height:
            padding = (width - height) // 2
            padding_extra = (width - height) % 2
            padded = cv2.copyMakeBorder(
                image,
                padding,
                padding + padding_extra,
                0,
                0,
                cv2.BORDER_CONSTANT,
                value=[0, 0, 0],
            )
        else:
            padded = image

        return cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_AREA)


def similarity_from_landmarks(source, target, width=512):
    """OD,FCT 两点的相似变换，matrix包含镜像，按像素中心作前向映射。

    假定照片基本直立，以两点的水平关系判断左右眼。rotation_degrees采用
    图像坐标（x向右、y向下）的方向，正值为屏幕上的顺时针旋转。
    """
    if not isinstance(width, (int, np.integer)) or isinstance(width, bool) or width < 2:
        raise ValueError("width 必须为至少2的整数")
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    for points in (source, target):
        if points.shape != (2, 2) or not np.isfinite(points).all():
            raise ValueError("标志点必须为有限的 2x2 坐标")
        if width < 2 or np.any(points < 0) or np.any(points > width - 1):
            raise ValueError("标志点超出图像范围")
    flip = bool((source[1, 0] > source[0, 0]) != (target[1, 0] > target[0, 0]))
    mirror = np.eye(3)
    if flip:
        mirror[0] = [-1, 0, width - 1]
    transformed = source @ mirror[:2, :2].T + mirror[:2, 2]
    u, v = transformed[1] - transformed[0], target[1] - target[0]
    du, dv = np.linalg.norm(u), np.linalg.norm(v)
    if min(du, dv) < 1.0:
        raise ValueError("标志点间距过小")
    scale = dv / du
    if not 0.25 <= scale <= 4.0:
        raise ValueError("缩放比例超出 [0.25,4] 安全范围")
    a = np.dot(u, v) / np.dot(u, u)
    b = (u[0] * v[1] - u[1] * v[0]) / np.dot(u, u)
    linear = np.array([[a, -b], [b, a]])
    affine = np.eye(3)
    affine[:2, :2] = linear
    affine[:2, 2] = target[0] - linear @ transformed[0]
    matrix = (affine @ mirror)[:2]
    error = np.linalg.norm(source @ matrix[:, :2].T + matrix[:, 2] - target, axis=1)
    return dict(
        matrix=matrix,
        flip=flip,
        scale=float(scale),
        rotation_degrees=float(np.degrees(np.arctan2(b, a))),
        source_points=source.tolist(),
        reference_points=target.tolist(),
        mapping_error=error.tolist(),
    )
