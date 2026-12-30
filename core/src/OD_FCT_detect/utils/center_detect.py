"""
OD/FCT中心检测器

使用6层卷积回归网络检测视网膜图像中的:
- 视盘中心 (Optic Disc, OD)
- 黄斑中心 (Fovea Centralis, FCT)

预处理: 填充正方形 → resize 256 → 简单颜色归一化 → 不除以255
模型输出×2得到512空间坐标。
"""

import os
from typing import Union, List, Tuple
from ..models.DISK_net import DiskMaculaNet
from .image_utils import color_normalization, imread_unicode
import torch, cv2, numpy as np


class CenterDetector:
    """
    使用深度学习模型检测视盘(OD)和黄斑中心(FCT)的检测器
    """

    def __init__(self, od_model_path: str, fct_model_path: str, color_ref_path: str):
        """
        初始化CenterDetector

        参数:
            od_model_path: OD模型路径
            fct_model_path: FCT模型路径
            color_ref_path: 颜色归一化的参考图像路径
        """
        self.color_ref_path = color_ref_path
        self.device = "cpu"

        model_cls = DiskMaculaNet

        # 加载OD模型
        self.model_OD = model_cls()
        if not os.path.exists(od_model_path):
            raise FileNotFoundError(f"OD模型不存在: {od_model_path}")
        self.model_OD.load_state_dict(
            torch.load(od_model_path, weights_only=True, map_location=self.device)
        )
        self.model_OD.to(self.device)
        self.model_OD.eval()

        # 加载FCT模型
        self.model_FCT = model_cls()
        if not os.path.exists(fct_model_path):
            raise FileNotFoundError(f"FCT模型不存在: {fct_model_path}")
        self.model_FCT.load_state_dict(
            torch.load(fct_model_path, weights_only=True, map_location=self.device)
        )
        self.model_FCT.to(self.device)
        self.model_FCT.eval()

        self.img_size = 256  # 模型输入尺寸

    def detect(self, img: Union[str, np.ndarray]) -> Tuple[List[float], List[float]]:
        """
        检测图像中的OD和FCT中心

        参数:
            img: 图像路径或numpy数组 (BGR格式)

        返回:
            (od_center, fct_center): 每个中心为 [x, y]，坐标在512空间
        """
        if isinstance(img, str):
            img = imread_unicode(img)
            if img is None:
                raise FileNotFoundError(f"图像不存在: {img}")

        # 确保图像格式正确
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)

        # 记录原始尺寸
        h_orig, w_orig = img.shape[:2]

        # 填充为正方形
        if w_orig > h_orig:
            diff = (w_orig - h_orig) // 2
            img = cv2.copyMakeBorder(
                img, diff, diff, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )
        elif h_orig > w_orig:
            diff = (h_orig - w_orig) // 2
            img = cv2.copyMakeBorder(
                img, 0, 0, diff, diff, cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )

        # resize到256 + 简单颜色归一化，输入不除以255
        img_in = cv2.resize(img, (self.img_size, self.img_size))
        img_in = color_normalization(img_in, ref_image_path=self.color_ref_path)
        img_tensor = torch.from_numpy(img_in).float().permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            output_OD = self.model_OD(img_tensor.to(self.device))[0]
            output_FCT = self.model_FCT(img_tensor.to(self.device))[0]

        # 模型输出×2，从256空间转换到512空间
        od_center = [output_OD[0].item() * 2, output_OD[1].item() * 2]
        fct_center = [output_FCT[0].item() * 2, output_FCT[1].item() * 2]

        return od_center, fct_center
