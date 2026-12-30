"""视盘/黄斑定位、双中心配准和血管推理的公共入口。"""

from pathlib import Path
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "2")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import cv2
import numpy as np
import torch
from OD_FCT_detect.utils.center_detect import CenterDetector
from transform_images.retinal_alignment import (
    load_dual_reference,
    similarity_from_landmarks,
    ImagePreprocessor,
)
from transform_images.alignment_quality import transform_mask
from src.vessel_analysis.run_pipeline import load_model
from src.vessel_analysis.evaluate_pretrained import imread_unicode, fov_mask

ALIGNMENT_REF = ROOT / "src/transform_images/figures/align_ref.jpg"
COLOR_REF = ROOT / "src/transform_images/figures/color_ref.jpg"
OD_MODEL = ROOT / "models/model_OD_best.pth"
FCT_MODEL = ROOT / "models/model_FCT_best.pth"
VESSEL_MODEL = ROOT / "data/vessel/model/vessel_seg_ft512_best.pth"


def align_photo(centers, raw_fov, reference):
    height, width = raw_fov.shape
    padding = [
        max(0, (width - height) // 2),
        max(0, (width - height + 1) // 2),
        max(0, (height - width) // 2),
        max(0, (height - width + 1) // 2),
    ]
    trace = similarity_from_landmarks(centers, reference)
    trace["padding_tblr"] = padding
    fov = transform_mask(raw_fov.astype("uint8") * 255, trace)
    return cv2.erode(fov, np.ones((7, 7), np.uint8)), trace
