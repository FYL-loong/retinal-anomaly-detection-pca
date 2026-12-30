"""付裕龙 524030910061 | 从眼底原图运行六项实验。"""

import argparse
import json
import os
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import cv2
import numpy as np
from threadpoolctl import threadpool_limits
import color
from course_pca import detect, model, HERE, THRESHOLD, BETA, SCHEME
from preprocess import Preprocessor, p, CORE


def save_image(path, data):
    ok, encoded = cv2.imencode(".png", data)
    if not ok:
        raise ValueError(path)
    encoded.tofile(path)


def output_folder(root, stem):
    """重复运行时为每次实验保留独立的输出。"""
    root.mkdir(exist_ok=True, parents=True)
    index = 1
    while True:
        folder = root / (stem if index == 1 else f"{stem}_{index}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            index += 1


def evaluate(source, root, processor, basis):
    image = p.imread_unicode(str(source))
    if image is None:
        raise ValueError(f"无法读取图像 {source}")
    small = p.ImagePreprocessor.pad_to_square(image)
    case = processor(image)
    mask, detail = detect(case, basis)
    out = output_folder(root, source.stem)
    info = dict(
        file=source.name,
        author="付裕龙",
        student_id="524030910061",
        scheme=SCHEME,
        k=len(basis["basis"]),
        threshold=THRESHOLD,
        beta=BETA,
        failed=case is None,
        positive_pixels=int(mask.sum()),
    )
    save_image(out / "course.png", mask.astype("uint8") * 255)
    if case is not None:
        marks = small.copy()
        for center, col, label in zip(
            case["centers"], [(0, 220, 255), (20, 240, 55)], ["OD", "Fovea"]
        ):
            x, y = np.rint(center).astype(int)
            cv2.drawMarker(marks, (x, y), col, cv2.MARKER_CROSS, 18, 2)
            cv2.putText(
                marks,
                label,
                (max(0, x - 16), max(12, y - 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                col,
                1,
                cv2.LINE_AA,
            )
        save_image(out / "12_centers.png", marks)
        save_image(out / "3_aligned.png", case["im"])
        # 半强度直方图匹配只作颜色观察，后续模型沿用训练时的均值方差匹配。
        matched, _ = color.transfer(case["im"], case["fov"], processor.reference, 0.5)
        save_image(out / "3_color.png", matched)
        save_image(out / "4_vessels.png", case["v"].astype("uint8") * 255)
        save_image(out / "5_filled.png", case["fixed"])
        info.update(
            centers_512=case["centers"].tolist(),
            matrix=case["m"].tolist(),
            geometry=case["method"],
        )
        overlay = small.copy()
        overlay[mask] = np.rint(0.3 * small[mask] + 0.7 * np.array([55, 55, 255])).astype(
            "uint8"
        )
        save_image(out / "course_overlay.png", overlay)
        for item, gain in [
            ("background", 1),
            ("residual", 5),
            ("candidates", 255),
            ("accepted", 255),
        ]:
            save_image(
                out / ("6_" + item + ".png"),
                np.clip(detail[item] * gain, 0, 255).astype("uint8"),
            )
    (out / "info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8"
    )
    status = "配准失败，已标记空掩膜" if case is None else f"检出 {mask.sum()} 个候选像素"
    print(f"{source.name}  {status}  {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="双中心对齐、血管处理与 三库联合＋重训PCA90均衡版 单次 PCA 异常检测")
    parser.add_argument(
        "images",
        type=Path,
        nargs="*",
        default=[CORE / "sample/IDRiD_01.jpg"],
        help="输入一张或多张原图",
    )
    parser.add_argument("--out", type=Path, default=HERE / "输出", help="输出目录")
    args = parser.parse_args()
    processor = Preprocessor(4)
    basis = model()
    with threadpool_limits(limits=2, user_api="blas"):
        for path in args.images:
            evaluate(path, args.out, processor, basis)


if __name__ == "__main__":
    main()
