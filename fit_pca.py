"""从已对齐并完成血管填充的正常候选图拟合 PCA90，无需病灶标注。"""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


def fit(folder):
    paths = sorted(folder.glob("*.npz"))
    n = len(paths)
    if n <= 90:
        raise ValueError("90 维中心化 PCA 至少需要 91 张样本。")
    crop = np.s_[90:512, 8:444]
    images = np.empty((n, 422, 436), dtype=np.uint8)
    visible = np.empty_like(images, dtype=bool)
    for i, path in enumerate(paths):
        with np.load(path) as data:
            images[i] = data["g"][crop]
            visible[i] = np.unpackbits(data["f"]).reshape(512, 512)[crop]

    count = visible.sum(axis=0)
    roi = count >= int(n * 0.20)
    total = np.zeros_like(count, dtype=np.float64)
    for image, field in zip(images, visible):
        total += image * field
    mean = (total[roi] / count[roi]).astype(np.float32)
    indices = np.flatnonzero(roi)
    green = images.reshape(n, -1)
    fields = visible.reshape(n, -1)

    def blocks():
        # 以块为单位中心化。不可见位置等同于用训练均值填补。
        for j in range(0, len(indices), 4096):
            part = slice(j, j + 4096)
            pos = indices[part]
            yield part, np.ascontiguousarray((green[:, pos] - mean[part]) * fields[:, pos])

    gram = np.zeros((n, n), dtype=np.float64)
    for _, x in blocks():
        gram += x @ x.T
    values, vectors = np.linalg.eigh(gram)
    largest = values[-90:][::-1]
    if largest[-1] <= 0:
        raise ValueError("有效主成分不足 90 个。")
    projection = (vectors[:, -90:][:, ::-1] / np.sqrt(largest)).T.astype(np.float32)
    basis = np.empty((90, mean.size), dtype=np.float32)
    for part, x in blocks():
        basis[:, part] = projection @ x
    error = np.max(np.abs(basis @ basis.T - np.eye(90)))
    if error > 0.002:
        raise ValueError("主成分未通过正交性检查。")
    print(f"样本 {n}，有效像素 {mean.size}，累计解释方差 {largest.sum()/values.sum():.4%}")
    return dict(roi=roi, mean=mean, basis=basis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="每张图对应一个含 g 和 f 的 NPZ 文件")
    parser.add_argument("--save", type=Path, help="另存模型，默认只与随附权重核对")
    args = parser.parse_args()
    with threadpool_limits(limits=6, user_api="blas"):
        trained = fit(args.prepared)
    if args.save:
        with args.save.open("xb") as stream:
            np.savez(stream, **trained)
        return
    with np.load(Path(__file__).resolve().parent / "模型/pca90.npz") as model:
        for key in ("roi", "mean"):
            np.testing.assert_array_equal(model[key], trained[key])
        # 同一特征向量的两个方向给出相同投影。
        reference = model["basis"]
        signs = np.sign((reference * trained["basis"]).sum(axis=1))
        err = np.max(np.abs(reference - signs[:, None] * trained["basis"]))
        print(f"主成分最大绝对差 {err:.8g}")
        if err > 1e-4:
            raise ValueError("与随附权重有差异，请核对输入样本及顺序。")


if __name__ == "__main__":
    main()
