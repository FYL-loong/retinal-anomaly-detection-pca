"""按固定清单构建 PCA 输入。相同文件及权重允许断点续跑。"""
import argparse
import hashlib
from pathlib import Path

import demo
from evaluate import DATA, ROOT, read


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs/prepared")
    parser.add_argument("--limit", type=int, default=3000)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--vessel", type=Path, default=demo.p.VESSEL_MODEL)
    args = parser.parse_args()
    rows = read(ROOT/"datasets/normal.csv")
    if not 1 <= args.limit <= len(rows) or [int(r["order"]) for r in rows] != list(range(3000)):
        raise ValueError("检查样本数和排序")
    expected = {Path(r["path"]).name:r["sha256"] for r in read(ROOT/"datasets/files.csv")
                if r["group"] == "pca"}
    engine = demo.Preprocessor(3)
    if args.vessel != demo.p.VESSEL_MODEL:
        engine.net = demo.p.load_model(str(args.vessel), "cpu").to(memory_format=demo.p.torch.channels_last)
    if args.cuda:
        engine.net.cuda()
    args.out.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256()
    for path in (args.vessel, demo.p.OD_MODEL, demo.p.FCT_MODEL, demo.p.ALIGNMENT_REF,
                 demo.p.COLOR_REF, ROOT/"定位/locked.json", ROOT/"血管/segment_lock.json"):
        signature.update(path.read_bytes())
    signature.update(str((args.cuda, demo.p.torch.__version__, demo.cv2.__version__)).encode())
    for i, row in enumerate(rows[:args.limit]):
        path = args.data/"pca/images"/row["file"]
        sha = digest(path)
        if sha != expected[row["file"]]:
            raise ValueError(f"输入校验失败 {path}")
        dest = args.out/f"{i:04}.npz"
        if dest.exists():
            with demo.np.load(dest) as cache:
                if str(cache["source"])!=sha or str(cache["config"])!=signature.hexdigest():
                    raise ValueError(f"缓存来源不同，请另选 --out 目录 {dest}")
            continue
        case = engine(demo.p.imread_unicode(str(path)))
        if case is None:
            raise RuntimeError(f"配准失败 {path}")
        temp = dest.with_suffix(".part")
        with temp.open("wb") as f:
            demo.np.savez(f, g=case["fixed"][:,:,1], f=demo.np.packbits(case["fov"]),
                          source=sha, config=signature.hexdigest())
        temp.replace(dest)
        if i == 0 or (i+1) % 100 == 0:
            print(i+1, "/", args.limit, flush=True)


if __name__ == "__main__":
    main()
