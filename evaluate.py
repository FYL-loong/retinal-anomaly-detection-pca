"""从原图检测并按 512 网格计分。只汇总逐图表时不需要模型或数据。"""
import argparse
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RETINA_DATA") or ROOT / "datasets/local")
TABLES = ROOT / "评测"
GROUPS = ("dev", "review", "ddr", "new", "extra")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def cases():
    return read(TABLES / "6_异常检测.csv") + [
        dict(row, split="extra") for row in read(TABLES / "冻结后复核/DDR病灶.csv")
    ]


def summarize(group, rows):
    def total(key):
        return sum(int(r[key]) for r in rows)
    n = len(rows)
    p = total("tp") / max(total("pred"), 1)
    r = total("hit") / max(total("truth"), 1)
    f1 = 2 * p * r / max(p + r, 1e-20)
    strict = 2 * total("strict") / max(total("pred") + total("truth"), 1)
    print(f"{group:12} n={n:3} P={p:.2%} R={r:.2%} F1={f1:.2%} strict={strict:.2%}"
          f" FP/image={total('fp')/n:.2f} regions/image={total('regions')/n:.2f}")
    return dict(n=n, precision=p, recall=r, f1=f1, strict_f1=strict, fp=total("fp")/n,
                regions=total("regions")/n, failed=sum(str(x["failed"])=="True" for x in rows))


def tables():
    samples = cases()
    exact = read(TABLES / "精确去重/病灶去重逐图.csv")
    excluded = {"IDRiD_01", "IDRiD_02", "IDRiD_03", "IDRiD_28"}
    if [x for x in samples if x["split"] != "extra" and x["image"] not in excluded] != exact:
        raise ValueError("去重名单或逐图记录不一致")
    summary = read(TABLES / "精确去重/病灶汇总.csv")
    if len(samples) != 503 or len(exact) != 451 or len(summary) != 9:
        raise ValueError("评测记录数量有误")
    for row in summary:
        name = row["group"]
        source = exact if name.endswith("_exact") else samples
        group = name.removesuffix("_exact").removeprefix("DDR_")
        stats = summarize(name, [x for x in source if x["split"] == group])
        for key, value in stats.items():
            if abs(value - float(row[key])) > 1e-9:
                raise ValueError((name, key, value, row[key]))


def score(folder, name, mask, field):
    import cv2
    import numpy as np
    from PIL import Image
    labels = {}
    ext = ".png" if name.startswith("IDRiD") else ".tif"
    for cat in ("MA", "HE", "EX", "SE"):
        with Image.open(folder / cat / (name + ext)) as im:
            a = np.asarray(im.convert("L"))
        h, w = a.shape
        v, u = max(w-h, 0), max(h-w, 0)
        pad = cv2.copyMakeBorder(a, v//2, v-v//2, u//2, u-u//2, cv2.BORDER_CONSTANT)
        labels[cat] = cv2.resize(pad, (512,512), interpolation=cv2.INTER_NEAREST_EXACT) > 0
    if field is not None:
        labels = {k: a & field for k,a in labels.items()}
    gt = np.logical_or.reduce(list(labels.values()))
    y, x = np.mgrid[-2:3,-2:3]
    kernel = (x*x+y*y <= 4).astype("uint8")
    near = cv2.dilate(mask.astype("uint8"), kernel) > 0
    hits = mask & (cv2.dilate(gt.astype("uint8"), kernel) > 0)
    count, ids = cv2.connectedComponents(mask.astype("uint8"), connectivity=8)
    result = dict(pred=mask.sum(), tp=hits.sum(), truth=gt.sum(), hit=(near & gt).sum(),
                  strict=(mask & gt).sum(), fp=(mask & ~hits).sum(),
                  regions=count-1-len(np.unique(ids[hits])))
    for cat, label in labels.items():
        result[cat] = (near & label).sum()
        result[cat+"_pixels"] = label.sum()
    return result


def evaluate(args):
    import demo
    if args.reference == "cuda" and args.mode != "raw":
        raise ValueError("CUDA 复跑参考表仅适用于原图模式")
    reference = read(TABLES/"原图复跑_CUDA.csv") if args.reference=="cuda" else cases()
    selected = [r for r in reference if args.group == "all" or r["split"] == args.group]
    if args.group == "sample":
        names = {"IDRiD_01","IDRiD_55","007-1789-100","007-2403-100",
                 "007-2846-100","007-4238-200","007-3527-200"}
        selected = [r for r in reference if r["image"] in names]
    if args.mode == "pca":
        selected = [r for r in selected if r["split"] != "extra"]
    selected = selected[:args.limit]
    if not selected:
        raise ValueError("未选择样本")
    engine = None
    if args.mode == "raw":
        engine = demo.Preprocessor(4)
        if args.cuda:
            engine.net.cuda()
    basis = demo.model() if args.mode != "masks" else None
    out = demo.output_folder(args.out, "evaluation")
    results, errors = [], []
    with demo.threadpool_limits(limits=2, user_api="blas"), (out/"results.csv").open(
            "w", encoding="utf-8-sig", newline="") as f:
        for i, ref in enumerate(selected, 1):
            name, g = ref["image"], ref["split"]
            folder = args.data / g
            path = folder / ("inference" if g == "dev" else "images") / (name + (".png" if g == "review" else ".jpg"))
            if args.mode == "raw" and not path.is_file():
                raise FileNotFoundError(f"{path} 缺失，请先按 datasets/README.md 准备数据")
            field = None
            if args.mode == "raw":
                image = demo.p.imread_unicode(str(path))
                case = engine(image)
                mask, _ = demo.detect(case, basis)
                geometry = case["method"] if case else "failed"
                failed = case is None
                if g in ("dev", "review"):
                    field = case["common"] if case else (
                        demo.p.ImagePreprocessor.pad_to_square(demo.p.fov_mask(image).astype("uint8")) > 0)
            else:
                if args.mode == "pca" and g == "extra":
                    raise ValueError("新增组未存储 PCA 输入，请用 raw 或 masks")
                import numpy as np
                def unpack(x):
                    return np.unpackbits(x).reshape(512,512).astype(bool)
                with np.load(args.data / "replay" / (name + ".npz")) as z:
                    if g in ("dev", "review"):
                        field = unpack(z["common"])
                    if args.mode == "pca":
                        case = dict(fixed=np.repeat(z["g"][:,:,None], 3, axis=2),
                                    fov=unpack(z["f"]), m=z["m"], common=unpack(z["common"]))
                        mask, _ = demo.detect(case, basis)
                    else:
                        mask = unpack(z["pred"])
                # 回放仅重新计算掩膜指标，定位状态沿用历史元数据。
                geometry, failed = ref["geometry"], ref["failed"] == "True"
            row = dict(split=g, image=name, geometry=geometry,
                       failed=failed, **score(folder, name, mask, field))
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            results.append(row)
            diff = {k:(v,str(row[k])) for k,v in ref.items() if v != str(row[k])}
            if diff:
                errors.append(name)
                print(name, "reference/current", diff, flush=True)
            if i == 1 or i % 25 == 0:
                print(i, "/", len(selected), flush=True)
    for g in GROUPS:
        rows = [x for x in results if x["split"] == g]
        if rows:
            summarize(g, rows)
    print(out, "异于参考记录", len(errors), "/", len(results))
    if errors and (args.strict or args.mode == "masks"):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("tables","sample","all",*GROUPS), default="tables")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs")
    parser.add_argument("--mode", choices=("raw","pca","masks"), default="raw")
    parser.add_argument("--reference", choices=("historical","cuda"), default="historical")
    parser.add_argument("--strict", action="store_true", help="逐图任一字段不同即返回失败")
    parser.add_argument("--cuda", action="store_true", help="仅将血管网络放在 CUDA 上")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.group == "tables":
        tables()
    else:
        evaluate(args)
