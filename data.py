"""用 SHA-256 导入和核验已取得的数据，不依赖原始目录名。"""
import argparse
import collections
import hashlib
import shutil
from pathlib import Path

from evaluate import DATA, ROOT, read


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def destination(data, row):
    target = (data/row["path"]).resolve()
    if not target.is_relative_to(data.resolve()):
        raise ValueError(row["path"])
    return target


def import_from(folder, data, rows):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    needed = collections.defaultdict(list)
    for row in rows:
        target = destination(data, row)
        if not target.exists():
            needed[(int(row["size"]),row["sha256"])].append(target)
    sizes = {k[0] for k in needed}
    for path in folder.rglob("*"):
        if not needed:
            break
        if path.is_symlink() or not path.is_file():
            continue
        size = path.stat().st_size
        if size in sizes:
            for target in needed.pop((size, digest(path)), []):
                target.parent.mkdir(exist_ok=True, parents=True)
                with target.open("xb") as f, path.open("rb") as src:
                    shutil.copyfileobj(src, f)


def verify(data, rows):
    missing, different = [], []
    for r in rows:
        p = destination(data, r)
        if not p.is_file():
            missing.append(r["path"])
        elif p.stat().st_size != int(r["size"]) or digest(p) != r["sha256"]:
            different.append(r["path"])
    print("文件", len(rows), "缺失", len(missing), "内容不符", len(different))
    for items in (missing, different):
        for item in items[:8]:
            print(item)
    if missing or different:
        raise SystemExit(1)


def main():
    rows = read(ROOT/"datasets/files.csv")
    extra = read(ROOT/"datasets/supplement.csv")
    groups = sorted({r["group"] for r in rows+extra})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--group", nargs="+", choices=groups)
    parser.add_argument("--include-local", action="store_true", help="额外核验本地回放数据和微调起点")
    parser.add_argument("--import-from", type=Path, nargs="+", help="递归查找已解包文件，按内容匹配并复制")
    args = parser.parse_args()
    if args.include_local or args.group:
        rows += extra
    if args.group:
        rows = [r for r in rows if r["group"] in args.group]
    for folder in args.import_from or []:
        import_from(folder, args.data, rows)
    verify(args.data, rows)


if __name__ == "__main__":
    main()
