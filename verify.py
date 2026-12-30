"""检查 Git 资源、逐图表和默认示例。不会读取 datasets/local。"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from data import digest
from evaluate import ROOT, tables


def main():
    for line in (ROOT/"SHA256SUMS").read_text(encoding="utf8").splitlines():
        sha, name = line.split("  ", 1)
        path = ROOT/name
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f"缺少文件或校验失败 {name}")
    print("SHA-256 OK", flush=True)
    tables()
    with tempfile.TemporaryDirectory(prefix="Retina PCA ") as folder:
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT/"demo.py"),
                        "--out", folder], cwd=folder, check=True)
        import cv2
        import numpy as np
        root = Path(folder)/"IDRiD_01"
        info = json.loads((root/"info.json").read_text(encoding="utf8"))
        expected = {"failed":False, "k":90, "threshold":10.55, "beta":0.1035,
                    "positive_pixels":815, "geometry":"locked"}
        for k,v in expected.items():
            if info.get(k)!=v:
                raise ValueError((k,v,info.get(k)))
        for name, expected in [("6_candidates",1618),("6_accepted",757),("course",815)]:
            mask = cv2.imdecode(np.fromfile(root/(name+".png"),np.uint8),0)
            n = int(np.count_nonzero(mask))
            print(name, n)
            if n != expected:
                raise ValueError(f"{name} 参考值 {expected}，本次 {n}")
        if hashlib.sha256(mask.tobytes()).hexdigest() != "560c7cb07ec550bf3d9a090a246a9e5085e0b6f026e70086372e5e7357de1584":
            raise ValueError("最终掩膜与参考像素位置不同")
    print("PASS  IDRiD_01 / 512 x 512")


if __name__ == "__main__":
    main()
