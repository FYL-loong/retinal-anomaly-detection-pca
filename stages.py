"""用原图核对定位、颜色、血管分割和模拟遮挡填充。"""
import argparse
import csv
import json
from pathlib import Path

import demo
import cv2
import numpy as np
from PIL import Image
from preprocess import p, loc, normalize, vessel
from evaluate import DATA, ROOT, TABLES, read
from train_vessel import pair, records, save


def onh_labels(data):
    if (data/"onh/points.csv").exists():
        return {r["image"]:[[float(r["x"]),float(r["y"])]] for r in read(data/"onh/points.csv")}
    from scipy.io import loadmat
    folder = data/"onh/clinicians"
    files = sorted((data/"onh/images").glob("*.bmp"))
    result = {}
    for i in loadmat(folder/"ONHUsed.mat", squeeze_me=True)["ONHUsed"]:
        name = files[i-1].stem
        c = loadmat(folder/(name+"_C.mat"), squeeze_me=True)["ONHCentre"][:2]-1.
        radii = loadmat(folder/(name+"_AvSD.mat"), squeeze_me=True)["ONHMeanEdge"]
        theta = np.arange(1,25)*np.pi/12
        result[name] = [c + np.array([radii@np.cos(theta), radii@np.sin(theta)])/24]
    return result


def locate(args, group):
    data = args.data
    onh = group == "onh"
    if onh:
        coords = onh_labels(data)
    else:
        labels = []
        for tag in ("OD","Fovea"):
            path = next((data/"loc/labels").glob("IDRiD_"+tag+"*.csv"))
            with path.open(encoding="utf-8-sig") as f:
                labels.append({r[0]:list(map(float,r[1:3])) for r in csv.reader(f)
                               if r and r[0].startswith("IDRiD_") and all(r[1:3])})
        coords = {n:[labels[0][n],labels[1][n]] for n in labels[0] if n in labels[1]}
    engine = demo.Preprocessor(2)
    config = json.loads((ROOT/"定位/locked.json").read_text("utf8"))
    reference = np.asarray(engine.landmarks)
    names = [r["image"] for r in read(TABLES/"123_定位与归一化.csv")
             if r["split"] == ("onh" if onh else "holdout")]
    rows = []
    for name in names[:args.limit]:
        image = p.imread_unicode(str(data/group/"images"/(name+(".bmp" if onh else ".jpg"))))
        small = p.ImagePreprocessor.pad_to_square(image)
        a = np.asarray(engine.detector.detect(small))
        b = np.asarray(engine.detector.detect(cv2.flip(small,1)))
        b[:,0] = 511-b[:,0]
        centers = loc.refine(loc.build(small,[a,b]),config)
        h,w = image.shape[:2]
        side = max(h,w)
        gt = (np.asarray(coords[name])+[(side-w)//2+.5,(side-h)//2+.5])*512/side-.5
        row = dict(image=name, od=np.linalg.norm(gt[0]-centers[0]))
        if not onh:
            fov,trace = p.align_photo(centers, p.fov_mask(image), reference)
            m, valid = trace["matrix"], fov>0
            row.update(fovea=np.linalg.norm(gt[1]-centers[1]),
                       aligned=np.linalg.norm(gt@m[:,:2].T+m[:,2]-reference,axis=1).mean())
            aligned = normalize(small, m, valid, engine.reference)
            color = demo.color.transfer(aligned, valid, engine.reference, .5)[0]
            for k,im in [("aligned_w1",aligned),("color_w1",color)]:
                dist = demo.color.distribution(im[valid])-demo.color.distribution(engine.reference)
                row[k] = np.abs(dist.cumsum(axis=1)).sum(axis=1).mean()
        rows.append(row)
    return rows


def vessels(args, group):
    data = args.data
    nets = {}
    images, masks, rows = [], [], []
    if group == "chase":
        items = [dict(key=p.stem,fold="-1") for p in sorted((data/"chase/images").glob("*.jpg"))]
    else:
        items = [r for r in records() if r["code"] == {"drive":"T","stare":"S","hrf":"H"}[group]]
    for r in items:
        name, fold = r["key"], int(r["fold"])
        if fold not in nets:
            path = p.VESSEL_MODEL if fold==-1 else data/"folds"/f"DSH{fold}.pth"
            nets[fold] = p.load_model(str(path),"cpu").to(
                "cuda" if args.cuda else "cpu", memory_format=p.torch.channels_last)
        if group == "chase":
            x = p.imread_unicode(str(data/"chase/images"/(name+".jpg")))
            field = p.fov_mask(x)
            labels = []
            for observer in ("1stHO","2ndHO"):
                with Image.open(data/"chase/labels"/f"{name}_{observer}.png") as im:
                    labels.append(np.asarray(im.convert("L"))>0)
        else:
            x,y,field = pair(data,r)
            labels = [y]
        images.append(cv2.resize(x,(512,512),interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize(labels[0].astype("uint8"),(512,512),interpolation=cv2.INTER_NEAREST))
        if args.limit and len(rows)>=args.limit:
            continue
        pred = vessel.segment(nets[fold], x, field)[0]
        row = dict(image=name)
        for i,y in enumerate(labels):
            row["dice"+str(i+1)] = 2*(pred & y & field).sum()/(pred.sum()+(y & field).sum())
        rows.append(row)
    dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    for i,row in enumerate(rows):
        x = images[i]
        template = np.rot90(masks[(i+7)%len(items)],1+i%3).copy()
        valid = cv2.erode((cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)>10).astype("uint8"),np.ones((23,23),np.uint8))>0
        hidden = (cv2.dilate(template,dil)>0)&valid&(cv2.dilate(masks[i],dil)==0)
        out = vessel.restore(x,hidden,"harmonic",1)
        row["mae"] = np.abs(out[hidden].astype(float)-x[hidden]).mean()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--group", nargs="+", choices=["loc","onh","drive","stare","hrf","chase"],
                        default=["loc","onh","drive","stare","hrf","chase"])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    p.torch.set_num_threads(4)
    dest = demo.output_folder(args.out,"stages")
    for group in args.group:
        rows = (locate if group in ("loc","onh") else vessels)(args, group)
        save(dest/(group+".csv"), rows)
        print(group, len(rows), {k:round(float(np.mean([r[k] for r in rows])),6)
                                for k in rows[0] if k!="image"}, flush=True)
