"""从三库微调前的权重训练 Vessel-UNet。"""
import argparse
import csv
import hashlib
import time
from functools import lru_cache
from pathlib import Path

from evaluate import DATA, ROOT, read
import demo
from preprocess import p

from PIL import Image
import numpy as np
import cv2
import torch
from torch.nn import functional as F

SEED = 524061
BATCH, SIZE, STEPS = 4, 224, 80
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
START_SHA = "a2c01cba6f65e514c441d1aad90cc0909e4f3afd21614fe88b1928a022f6b32e"


def records():
    return read(ROOT/"datasets/划分.csv")


def pair(data, row):
    code, key = row["code"], row["key"]
    if code in ("D", "T"):
        image = data/"drive/images"/(key+".tif")
        mask = data/"drive/labels"/(key[:2]+"_manual1.gif")
    elif code == "H":
        image = data/"hrf/images"/(key+".jpg")
        mask = data/"hrf/labels"/(key+".tif")
    else:
        image = data/"stare/images"/(key+".ppm")
        mask = data/"stare/labels"/(key+".ah.ppm")
    x = p.imread_unicode(str(image))
    if code in ("D", "T"):
        with Image.open(mask) as im:
            y = np.asarray(im.convert("L")) > 0
    else:
        y = p.imread_unicode(str(mask), cv2.IMREAD_UNCHANGED if code=="S" else 0) > 0
    for name, arr in [("rgb_sha", x), ("mask_sha", y)]:
        if hashlib.sha256(arr.tobytes()).hexdigest() != row[name]:
            raise ValueError(f"Decoded data mismatch {key} {name}")
    return x, y, p.fov_mask(x)


def network():
    if hashlib.sha256(START.read_bytes()).hexdigest() != START_SHA:
        raise ValueError("微调起点不同。请核对 vessel_start.pth，避免重复微调。")
    return p.load_model(str(START), "cpu").to(DEVICE, memory_format=torch.channels_last).eval()


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(105)
def sample(name):
    x, y, field = pair(DATA_DIR, next(row for row in records() if row["key"]==name))
    def down(a):
        return cv2.resize(a.astype("uint8"), (512, 512), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(x, (512,512)), down(y), down(field)


def patch(key,rng,aug):
    x,y,v=sample(key)
    h=SIZE//2
    for _ in range(32):
        cx,cy=map(int,rng.integers(h-36,512-h+36,size=2))
        if v[cy,cx]:break
    # 使用相同的随机数序列，以便无增强对照复用相同的图和裁剪中心。
    angle,scale,flip,alpha,beta=rng.uniform([-25,.9,0,.88,-12],[25,1.25,1,1.12,12])
    m=cv2.getRotationMatrix2D((cx,cy),angle if aug else 0.,scale if aug else 1.)
    m[:,2]+=np.array([h-cx,h-cy])
    a=cv2.warpAffine(x,m,(SIZE,SIZE))
    b=cv2.warpAffine(y,m,(SIZE,SIZE),flags=cv2.INTER_NEAREST)
    c=cv2.warpAffine(v,m,(SIZE,SIZE),flags=cv2.INTER_NEAREST)
    if aug:
        if flip<.5:a,b,c=a[:,::-1],b[:,::-1],c[:,::-1]
        a=np.clip(a.astype('float32')*alpha+beta,0.,255.)
    return a,b,c
def stream(pool,seed,balanced):
    rng=np.random.default_rng(seed)
    queues={k:[] for k in pool}
    if not balanced:
        pool={'all':sum(pool.values(),[])}
        queues={'all':[]}
    while True:
        for k in rng.permutation(sorted(pool)):
            if not queues[k]:queues[k]=list(rng.permutation(pool[k]))
            yield str(queues[k].pop())
def train(plan,fold,run,lr=2e-5,steps=STEPS,aug=True,mix=.5,freeze=False,balanced=True,inner=False):
    seed=SEED
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    pool={c:[r['key'] for r in records() if r['code']==c and
          (fold==-1 or (c=='D' and not inner) or int(r['fold'])!=fold)] for c in plan}
    assert not set(plan)-set('DSH')
    allow=set(sum(pool.values(),[]))
    assert not any(r['key'] in allow for r in records() if r['code']=='T' or
           (fold>=0 and int(r['fold'])==fold and (inner or r['code']!='D')))
    keys=stream(pool,seed+1,balanced)
    model=network()
    # 固定 BN 的运行统计。全网训练时 affine 参数参与更新。
    model.eval()
    if freeze:
        for name,p in model.named_parameters():
            if name.startswith(('enc','bottleneck')):p.requires_grad_(False)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=1e-4)
    grad=torch.amp.GradScaler('cuda',enabled=DEVICE=='cuda',init_scale=1024)
    trace=[]
    seen=set()
    t0=time.perf_counter()
    for k in range(steps):
        names=[next(keys) for _ in range(BATCH)]
        seen.update(names)
        x,y,v=[torch.from_numpy(np.stack(a)).float().to(DEVICE) for a in zip(*(patch(n,rng,aug) for n in names))]
        x=x.permute(0,3,1,2)/255.
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',enabled=DEVICE=='cuda',dtype=torch.float16):
            z=model(x)[:,0]
        z=z.float()
        bce=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*v).sum()/v.sum()
        pred=z.sigmoid()*v
        dice=1-((2*(pred*y).sum((1,2))+1e-6)/((pred+y*v).sum((1,2))+1e-6)).mean()
        loss=bce+mix*dice if mix>=0 else dice
        grad.scale(loss).backward()
        grad.step(opt)
        grad.update()
        val=loss.item()
        assert np.isfinite(val)
        trace.append(dict(run=run,step=k+1,loss=val,files=' '.join(names)))
        if k in (0,steps-1) or (k+1)%40==0:
            print(run,k+1,round(val,4),round(time.perf_counter()-t0,2),'s',len(seen),len(allow),flush=True)
    if not inner:assert seen==allow,(plan,allow-seen)
    save(CACHE/(run+'.csv'),trace)
    path=WEIGHTS/(run+'.pth')
    tmp=path.with_suffix('.part')
    torch.save({k:t.cpu() for k,t in model.state_dict().items()},tmp)
    tmp.replace(path)
    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"outputs")
    parser.add_argument("--fold", type=int, choices=range(-1,5), default=-1)
    parser.add_argument("--plan", choices=["D","DS","DH","DSH"], default="DSH")
    args = parser.parse_args()
    DATA_DIR = args.data
    START = args.start or DATA_DIR/"vessel_start.pth"
    cv2.setNumThreads(1)
    torch.set_num_threads(5 if DEVICE=="cpu" else 2)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    CACHE = WEIGHTS = demo.output_folder(args.out, "training")
    name = args.plan + ("" if args.fold == -1 else str(args.fold))
    print(DEVICE, WEIGHTS, flush=True)
    train(args.plan, args.fold, name)
