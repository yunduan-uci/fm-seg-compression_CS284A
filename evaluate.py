"""Evaluate checkpoints on a split.

CFM models: every NFE in --nfe, with K=1 (first sample) and K=--k (mean of k SDF samples).
U-Net baselines: single pass (K=1) and 4-way flip test-time augmentation (K=4).
Writes one row per (model, nfe, k, image) to --out CSV (appends).

  python evaluate.py --data data/isic --split test --ckpt runs/*/best.pt --out results/test.csv
"""
import argparse, csv, os
import numpy as np
import torch
from common import SegData, euler_sample, seg_metrics, load_model, pick_device, Timer

FIELDS = ["model", "kind", "width", "nfe", "k", "idx", "dice", "iou", "hd95", "nsd",
          "area_ratio", "gt_area_frac", "sample_std"]


def model_name(path):
    return os.path.basename(os.path.dirname(path)) + ("" if path.endswith("best.pt") else ":" + os.path.basename(path))


@torch.no_grad()
def tta_logits(model, img):
    out = model(img)
    out = out + model(img.flip(-1)).flip(-1)
    out = out + model(img.flip(-2)).flip(-2)
    out = out + model(img.flip(-1, -2)).flip(-1, -2)
    return out / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nfe", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (fast sweeps)")
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    dev = pick_device()
    ds = SegData(os.path.join(a.data, f"{a.split}.npz"))
    if a.limit:
        ds = torch.utils.data.Subset(ds, range(min(a.limit, len(ds))))
    dl = torch.utils.data.DataLoader(ds, a.bs, shuffle=False)
    new = not os.path.exists(a.out)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    f = open(a.out, "a", newline="")
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()

    for path in a.ckpt:
        model, extra = load_model(path, dev)
        name, kind = model_name(path), extra.get("kind", "cfm")
        width = extra.get("width", "")
        timer = Timer()
        if kind == "unet":
            idx = 0
            for img, _, m in dl:
                img = img.to(dev)
                p1 = (model(img) > 0).cpu().numpy()[:, 0]
                p4 = (tta_logits(model, img) > 0).cpu().numpy()[:, 0]
                for j, g in enumerate(m.numpy()[:, 0] > 0.5):
                    for k, p in ((1, p1[j]), (4, p4[j])):
                        w.writerow(dict(model=name, kind=kind, width=width, nfe=0, k=k, idx=idx,
                                        sample_std="", **seg_metrics(p, g)))
                    idx += 1
        else:
            for nfe in a.nfe:
                gen = torch.Generator(device=dev).manual_seed(a.seed + nfe)
                idx = 0
                for img, _, m in dl:
                    xs = euler_sample(model, img.to(dev), nfe, k=a.k, generator=gen)  # (k,B,1,H,W)
                    first = (xs[0] > 0).cpu().numpy()[:, 0]
                    mean = (xs.mean(0) > 0).cpu().numpy()[:, 0]
                    std = xs.std(0).mean((1, 2, 3)).cpu().numpy() if a.k > 1 else np.zeros(len(img))
                    for j, g in enumerate(m.numpy()[:, 0] > 0.5):
                        w.writerow(dict(model=name, kind=kind, width=width, nfe=nfe, k=1, idx=idx,
                                        sample_std="", **seg_metrics(first[j], g)))
                        if a.k > 1:
                            w.writerow(dict(model=name, kind=kind, width=width, nfe=nfe, k=a.k, idx=idx,
                                            sample_std=float(std[j]), **seg_metrics(mean[j], g)))
                        idx += 1
                f.flush()
                print(f"{name} nfe={nfe} done ({timer})", flush=True)
        print(f"{name}: finished in {timer}")
    f.close()


if __name__ == "__main__":
    main()
