"""Discriminative U-Net baseline (same backbone, no time input, BCE + Dice loss).

  python train_unet.py --data data/isic --width 1.0 --out runs/unet_w1.0
"""
import argparse, json, math, os
import torch
import torch.nn.functional as F
from model import UNet, n_params
from common import SegData, EMA, save_model, pick_device, Timer, seg_metrics


def dice_loss(logits, m, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * m).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def val_dice(model, loader, dev):
    model.eval(); ds = []
    for img, _, m in loader:
        pred = (model(img.to(dev)) > 0).cpu().numpy()[:, 0]
        ds += [seg_metrics(p, g)["dice"] for p, g in zip(pred, m.numpy()[:, 0] > 0.5)]
    return sum(ds) / len(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--eval_every", type=int, default=5)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = pick_device()
    os.makedirs(a.out, exist_ok=True)
    tr = SegData(os.path.join(a.data, "train.npz"), augment=True)
    va = SegData(os.path.join(a.data, "val.npz"))
    tl = torch.utils.data.DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     pin_memory=dev == "cuda", persistent_workers=a.workers > 0)
    vl = torch.utils.data.DataLoader(va, a.bs, num_workers=0)
    model = UNet(in_ch=3, width=a.width, time_cond=False).to(dev)
    print(f"params: {n_params(model) / 1e6:.2f}M")
    ema = EMA(model, 0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    steps = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[a.amp]
    scaler = torch.amp.GradScaler(enabled=(a.amp == "fp16" and dev == "cuda"))
    timer, best, log = Timer(), -1, []
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0.0
        for img, _, m in tl:
            img, m = img.to(dev), m.to(dev)
            with torch.autocast(device_type=dev, dtype=dtype or torch.float32, enabled=dtype is not None and dev == "cuda"):
                logits = model(img)
            logits = logits.float()
            loss = F.binary_cross_entropy_with_logits(logits, m) + dice_loss(logits, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            ema.update(model); tot += loss.item()
        rec = {"epoch": ep, "loss": tot / len(tl), "time": str(timer)}
        if ep % a.eval_every == 0 or ep == a.epochs:
            rec["val_dice"] = val_dice(ema.model, vl, dev)
            if rec["val_dice"] > best:
                best = rec["val_dice"]
                save_model(ema.model, os.path.join(a.out, "best.pt"), {"width": a.width, "epoch": ep, "kind": "unet"})
        log.append(rec); print(json.dumps(rec), flush=True)
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
    print("done", timer)


if __name__ == "__main__":
    main()
