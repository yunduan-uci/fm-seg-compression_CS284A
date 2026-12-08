"""Train a conditional flow-matching segmentation model (one width per run).

  python train_cfm.py --data data/isic --width 1.0 --out runs/cfm_w1.0
"""
import argparse, json, math, os
import torch
from model import UNet, n_params
from common import SegData, cfm_loss, EMA, save_model, pick_device, Timer, euler_sample, seg_metrics


def evaluate_quick(model, loader, device, nfe=8, max_batches=1000):
    """Validation Dice on the whole val split, fixed noise seed (comparable across epochs)."""
    model.eval(); ds = []
    gen = torch.Generator(device=device).manual_seed(0)
    for i, (img, sdf, m) in enumerate(loader):
        if i >= max_batches:
            break
        x = euler_sample(model, img.to(device), nfe, generator=gen)[0]
        pred = (x > 0).cpu().numpy()[:, 0]
        for p, g in zip(pred, m.numpy()[:, 0] > 0.5):
            ds.append(seg_metrics(p, g)["dice"])
    return sum(ds) / max(len(ds), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--init", default=None, help="checkpoint to start from (used for pruned fine-tuning)")
    ap.add_argument("--cond_encoder", action="store_true", help="separate image encoder with multi-scale injection")
    ap.add_argument("--aux_weight", type=float, default=0.0, help="weight of the BCE+Dice endpoint loss (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = pick_device()
    os.makedirs(a.out, exist_ok=True)

    tr = SegData(os.path.join(a.data, "train.npz"), augment=True)
    va = SegData(os.path.join(a.data, "val.npz"))
    tl = torch.utils.data.DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     pin_memory=dev == "cuda", persistent_workers=a.workers > 0)
    vl = torch.utils.data.DataLoader(va, a.bs, shuffle=False, num_workers=0)

    if a.init:
        from common import load_model
        model, _ = load_model(a.init, dev)
        model.train()
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        model = UNet(in_ch=4, width=a.width, time_cond=True, cond_encoder=a.cond_encoder).to(dev)
    print(f"params: {n_params(model) / 1e6:.2f}M  train: {len(tr)}  val: {len(va)}  device: {dev}  "
          f"encoder: {getattr(model, 'cond_enc', None) is not None}  aux: {a.aux_weight}  SDF trunc: {tr.trunc}px")
    ema = EMA(model, a.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    steps = a.epochs * len(tl)
    warm = min(500, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[a.amp]
    scaler = torch.amp.GradScaler(enabled=(a.amp == "fp16" and dev == "cuda"))

    timer, log, best = Timer(), [], -1
    for ep in range(1, a.epochs + 1):
        model.train(); tot = 0.0
        for img, sdf, m in tl:
            img, sdf, m = (v.to(dev, non_blocking=True) for v in (img, sdf, m))
            with torch.autocast(device_type=dev, dtype=dtype or torch.float32, enabled=dtype is not None and dev == "cuda"):
                loss = cfm_loss(model, img, sdf, m, a.aux_weight, tr.trunc)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            ema.update(model)
            tot += loss.item()
        rec = {"epoch": ep, "loss": tot / len(tl), "time": str(timer)}
        if ep % a.eval_every == 0 or ep == a.epochs:
            rec["val_dice_nfe8"] = evaluate_quick(ema.model, vl, dev)
            if rec["val_dice_nfe8"] > best:
                best = rec["val_dice_nfe8"]
                save_model(ema.model, os.path.join(a.out, "best.pt"), {"width": a.width, "epoch": ep, "kind": "cfm"})
        log.append(rec)
        print(json.dumps(rec), flush=True)
        save_model(ema.model, os.path.join(a.out, "last.pt"), {"width": a.width, "epoch": ep, "kind": "cfm"})
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
    print("done", timer)


if __name__ == "__main__":
    main()
