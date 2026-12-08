"""U-Net uncertainty baselines for the referral comparison.

For each test image computes, for the discriminative U-Net:
  entropy : mean pixel binary entropy of a single pass (1 call)
  tta_std : mean pixel std of sigmoid probabilities across 4 flips (4 calls)
and writes results/unet_uncert.csv. Then prints referral curves
(Dice of the kept images after referring the most uncertain X%) next to the flow model.

  python unet_uncertainty.py --data data/isic_t128 --ckpt runs/unet_w1.0/best.pt
"""
import argparse, os
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from common import SegData, seg_metrics, load_model, pick_device


@torch.no_grad()
def flips(model, img):
    outs = [model(img),
            model(img.flip(-1)).flip(-1),
            model(img.flip(-2)).flip(-2),
            model(img.flip(-1, -2)).flip(-1, -2)]
    return torch.stack(outs)                       # (4,B,1,H,W) logits


def referral(df, score, dice="dice", fracs=(0.0, 0.1, 0.2, 0.3)):
    s = df.sort_values(score)
    n = len(s)
    return [s.iloc[: int(round(n * (1 - f)))][dice].mean() for f in fracs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/isic_t128")
    ap.add_argument("--ckpt", default="runs/unet_w1.0/best.pt")
    ap.add_argument("--fm_csv", default="results/fm2_test.csv")
    ap.add_argument("--out", default="results/unet_uncert.csv")
    a = ap.parse_args()
    dev = pick_device()
    ds = SegData(os.path.join(a.data, "test.npz"))
    dl = torch.utils.data.DataLoader(ds, 8, shuffle=False)
    model, _ = load_model(a.ckpt, dev)
    rows, idx = [], 0
    for img, _, m in dl:
        lg = flips(model, img.to(dev))
        p = torch.sigmoid(lg.float())
        p1 = p[0]
        ent = -(p1 * torch.log(p1 + 1e-6) + (1 - p1) * torch.log(1 - p1 + 1e-6))
        ent = ent.mean((1, 2, 3)).cpu().numpy()
        tstd = p.std(0).mean((1, 2, 3)).cpu().numpy()
        pred1 = (lg[0] > 0).cpu().numpy()[:, 0]
        pred4 = (lg.mean(0) > 0).cpu().numpy()[:, 0]
        for j, g in enumerate(m.numpy()[:, 0] > 0.5):
            rows.append(dict(idx=idx, entropy=float(ent[j]), tta_std=float(tstd[j]),
                             dice1=seg_metrics(pred1[j], g)["dice"],
                             dice4=seg_metrics(pred4[j], g)["dice"]))
            idx += 1
    u = pd.DataFrame(rows)
    u.to_csv(a.out, index=False)

    hdr = f"{'method':38s} {'calls':>5s} {'rho':>6s}  " + "  ".join(f"refer{p}%" for p in (0, 10, 20, 30))
    print(hdr)
    def show(name, calls, df, score, dice):
        r = spearmanr(df[score], 1 - df[dice])[0]
        print(f"{name:38s} {calls:>5d} {r:6.3f}  " + "  ".join(f"{v:7.4f}" for v in referral(df, score, dice)))
    show("U-Net, single-pass entropy", 1, u, "entropy", "dice1")
    show("U-Net, 4-flip TTA std", 4, u, "tta_std", "dice4")
    d = pd.read_csv(a.fm_csv)
    for mname, nfe, calls in [("fm2_w0.5", 1, 5), ("fm2int8_w0.5", 1, 5), ("fm2_w0.5", 32, 160)]:
        s = d[(d.model == mname) & (d.nfe == nfe) & (d.k == 5)]
        show(f"FM {mname} nfe{nfe} 5 samples", calls, s, "sample_std", "dice")
    rng = np.random.default_rng(0)
    s = d[(d.model == "fm2_w0.5") & (d.nfe == 1) & (d.k == 5)]
    rand = [np.mean([s.sample(frac=1 - f, random_state=i).dice.mean() for i in range(200)]) for f in (0.0, 0.1, 0.2, 0.3)]
    print(f"{'random referral (FM nfe1)':38s} {'':>5s} {'':>6s}  " + "  ".join(f"{v:7.4f}" for v in rand))


if __name__ == "__main__":
    main()
