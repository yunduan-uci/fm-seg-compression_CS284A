"""Does integration amplify compression error?
Runs the full model and a compressed model from the SAME noise, in lockstep.
  final:      mask disagreement (1 - Dice between the two masks) and SDF RMS gap, per NFE
  trajectory: (NFE=32) accumulated gap ||x_c - x_f|| vs. sum of per-step errors dt*||v_c(x_f) - v_f(x_f)||

  python drift.py --data data/isic_t128      ->  results/drift_final.csv, results/drift_traj.csv
"""
import argparse, os, numpy as np, pandas as pd, torch
from common import SegData, load_model, pick_device


def cond_of(m, img):
    return m.encode(img) if getattr(m, "cond_enc", None) is not None else None


def vel(m, x, img, t, cond):
    xin = torch.cat([x, img], 1)
    return (m(xin, t, cond) if cond is not None else m(xin, t)).float()


def rms(a):
    return a.pow(2).mean((1, 2, 3)).sqrt()


def dice(a, b):
    inter = (a & b).sum((1, 2, 3)).float(); s = a.sum((1, 2, 3)) + b.sum((1, 2, 3))
    return torch.where(s > 0, 2 * inter / s.clamp(min=1), torch.ones_like(inter))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/isic_t128")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--nfe", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--pairs", nargs="+", default=[
        "fm2_w1.0:fm2int8_w1.0", "fm2_w0.5:fm2int8_w0.5",
        "fm2_w1.0:fm2pruned_w0.75", "fm2_w1.0:fm2pruned_w0.5", "fm2_w1.0:fm2pruned_w0.25"])
    a = ap.parse_args(); dev = pick_device()
    ds = torch.utils.data.Subset(SegData(os.path.join(a.data, "test.npz")), range(a.limit))
    dl = torch.utils.data.DataLoader(ds, 8, shuffle=False)
    final, traj = [], []
    for pair in a.pairs:
        fn, cn = pair.split(":")
        mf, _ = load_model(f"runs/{fn}/best.pt", dev); mc, _ = load_model(f"runs/{cn}/best.pt", dev)
        for nfe in a.nfe:
            g = torch.Generator(device=dev).manual_seed(1000 + nfe)
            dis, gap = [], []; acc_t = np.zeros(nfe); loc_t = np.zeros(nfe); nb = 0
            for img, _, _ in dl:
                img = img.to(dev); b, _, h, w = img.shape
                cf, cc = cond_of(mf, img), cond_of(mc, img)
                x0 = torch.randn(b, 1, h, w, device=dev, generator=g)
                xf, xc = x0.clone(), x0.clone(); dt = 1.0 / nfe; loc_sum = torch.zeros(b, device=dev)
                for i in range(nfe):
                    t = torch.full((b,), i * dt, device=dev)
                    vf = vel(mf, xf, img, t, cf); vc = vel(mc, xc, img, t, cc)
                    if nfe == 32:
                        loc_sum += dt * rms(vel(mc, xf, img, t, cc) - vf)
                    xf = xf + dt * vf; xc = xc + dt * vc
                    if nfe == 32:
                        acc_t[i] += rms(xc - xf).mean().item(); loc_t[i] += loc_sum.mean().item()
                dis.append((1 - dice(xc > 0, xf > 0)).cpu()); gap.append(rms(xc - xf).cpu()); nb += 1
            dis = torch.cat(dis); gap = torch.cat(gap)
            final.append(dict(pair=pair, nfe=nfe, mask_disagree=dis.mean().item(),
                              mask_disagree_p90=dis.quantile(0.9).item(), sdf_gap=gap.mean().item()))
            if nfe == 32:
                for i in range(nfe):
                    traj.append(dict(pair=pair, step=i + 1, t=(i + 1) / nfe,
                                     accumulated=acc_t[i] / nb, sum_of_step_errors=loc_t[i] / nb))
            print(pair, nfe, f"disagree={dis.mean():.4f}", flush=True)
    f = pd.DataFrame(final); tr = pd.DataFrame(traj)
    os.makedirs("results", exist_ok=True)
    f.to_csv("results/drift_final.csv", index=False); tr.to_csv("results/drift_traj.csv", index=False)
    print("\n== mask disagreement between full and compressed (same noise) ==")
    print(f.pivot(index="pair", columns="nfe", values="mask_disagree").round(4).to_string())
    print("\n== SDF gap (x truncation distance = pixels) ==")
    print(f.pivot(index="pair", columns="nfe", values="sdf_gap").round(4).to_string())
    if tr.empty:
        print("\n(trajectory test skipped: add 32 to --nfe to run it)")
        return
    print("\n== NFE=32 trajectory: accumulated gap / sum of per-step errors (< 1: errors cancel) ==")
    tr["ratio"] = tr.accumulated / tr.sum_of_step_errors
    print(tr[tr.step.isin([1, 2, 4, 8, 16, 24, 32])].pivot(index="pair", columns="step", values="ratio").round(3).to_string())


if __name__ == "__main__":
    main()
