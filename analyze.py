"""Summaries and figures from evaluate.py (+ optional benchmark.py) CSVs.

  python analyze.py --results results/test.csv --bench results/bench.csv --out figures/
Outputs:
  summary.csv            mean and 95% bootstrap CI per (model, nfe, k)
  summary_by_size.csv    Dice / HD95 per lesion-area quartile
  uncertainty.csv        Spearman(sample std, 1 - Dice) per (model, nfe)
  dice_vs_nfe.png, hd95_vs_nfe.png, area_ratio_vs_nfe.png, heatmap_dice.png,
  pareto_gpu.png / pareto_cpu.png (if --bench)
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


def boot_ci(x, n=1000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def summarize(df):
    rows = []
    for (m, nfe, k), g in df.groupby(["model", "nfe", "k"]):
        r = dict(model=m, kind=g.kind.iloc[0], width=g.width.iloc[0], nfe=nfe, k=k, n=len(g))
        for col in ["dice", "iou", "hd95", "nsd", "area_ratio"]:
            r[col] = g[col].mean()
            if col in ("dice", "hd95"):
                r[col + "_lo"], r[col + "_hi"] = boot_ci(g[col])
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--bench")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--k", type=int, default=1, help="which K to plot for CFM curves")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.results)
    df = df.drop_duplicates(["model", "nfe", "k", "idx"], keep="last")
    s = summarize(df)
    s.to_csv(os.path.join(a.out, "summary.csv"), index=False)

    # lesion-size quartiles (computed once from ground truth areas)
    areas = df.groupby("idx").gt_area_frac.first()
    q = pd.qcut(areas, 4, labels=["Q1 (small)", "Q2", "Q3", "Q4 (large)"])
    df["size_q"] = df.idx.map(q)
    bys = df.groupby(["model", "nfe", "k", "size_q"], observed=True)[["dice", "hd95"]].mean().reset_index()
    bys.to_csv(os.path.join(a.out, "summary_by_size.csv"), index=False)

    unc = []
    for (m, nfe), g in df[df.sample_std.notna() & (df.k > 1)].groupby(["model", "nfe"]):
        rho, p = spearmanr(g.sample_std, 1 - g.dice)
        unc.append(dict(model=m, nfe=nfe, spearman_std_vs_error=rho, p=p))
    pd.DataFrame(unc).to_csv(os.path.join(a.out, "uncertainty.csv"), index=False)

    cfm = s[(s.kind == "cfm") & (s.k == a.k)].sort_values(["model", "nfe"])
    base = s[s.kind == "unet"]
    for metric, ylabel in [("dice", "Dice"), ("hd95", "HD95 (px)"), ("area_ratio", "pred / true lesion area")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for m, g in cfm.groupby("model"):
            ls = "--" if "prun" in m else (":" if "int8" in m else "-")
            ax.plot(g.nfe, g[metric], ls, marker="o", label=m)
            if metric + "_lo" in g:
                ax.fill_between(g.nfe, g[metric + "_lo"], g[metric + "_hi"], alpha=0.15)
        for _, r in base.iterrows():
            ax.axhline(r[metric], color="gray", lw=0.8, ls="-." if r.k > 1 else ":")
            ax.text(cfm.nfe.max() if len(cfm) else 1, r[metric], f" {r.model} k={r.k}", fontsize=7, va="bottom", ha="right")
        if metric == "area_ratio":
            ax.axhline(1.0, color="k", lw=0.6)
        ax.set_xscale("log", base=2); ax.set_xlabel("NFE (Euler steps)"); ax.set_ylabel(ylabel)
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{metric}_vs_nfe.png"), dpi=160); plt.close(fig)

    piv = cfm.pivot_table(index="model", columns="nfe", values="dice")
    if len(piv):
        fig, ax = plt.subplots(figsize=(1.2 * piv.shape[1] + 2, 0.5 * piv.shape[0] + 1.5))
        im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(piv.shape[0]), piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", fontsize=7, color="w")
        ax.set_xlabel("NFE"); fig.colorbar(im, label="Dice"); fig.tight_layout()
        fig.savefig(os.path.join(a.out, "heatmap_dice.png"), dpi=160); plt.close(fig)

    if a.bench:
        b = pd.read_csv(a.bench)
        b = b[b.get("precision", "fp32") == "fp32"] if "precision" in b else b
        mm = s.merge(b[["model", "nfe", "k"] + [c for c in ("gpu_latency_s", "cpu_latency_s", "macs_seg_G") if c in b]],
                     on=["model", "nfe", "k"], how="inner")
        mm.to_csv(os.path.join(a.out, "cost_accuracy.csv"), index=False)
        for col, fn in [("gpu_latency_s", "pareto_gpu.png"), ("cpu_latency_s", "pareto_cpu.png"), ("macs_seg_G", "pareto_macs.png")]:
            if col not in mm or mm[col].isna().all():
                continue
            fig, ax = plt.subplots(figsize=(6, 4))
            for m, g in mm.groupby("model"):
                g = g.sort_values(col)
                ax.plot(g[col], g.dice, marker="o", ms=3, label=m)
            ax.set_xscale("log"); ax.set_xlabel(col); ax.set_ylabel("Dice"); ax.grid(alpha=0.3)
            ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(a.out, fn), dpi=160); plt.close(fig)
            # best config under each budget
        if "cpu_latency_s" in mm and "macs_seg_G" in mm:
            print("\nBest Dice under CPU-latency budget vs. under the equivalent MACs ranking:")
            for budget in np.quantile(mm.cpu_latency_s.dropna(), [0.25, 0.5, 0.75]):
                ok = mm[mm.cpu_latency_s <= budget]
                if len(ok):
                    r = ok.loc[ok.dice.idxmax()]
                    print(f"  CPU <= {budget:.2f}s: {r.model} nfe={r.nfe} k={r.k} Dice={r.dice:.4f}")
    print(s.to_string(index=False, max_rows=80))
    print("saved to", a.out)


if __name__ == "__main__":
    main()
