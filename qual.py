"""Qualitative figure: ground truth vs. full / INT8 / pruned-0.25 contours on a small, a medium
and a large test lesion (1 step, mean of K=5 samples). The large example is the one with the
biggest full-vs-pruned Dice gap (a worst case, not a typical one).

  python qual.py   ->  figures_fm2/qualitative.png
"""
import os, numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import SegData, load_model, euler_sample, seg_metrics, pick_device

DATA = "data/isic_t128/test.npz"
K = 5
MODELS = [("Full model", "fm2_w1.0", "#2B63A8", "-", 3.0),
          ("INT8", "fm2int8_w1.0", "#9CC3F0", ":", 2.4),
          ("Pruned 0.25", "fm2pruned_w0.25", "#C2551F", "-", 3.0)]

ds = SegData(DATA)
raw = np.load(DATA)["images"]
masks = np.load(DATA)["masks"]
if masks.ndim == 4:
    masks = masks[..., 0]
inside = np.array([(m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum()) == 0 for m in masks > 0])

d = pd.read_csv("results/fm2_test.csv")
d = d[(d.nfe == 1) & (d.k == K)]
piv = d.pivot_table(index="idx", columns="model", values="dice")
area = d[d.model == "fm2_w1.0"].set_index("idx").gt_area_frac
q = pd.qcut(area, 4, labels=False)
full, p25 = piv["fm2_w1.0"], piv["fm2pruned_w0.25"]
ok = pd.Series(inside[piv.index], index=piv.index)
pick = []
for qq in (0, 1):
    c = piv[(q == qq) & ok & (full > 0.92) & ((full - p25).abs() < 0.03)]
    pick.append(c["fm2_w1.0"].idxmax())
gap = (full - p25)[(q == 3) & ok & (full >= 0.85)]
pick.append(gap.idxmax())
titles = ["Small lesion", "Medium lesion", "Large lesion"]

dev = pick_device()
preds = {}
for label, name, *_ in MODELS:
    m, _ = load_model(f"runs/{name}/best.pt", dev)
    out = []
    for i in pick:
        img = ds[i][0][None].to(dev)
        g = torch.Generator(device=dev).manual_seed(7)
        x = euler_sample(m, img, 1, K, generator=g).mean(0)[0, 0]
        out.append((x > 0).cpu().numpy())
    preds[label] = out
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
fig.patch.set_alpha(0)
for j, (ax, i) in enumerate(zip(axes, pick)):
    gt = ds[i][2][0].numpy() > 0.5
    ax.imshow(raw[i])
    lines = []
    for label, _, col, ls, lw in MODELS:
        p = preds[label][j]
        ax.contour(p, levels=[0.5], colors=col, linewidths=lw, linestyles=ls)
        lines.append(f"{label}: {seg_metrics(p, gt)['dice']:.2f}")
    ax.contour(gt, levels=[0.5], colors="white", linewidths=2.2)
    ax.set_title(titles[j], fontsize=17, color="#16233D", fontweight="bold", pad=8)
    ax.text(0.5, -0.04, "   ·   ".join(lines), transform=ax.transAxes, ha="center", va="top",
            fontsize=11.5, color="#44506A")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
handles = [Line2D([0], [0], color="white", lw=2.2, label="Ground truth")] + \
          [Line2D([0], [0], color=c, lw=lw, ls=ls, label=l) for l, _, c, ls, lw in MODELS]
leg = fig.legend(handles=handles, loc="lower center", ncol=4, frameon=True, fontsize=14, bbox_to_anchor=(0.5, -0.01))
leg.get_frame().set_facecolor("#8A8F99"); leg.get_frame().set_alpha(0.35); leg.get_frame().set_edgecolor("none")
plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.17, wspace=0.04)
os.makedirs("figures_fm2", exist_ok=True)
fig.savefig("figures_fm2/qualitative.png", dpi=200, transparent=True)
print("saved figures_fm2/qualitative.png; picked test idx", pick)
