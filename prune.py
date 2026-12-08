"""Structured channel pruning of a trained CFM model to a target width, using
Torch-Pruning (L1-magnitude importance, uniform per-layer ratio). Then fine-tune
with the same CFM loss:

  python prune.py --ckpt runs/cfm_w1.0/best.pt --target_width 0.5 --out runs/pruned_w0.5/pruned_init.pt
  python train_cfm.py --data data/isic --init runs/pruned_w0.5/pruned_init.pt --out runs/pruned_w0.5 --epochs 30
"""
import argparse
import torch
import torch_pruning as tp
from common import load_model, save_model
from model import n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--target_width", type=float, required=True, help="relative to the source model, e.g. 0.5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    model, extra = load_model(a.ckpt, "cpu")
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    ex = (torch.randn(1, model.config["in_ch"], a.size, a.size), torch.rand(1))
    macs0, params0 = tp.utils.count_ops_and_params(model, ex)
    ratio = 1.0 - a.target_width
    kw = dict(importance=tp.importance.MagnitudeImportance(p=1), ignored_layers=[model.out_conv],
              global_pruning=False)  # GroupNorm groups are respected by Torch-Pruning itself
    try:
        pruner = tp.pruner.MetaPruner(model, ex, pruning_ratio=ratio, **kw)
    except TypeError:  # older torch-pruning
        pruner = tp.pruner.MetaPruner(model, ex, ch_sparsity=ratio, **kw)
    pruner.step()
    macs1, params1 = tp.utils.count_ops_and_params(model, ex)
    with torch.no_grad():
        y = model(*ex)
    assert y.shape[1] == model.config["out_ch"]
    model.config = dict(model.config, pruned_from=a.ckpt, target_width=a.target_width)
    save_model(model.eval(), a.out, {"width": a.target_width, "kind": "cfm", "pruned": True})
    print(f"params {params0 / 1e6:.2f}M -> {params1 / 1e6:.2f}M | MACs/call {macs0 / 1e9:.2f}G -> {macs1 / 1e9:.2f}G")
    print("saved", a.out)


if __name__ == "__main__":
    main()
