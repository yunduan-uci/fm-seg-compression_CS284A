"""Post-training INT8 quantization (simulated) of a trained CFM model.

Weights: symmetric per-output-channel INT8.  Activations (W8A8 mode): symmetric
per-tensor INT8 on the input of every Conv/Linear, scales calibrated on training
images over random t. The result is a float model with quantized values
("fake quant"), so accuracy can be evaluated on GPU with evaluate.py.
Real INT8 CPU latency is measured separately in benchmark.py --int8_cpu.

  python quantize.py --ckpt runs/cfm_w1.0/best.pt --data data/isic --mode w8a8 --out runs/int8_w1.0/best.pt
"""
import argparse, os
import torch
import torch.nn as nn
from common import load_model, save_model, SegData, pick_device
from model import ActQuantModule


def quant_weight_(mod):
    w = mod.weight.data
    s = w.abs().flatten(1).amax(1).clamp(min=1e-8) / 127.0
    shape = (-1,) + (1,) * (w.dim() - 1)
    mod.weight.data = (torch.round(w / s.view(shape)).clamp(-127, 127) * s.view(shape))


class ActQuant:
    def __init__(self):
        self.amax = 0.0
        self.calib = True

    def __call__(self, mod, inp):
        x = inp[0]
        if self.calib:
            self.amax = max(self.amax, float(torch.quantile(x.detach().abs().flatten().float()[:1_000_000], 0.9999)))
            return None
        s = max(self.amax, 1e-8) / 127.0
        return (torch.round(x / s).clamp(-127, 127) * s,) + tuple(inp[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="w8a8", choices=["w8", "w8a8"])
    ap.add_argument("--calib_batches", type=int, default=16)
    a = ap.parse_args()
    dev = pick_device()
    model, extra = load_model(a.ckpt, dev)
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    for _, m in layers:
        quant_weight_(m)
    if a.mode == "w8a8":
        obs = {}
        hooks = []
        for n, m in layers:
            obs[n] = ActQuant(); hooks.append(m.register_forward_pre_hook(obs[n]))
        dl = torch.utils.data.DataLoader(SegData(os.path.join(a.data, "train.npz")), 8, shuffle=True)
        with torch.no_grad():
            for i, (img, sdf, _) in enumerate(dl):
                if i >= a.calib_batches:
                    break
                img, sdf = img.to(dev), sdf.to(dev)
                t = torch.rand(len(img), device=dev)
                x0 = torch.randn_like(sdf)
                xt = (1 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * sdf
                model(torch.cat([xt, img], 1), t)
        for h in hooks:
            h.remove()
        # replace layers by wrappers holding the calibrated scale
        for n, m in layers:
            parent = model
            *path, last = n.split(".")
            for p in path:
                parent = getattr(parent, p)
            wrapped = ActQuantModule(m, obs[n].amax)
            if isinstance(parent, nn.Sequential) or last.isdigit():
                parent[int(last)] = wrapped
            else:
                setattr(parent, last, wrapped)
    save_model(model.eval(), a.out, dict(extra, quant=a.mode))
    print(f"saved {a.mode} model ->", a.out)


if __name__ == "__main__":
    main()
