"""Cost of every checkpoint: params, MACs per network call, MACs per segmentation
(x NFE x K), measured latency on GPU and CPU, and GPU peak memory.

  python benchmark.py --ckpt runs/*/best.pt --out results/bench.csv
  python benchmark.py --ckpt runs/cfm_w1.0/best.pt runs/cfm_w0.5/best.pt --int8_cpu --out results/bench_int8.csv

Latency is per image for a full segmentation: NFE sequential calls on a batch of K
samples. CPU latency is measured for one call and for NFE=--cpu_check_nfe, then
extrapolated linearly to the other NFE values (steps are strictly sequential).
"""
import argparse, csv, os, time, copy, warnings
warnings.filterwarnings("ignore")
import torch
import torch_pruning as tp
from common import load_model, euler_sample


def time_fn(fn, device, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


class _TwoArg(torch.nn.Module):
    """FX traces optional arguments as symbols; wrap so `cond` stays a real None."""
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.config = m.config

    def forward(self, x, t):
        return self.m(x, t)


def int8_fx(model, size):
    """Real INT8 (x86/fbgemm) static quantisation with FX graph mode, for CPU latency.
    (The image encoder, if any, is recomputed inside every call of the converted model, so
    INT8 latency of encoder models is an upper bound for NFE > 1.)"""
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    m = _TwoArg(copy.deepcopy(model).cpu().eval())
    ex = (torch.randn(1, m.config["in_ch"], size, size), torch.rand(1))
    prep = prepare_fx(m, get_default_qconfig_mapping("x86"), ex)
    with torch.no_grad():
        for _ in range(4):
            prep(torch.randn(1, m.config["in_ch"], size, size), torch.rand(1))
    return convert_fx(prep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--nfe", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--cpu_threads", type=int, default=4)
    ap.add_argument("--cpu_check_nfe", type=int, default=4)
    ap.add_argument("--no_gpu", action="store_true")
    ap.add_argument("--no_cpu", action="store_true")
    ap.add_argument("--int8_cpu", action="store_true", help="also measure real INT8 CPU latency (FX)")
    a = ap.parse_args()
    torch.set_num_threads(a.cpu_threads)
    rows = []
    for path in a.ckpt:
        name = os.path.basename(os.path.dirname(path))
        model, extra = load_model(path, "cpu")
        kind = extra.get("kind", "cfm")
        cin = model.config["in_ch"]
        img = torch.randn(1, 3, a.size, a.size)
        ex = (torch.randn(1, cin, a.size, a.size), torch.rand(1)) if kind == "cfm" else (torch.randn(1, cin, a.size, a.size),)
        try:
            macs, params = tp.utils.count_ops_and_params(model, ex)
        except Exception:
            macs, params = float("nan"), sum(p.numel() for p in model.parameters())
        # image encoder (if any) runs once per image, the rest once per Euler step and sample
        macs_enc = 0.0
        if getattr(model, "cond_enc", None) is not None:
            macs_enc, _ = tp.utils.count_ops_and_params(model.cond_enc, (torch.randn(1, 3, a.size, a.size),))
        variants = [("fp32", model)]
        if a.int8_cpu and kind == "cfm":
            try:
                variants.append(("int8_fx", int8_fx(model, a.size)))
            except Exception as e:
                print(f"[{name}] INT8 FX conversion failed: {type(e).__name__}: {e}")
        nfes = a.nfe if kind == "cfm" else [0]
        ks = a.k if kind == "cfm" else [1, 4]
        for prec, mdl in variants:
            for k in ks:
                # one network call on a batch of k
                if kind == "cfm":
                    xin = (torch.randn(k, cin, a.size, a.size), torch.rand(k))
                else:
                    xin = (torch.randn(k, cin, a.size, a.size),)
                cpu_call = cpu_enc = None
                if not a.no_cpu:
                    with torch.no_grad():
                        has_enc = prec == "fp32" and getattr(mdl, "cond_enc", None) is not None
                        if has_enc:   # encoder once per image + backbone once per step
                            img1 = torch.randn(1, 3, a.size, a.size)
                            cpu_enc = time_fn(lambda: mdl.encode(img1), "cpu", warmup=1, reps=3)
                            condk = [f.repeat(k, 1, 1, 1) for f in mdl.encode(img1)]
                            cpu_call = time_fn(lambda: mdl(*xin, condk), "cpu", warmup=1, reps=3)
                        else:
                            cpu_call = time_fn(lambda: mdl(*xin), "cpu", warmup=1, reps=3)
                        if kind == "cfm":
                            check = time_fn(lambda: euler_sample(mdl, img, a.cpu_check_nfe, k), "cpu", warmup=0, reps=1)
                            ext = (cpu_enc or 0) + cpu_call * a.cpu_check_nfe
                            print(f"[{name} {prec} k={k}] CPU step {cpu_call * 1e3:.0f} ms"
                                  f"{f' + encoder {cpu_enc * 1e3:.0f} ms' if cpu_enc else ''}, "
                                  f"NFE={a.cpu_check_nfe} measured {check:.2f}s vs extrapolated {ext:.2f}s")
                gpu_model = None
                if not a.no_gpu and torch.cuda.is_available() and prec == "fp32":
                    gpu_model = mdl.cuda()
                for nfe in nfes:
                    row = dict(model=name, kind=kind, precision=prec, width=extra.get("width", ""),
                               params_M=params / 1e6, macs_call_G=macs / 1e9 if prec == "fp32" else "",
                               nfe=nfe, k=k,
                               macs_enc_G=macs_enc / 1e9,
                               macs_seg_G=(macs_enc + (macs - macs_enc) * max(nfe, 1) * k) / 1e9 if prec == "fp32" else "")
                    if cpu_call is not None:
                        row["cpu_latency_s"] = ((cpu_enc or 0) + cpu_call * max(nfe, 1)) if kind == "cfm" else cpu_call
                    if gpu_model is not None:
                        g = img.cuda()
                        torch.cuda.reset_peak_memory_stats()
                        with torch.no_grad():
                            if kind == "cfm":
                                lat = time_fn(lambda: euler_sample(gpu_model, g, nfe, k), "cuda")
                            else:
                                gx = g.repeat(k, 1, 1, 1)
                                lat = time_fn(lambda: gpu_model(gx), "cuda")
                        row["gpu_latency_s"] = lat
                        row["gpu_peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
                    rows.append(row)
                    print(row, flush=True)
                if gpu_model is not None:
                    mdl.cpu()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print("saved", a.out)


if __name__ == "__main__":
    main()
