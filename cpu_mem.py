"""Peak CPU memory (RSS) of one 1-step, 1-sample inference, each model in a fresh process.

  python cpu_mem.py            # -> results/cpu_mem.csv

fp32: loads runs/<name>/best.pt.  INT8: converts with FX (same as benchmark.py), saves a
TorchScript copy to /tmp, then loads that copy in a fresh process, as a deployment would.
Reported: peak RSS minus RSS right after `import torch` (= model + activations).
"""
import json, os, subprocess, sys

FP32 = ["fm2_w1.0", "fm2pruned_w0.75", "fm2pruned_w0.5", "fm2pruned_w0.25", "fm2_w0.5"]
INT8 = ["fm2_w1.0", "fm2_w0.5"]
SIZE = 256

CHILD = r'''
import resource, sys, json, torch
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
torch.set_num_threads(8)
mode, path, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
with torch.no_grad():
    img = torch.randn(1, 3, size, size)
    if mode == "fp32":
        sys.path.insert(0, ".")
        from common import load_model, euler_sample
        m, _ = load_model(path, "cpu")
        euler_sample(m, img, 1, 1)
    else:
        m = torch.jit.load(path, map_location="cpu").eval()
        x = torch.cat([torch.randn(1, 1, size, size), img], 1)
        m(x, torch.zeros(1))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(json.dumps(dict(base_MB=base, peak_MB=peak, used_MB=peak - base)))
'''

CONVERT = r'''
import sys, torch
sys.path.insert(0, ".")
from common import load_model
from benchmark import int8_fx
m, _ = load_model(sys.argv[1], "cpu")
q = int8_fx(m, int(sys.argv[3]))
x = (torch.randn(1, m.config["in_ch"], int(sys.argv[3]), int(sys.argv[3])), torch.rand(1))
ts = torch.jit.trace(q, x, check_trace=False)
torch.jit.save(ts, sys.argv[2])
print("saved", sys.argv[2], round(__import__("os").path.getsize(sys.argv[2]) / 2**20, 1), "MB")
'''


def run(code, *args):
    r = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-1500:]); return None
    return r.stdout.strip().splitlines()[-1]


rows = []
for name in FP32:
    ck = f"runs/{name}/best.pt"
    out = run(CHILD, "fp32", ck, SIZE)
    if out:
        d = json.loads(out); d.update(model=name, precision="fp32", file_MB=os.path.getsize(ck) / 2**20)
        rows.append(d); print(name, "fp32", f"{d['used_MB']:.0f} MB")
for name in INT8:
    ts = f"/tmp/{name}_int8.ts"
    print(run(CONVERT, f"runs/{name}/best.pt", ts, SIZE))
    out = run(CHILD, "int8", ts, SIZE)
    if out:
        d = json.loads(out); d.update(model=name, precision="int8", file_MB=os.path.getsize(ts) / 2**20)
        rows.append(d); print(name, "int8", f"{d['used_MB']:.0f} MB")

os.makedirs("results", exist_ok=True)
import csv
with open("results/cpu_mem.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["model", "precision", "file_MB", "base_MB", "peak_MB", "used_MB"])
    w.writeheader(); [w.writerow({k: r[k] for k in w.fieldnames}) for r in rows]
print("\nmodel              precision  file_MB  peak_RSS_MB  model+activations_MB")
for r in rows:
    print(f"{r['model']:18s} {r['precision']:9s} {r['file_MB']:8.1f} {r['peak_MB']:12.0f} {r['used_MB']:20.0f}")
