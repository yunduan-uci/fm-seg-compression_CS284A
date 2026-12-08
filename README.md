# Does Compression Error Accumulate Over Sampling Steps?

Compressing a flow-matching model for skin lesion segmentation (ISIC 2018 Task 1).
CS 184A/284A final project, UC Irvine, Fall 2026. Yunduan Lou, Yingjie Ma.

A conditional flow-matching (CFM) segmenter calls the same U-Net at every sampling step,
so the error of a compressed network could build up over the steps, as reported for
quantized diffusion models. We compress the network three ways (INT8 quantization,
structured pruning, training a smaller network directly), run every version at 1 to 32
Euler steps, and compare each compressed model with the full one from the same noise.

## Main findings (test split, 1,000 images)

| Question | Finding |
|---|---|
| Compression error vs. steps | The gap between compressed and full model is **largest at 1 step** for every method and shrinks with more steps (INT8: ~3.3 → 2.1 px; prune to 0.25: ~9.7 → 6.6 px). Dice change stays within ±0.015 at every step count. |
| Number of steps | With one annotation per image, **1 step is the most accurate** (width 0.5, mean of 5 samples: Dice 0.876 at 1 step vs. 0.861 at 32). Averaging 5 samples stabilises multi-step results (32 steps: Dice 0.840 → 0.861, HD95 28.7 → 22.1 px). |
| INT8 | 2.6× faster on CPU, 4× smaller file, Dice −0.004. |
| Pruning | 3.8–11.7× faster, overall Dice unchanged, but Dice on the largest 25% of lesions drops from 0.823 to 0.79. Training the small network directly does not have this problem (0.841). |
| Best setting | Width 0.5 trained directly + INT8, 1 step: **46 ms per image on CPU** (vs. 73 s for full model, 32 steps × 5 samples), Dice 0.868. |
| Baseline | Discriminative U-Net: Dice 0.881 [0.872–0.889]; our flow model: 0.876 [0.867–0.884]. |

![Ground truth vs. full, INT8 and pruned models on a small, medium and large lesion](figures_fm2/qualitative.png)

*Small and medium lesions are traced almost perfectly by every model; on large, faint lesions the pruned model misses much of the inside (right: worst case).*

Result files are in `results/`, figures in `figures_fm2/`.
Files without the `fm2_` prefix (`test.csv`, `bench.csv`, `bench_int8.csv`, `variants_val.csv`) are from the earlier v1 model and the design-selection runs.

## Setup
```
conda create -n fmseg python=3.10 -y && conda activate fmseg
pip install -r requirements.txt          # install the PyTorch build that matches your CUDA first
```

## Data (ISIC 2018 Task 1)
The data are not included in this repository (see the ISIC terms of use).
```
bash download_isic.sh --all              # training + official validation/test sets -> ISIC2018/
RAW=ISIC2018 bash run_all.sh prep        # data/isic: SDF truncated at 32 px (v1 and ablation)
RAW=ISIC2018 bash run_all.sh prep128     # data/isic_t128: SDF truncated at 128 px (final model)
```
If a download fails, get the file from https://challenge.isic-archive.com/data/#2018,
put the .zip in `ISIC2018/` and re-run the script.

## Reproducing the results
Final model (`TAG=fm2`: separate image encoder + endpoint loss + 128 px SDF):
```
export DATA=data/isic_t128 TAG=fm2 FLAGS="--cond_encoder --aux_weight 1.0"
EPOCHS=120 bash run_all.sh train   # widths 1.0/0.75/0.5/0.25 + U-Net baseline
bash run_all.sh compress           # prune 1.0 -> 0.75/0.5/0.25 + 50 epochs fine-tuning; INT8 of 1.0 and 0.5
bash run_all.sh eval               # every model x steps {1,2,4,8,16,32} x samples {1,5}  -> results/fm2_test.csv
bash run_all.sh bench              # params, MACs, GPU/CPU latency, real INT8 CPU latency -> results/fm2_bench*.csv
bash run_all.sh analyze            # summary tables + figures                              -> figures_fm2/
bash run_all.sh extras             # drift, CPU memory, U-Net uncertainty, qualitative figure
```
Ablation of the design choices (width 0.5, 100 epochs):
```
EPOCHS=100 bash run_all.sh variants && bash run_all.sh ablation   # -> results/ablation_test.csv
```
Training runs on one 24 GB GPU (RTX 3090); the full pipeline takes about a day.
Run trainings one at a time on a 24 GB card (three in parallel ran out of memory).

| result | script | output |
|---|---|---|
| Dice / HD95 vs. steps, by lesion size, uncertainty | `evaluate.py`, `analyze.py` | `results/fm2_test.csv`, `figures_fm2/summary*.csv` |
| Compressed vs. full model from the same noise | `drift.py` | `results/drift_final.csv`, `results/drift_traj.csv` |
| Speed, MACs, GPU memory | `benchmark.py` | `results/fm2_bench.csv`, `results/fm2_bench_int8.csv` |
| CPU memory, model file size | `cpu_mem.py` | `results/cpu_mem.csv` |
| Uncertainty referral vs. U-Net entropy / flip TTA | `unet_uncertainty.py` | `results/unet_uncert.csv` |
| Qualitative figure | `qual.py` | `figures_fm2/qualitative.png` |
| Design ablation | `evaluate.py` | `results/ablation_test.csv` |

## Files
- `prepare_data.py` resize to 256 × 256, mask → truncated signed distance (positive inside), splits
- `model.py` width-scalable U-Net (GroupNorm), optional image encoder injected at every scale
- `common.py` dataset, CFM loss (+ endpoint loss), Euler sampler, EMA, metrics (Dice, IoU, HD95, NSD@2px, area ratio)
- `train_cfm.py` / `train_unet.py` training (bf16 autocast, EMA, best-on-val checkpoint)
- `prune.py` L1 structured pruning with Torch-Pruning; pruned shapes match the native widths
- `quantize.py` simulated W8A8 INT8 for accuracy; `benchmark.py` real FX INT8 (fbgemm) for CPU latency
- `evaluate.py`, `benchmark.py`, `analyze.py`, `drift.py`, `cpu_mem.py`, `unet_uncertainty.py`, `qual.py`

## Notes and limitations
- One Euler step from noise returns (approximately) the conditional mean mask, so at 1 step the
  flow model behaves like a discriminative regressor; its uncertainty is on par with U-Net + flip TTA.
- ISIC has one annotation per image. Multi-annotator data (e.g. LIDC-IDRI) is where more steps
  and samples should matter; not tested here.
- Pruned models get 50 extra fine-tuning epochs, so pruned vs. trained-small is not compute-matched.
- HD95 is in pixels at 256 × 256. CPU latency of INT8 models with the image encoder is an upper
  bound for more than one step (the encoder is recomputed inside each call).

## License
MIT, see `LICENSE`. ISIC 2018 data are subject to their own license.
