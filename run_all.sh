#!/usr/bin/env bash
# Full pipeline. Run stages one at a time; each stage only needs the previous ones.
#   bash run_all.sh prep        # once
#   bash run_all.sh train       # 4 native widths + U-Net baseline (the long part)
#   bash run_all.sh compress    # pruning + fine-tuning, INT8
#   bash run_all.sh eval        # NFE x K sweep on the test split
#   bash run_all.sh bench       # cost measurements
#   bash run_all.sh analyze     # tables + figures
#   bash run_all.sh ablation    # width-0.5 design variants on the test split
#   bash run_all.sh extras      # drift, CPU memory, U-Net uncertainty baseline, qualitative figure
# Choose the GPU with CUDA_VISIBLE_DEVICES=0 bash run_all.sh train
set -euo pipefail
DATA=${DATA:-data/isic}
RAW=${RAW:-ISIC2018}            # folder holding the unzipped ISIC 2018 Task 1 archives
EPOCHS=${EPOCHS:-100}
FT_EPOCHS=${FT_EPOCHS:-50}
FLAGS=${FLAGS:-}                # e.g. "--cond_encoder --aux_weight 1.0"
AUX=$(echo "$FLAGS" | grep -oP '(?<=--aux_weight )[0-9.]+' || true)
TAG=${TAG:-cfm}                 # run-name prefix, e.g. TAG=fm2 -> runs/fm2_w1.0
WIDTHS=${WIDTHS:-"1.0 0.75 0.5 0.25"}
mkdir -p runs results figures logs

case "${1:-}" in
prep128)
  # truncated SDF at 128 px (size/2): large lesions get informative targets inside
  python prepare_data.py --out data/isic_t128 --trunc 128 \
    --train_img $RAW/ISIC2018_Task1-2_Training_Input --train_mask $RAW/ISIC2018_Task1_Training_GroundTruth \
    --val_img $RAW/ISIC2018_Task1-2_Validation_Input --val_mask $RAW/ISIC2018_Task1_Validation_GroundTruth \
    --test_img $RAW/ISIC2018_Task1-2_Test_Input --test_mask $RAW/ISIC2018_Task1_Test_GroundTruth ;;
variants)
  # design selection at width 0.5 (run in parallel on one GPU); compare on the val split
  python train_cfm.py --data data/isic_t128 --width 0.5 --epochs $EPOCHS --cond_encoder --aux_weight 1.0 \
    --out runs/varA_enc_aux_t128 > logs/varA.log 2>&1 &
  python train_cfm.py --data data/isic --width 0.5 --epochs $EPOCHS --cond_encoder --aux_weight 1.0 \
    --out runs/varB_enc_aux_t32 > logs/varB.log 2>&1 &
  python train_cfm.py --data data/isic_t128 --width 0.5 --epochs $EPOCHS --aux_weight 1.0 \
    --out runs/varC_aux_t128 > logs/varC.log 2>&1 &
  wait
  python evaluate.py --data data/isic --split val --nfe 1 2 4 8 --k 5 --out results/variants_val.csv \
    --ckpt runs/var*/best.pt runs/cfm_w0.5/best.pt runs/unet_w1.0/best.pt
  python analyze.py --results results/variants_val.csv --out figures_variants ;;
prep)
  if [ -d "$RAW/ISIC2018_Task1_Test_GroundTruth" ]; then
    python prepare_data.py --out $DATA \
      --train_img $RAW/ISIC2018_Task1-2_Training_Input --train_mask $RAW/ISIC2018_Task1_Training_GroundTruth \
      --val_img $RAW/ISIC2018_Task1-2_Validation_Input --val_mask $RAW/ISIC2018_Task1_Validation_GroundTruth \
      --test_img $RAW/ISIC2018_Task1-2_Test_Input --test_mask $RAW/ISIC2018_Task1_Test_GroundTruth
  else
    echo "Official test masks not found -> fixed 80/10/10 split of the training set"
    python prepare_data.py --out $DATA \
      --train_img $RAW/ISIC2018_Task1-2_Training_Input --train_mask $RAW/ISIC2018_Task1_Training_GroundTruth
  fi ;;
train)
  for w in $WIDTHS; do
    python train_cfm.py --data $DATA --width $w --epochs $EPOCHS $FLAGS --out runs/${TAG}_w$w 2>&1 | tee logs/${TAG}_w$w.log
  done
  [ -f runs/unet_w1.0/best.pt ] || python train_unet.py --data $DATA --width 1.0 --out runs/unet_w1.0 2>&1 | tee logs/unet_w1.0.log ;;
compress)
  for w in 0.75 0.5 0.25; do
    python prune.py --ckpt runs/${TAG}_w1.0/best.pt --target_width $w --out runs/${TAG}pruned_w$w/pruned_init.pt
    python train_cfm.py --data $DATA --init runs/${TAG}pruned_w$w/pruned_init.pt --width $w --epochs $FT_EPOCHS \
      --lr 1e-4 --eval_every 5 ${AUX:+--aux_weight $AUX} --out runs/${TAG}pruned_w$w 2>&1 | tee logs/${TAG}pruned_w$w.log
  done
  for w in 1.0 0.5; do
    python quantize.py --ckpt runs/${TAG}_w$w/best.pt --data $DATA --mode w8a8 --out runs/${TAG}int8_w$w/best.pt
  done ;;
eval)
  python evaluate.py --data $DATA --split test --out results/${TAG}_test.csv --k 5 \
    --ckpt runs/${TAG}_w*/best.pt runs/${TAG}pruned_w*/best.pt runs/${TAG}int8_w*/best.pt runs/unet_w*/best.pt ;;
bench)
  python benchmark.py --out results/${TAG}_bench.csv \
    --ckpt runs/${TAG}_w*/best.pt runs/${TAG}pruned_w*/best.pt runs/unet_w*/best.pt
  python benchmark.py --out results/${TAG}_bench_int8.csv --int8_cpu --no_gpu --nfe 1 \
    --ckpt runs/${TAG}_w1.0/best.pt runs/${TAG}_w0.5/best.pt ;;
analyze)
  python analyze.py --results results/${TAG}_test.csv --bench results/${TAG}_bench.csv --out figures_${TAG} ;;
ablation)
  python evaluate.py --data data/isic_t128 --split test --nfe 1 2 4 8 --k 5 --out results/ablation_test.csv \
    --ckpt runs/var*/best.pt runs/cfm_w0.5/best.pt runs/unet_w1.0/best.pt ;;
extras)
  # expects TAG=fm2 runs (names are fixed inside the scripts)
  python drift.py --data data/isic_t128            # compressed vs full from the same noise -> results/drift_*.csv
  python cpu_mem.py                                # peak CPU memory per model -> results/cpu_mem.csv
  python unet_uncertainty.py --data data/isic_t128 # U-Net entropy / flip-TTA vs FM sample spread (referral)
  python qual.py ;;                                # figures_fm2/qualitative.png
*)
  echo "usage: bash run_all.sh {prep|prep128|variants|train|compress|eval|bench|analyze|ablation|extras}"; exit 1 ;;
esac
