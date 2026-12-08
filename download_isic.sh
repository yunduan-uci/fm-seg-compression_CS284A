#!/usr/bin/env bash
# Download ISIC 2018 Task 1 (lesion segmentation) into $RAW (default: ISIC2018/).
#   bash download_isic.sh            # training images (~11.2 GB) + training masks (~27 MB)
#   bash download_isic.sh --all      # also validation/test images and masks (~2.6 GB more)
# Downloads resume if interrupted (wget -c). If a URL fails, download that file by hand from
# https://challenge.isic-archive.com/data/#2018 and put the .zip in $RAW, then re-run.
set -uo pipefail
RAW=${RAW:-ISIC2018}
BASE=https://isic-archive.s3.amazonaws.com/challenges/2018
FILES=(ISIC2018_Task1-2_Training_Input.zip ISIC2018_Task1_Training_GroundTruth.zip)
if [ "${1:-}" = "--all" ]; then
  FILES+=(ISIC2018_Task1-2_Validation_Input.zip ISIC2018_Task1_Validation_GroundTruth.zip
          ISIC2018_Task1-2_Test_Input.zip ISIC2018_Task1_Test_GroundTruth.zip)
fi
mkdir -p "$RAW"; cd "$RAW"
for f in "${FILES[@]}"; do
  if [ -d "${f%.zip}" ]; then echo "already unzipped: ${f%.zip}"; continue; fi
  echo "== $f"
  if ! wget -c -q --show-progress "$BASE/$f"; then
    echo "!! could not download $f — get it from https://challenge.isic-archive.com/data/#2018"
    continue
  fi
  if unzip -tq "$f" >/dev/null 2>&1; then
    unzip -q -o "$f" && echo "unzipped $f"
  else
    echo "!! $f looks incomplete; re-run this script to resume"
  fi
done
echo; echo "Contents of $RAW:"; ls -1 .
