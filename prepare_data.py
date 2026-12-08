"""Prepare ISIC 2018 Task 1 (or Kvasir-SEG) for flow-matching segmentation.

Resizes images and masks, computes a truncated signed distance function (SDF)
for every mask, and writes one .npz file per split.

ISIC 2018 example (official folders from challenge.isic-archive.com/data):
  python prepare_data.py --out data/isic \
      --train_img ISIC2018_Task1-2_Training_Input --train_mask ISIC2018_Task1_Training_GroundTruth \
      --val_img   ISIC2018_Task1-2_Validation_Input --val_mask ISIC2018_Task1_Validation_GroundTruth \
      --test_img  ISIC2018_Task1-2_Test_Input --test_mask ISIC2018_Task1_Test_GroundTruth

If you only have the labelled training folder (or for Kvasir-SEG), omit val/test
and a fixed random 80/10/10 split is made:
  python prepare_data.py --out data/kvasir --train_img Kvasir-SEG/images --train_mask Kvasir-SEG/masks
"""
import argparse, os, glob
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt as edt

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def list_pairs(img_dir, mask_dir):
    imgs = sorted(f for f in glob.glob(os.path.join(img_dir, "*")) if f.lower().endswith(IMG_EXT))
    masks = {}
    for f in glob.glob(os.path.join(mask_dir, "*")):
        if not f.lower().endswith(IMG_EXT):
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        stem = stem.replace("_segmentation", "")        # ISIC naming
        masks[stem] = f
    pairs = []
    for f in imgs:
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem in masks:
            pairs.append((f, masks[stem]))
    if not pairs:
        raise SystemExit(f"No image/mask pairs found in {img_dir} / {mask_dir}")
    print(f"{img_dir}: {len(pairs)} pairs ({len(imgs) - len(pairs)} images without mask skipped)")
    return pairs


def mask_to_sdf(mask, trunc):
    """mask: bool HxW. Positive inside, negative outside, clipped to [-1, 1]."""
    if mask.all():
        return np.ones(mask.shape, np.float32)
    if not mask.any():
        return -np.ones(mask.shape, np.float32)
    d = edt(mask) - edt(~mask)
    return np.clip(d / trunc, -1.0, 1.0).astype(np.float32)


def load_split(pairs, size, trunc):
    n = len(pairs)
    X = np.zeros((n, size, size, 3), np.uint8)
    M = np.zeros((n, size, size), np.uint8)
    S = np.zeros((n, size, size), np.float16)
    names = []
    for i, (fi, fm) in enumerate(pairs):
        img = Image.open(fi).convert("RGB").resize((size, size), Image.BILINEAR)
        m = Image.open(fm).convert("L").resize((size, size), Image.NEAREST)
        m = np.array(m) > 127
        X[i] = np.array(img)
        M[i] = m
        S[i] = mask_to_sdf(m, trunc)
        names.append(os.path.basename(fi))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n}")
    return X, M, S, np.array(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_img", required=True)
    ap.add_argument("--train_mask", required=True)
    ap.add_argument("--val_img"); ap.add_argument("--val_mask")
    ap.add_argument("--test_img"); ap.add_argument("--test_mask")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--trunc", type=float, default=None,
                    help="SDF truncation distance in pixels (default: size/8; try size/2 for large lesions)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    trunc = a.trunc or a.size / 8
    os.makedirs(a.out, exist_ok=True)

    train = list_pairs(a.train_img, a.train_mask)
    if a.val_img and a.test_img:
        splits = {"train": train,
                  "val": list_pairs(a.val_img, a.val_mask),
                  "test": list_pairs(a.test_img, a.test_mask)}
    else:
        rng = np.random.RandomState(a.seed)
        idx = rng.permutation(len(train))
        n_tr, n_va = int(0.8 * len(train)), int(0.1 * len(train))
        splits = {"train": [train[i] for i in idx[:n_tr]],
                  "val": [train[i] for i in idx[n_tr:n_tr + n_va]],
                  "test": [train[i] for i in idx[n_tr + n_va:]]}
        print("Using a fixed random 80/10/10 split of the labelled images")

    for name, pairs in splits.items():
        print(f"[{name}] {len(pairs)} images")
        X, M, S, names = load_split(pairs, a.size, trunc)
        np.savez(os.path.join(a.out, f"{name}.npz"), images=X, masks=M, sdf=S, names=names, trunc=trunc)
        area = M.reshape(len(M), -1).mean(1)
        print(f"  lesion area fraction: median {np.median(area):.3f}, "
              f"quartiles {np.percentile(area, 25):.3f} / {np.percentile(area, 75):.3f}")
    print("done ->", a.out)


if __name__ == "__main__":
    main()
