"""Shared pieces: dataset, CFM loss, Euler sampler, EMA, metrics, checkpoint I/O."""
import copy, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt as edt, binary_erosion

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------- data
class SegData(torch.utils.data.Dataset):
    """Loads one split .npz. Returns image (3,H,W) normalised, sdf (1,H,W) in [-1,1], mask (1,H,W)."""

    def __init__(self, path, augment=False):
        d = np.load(path)
        self.images = torch.from_numpy(d["images"]).permute(0, 3, 1, 2).contiguous()  # uint8
        self.sdf = torch.from_numpy(d["sdf"].astype(np.float32))[:, None]
        self.masks = torch.from_numpy(d["masks"])[:, None]
        self.trunc = float(d["trunc"]) if "trunc" in d else 32.0   # SDF truncation (px)
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = self.images[i].float() / 255.0
        img = (img - MEAN[0]) / STD[0]
        sdf, m = self.sdf[i], self.masks[i].float()
        if self.augment:
            if torch.rand(1) < 0.5:
                img, sdf, m = img.flip(-1), sdf.flip(-1), m.flip(-1)
            if torch.rand(1) < 0.5:
                img, sdf, m = img.flip(-2), sdf.flip(-2), m.flip(-2)
            k = int(torch.randint(0, 4, (1,)))
            if k:
                img, sdf, m = (torch.rot90(v, k, (-2, -1)) for v in (img, sdf, m))
        return img, sdf, m


# ----------------------------------------------------------------- flow matching
def cfm_loss(model, img, x1, mask=None, aux_weight=0.0, trunc=32.0):
    """Linear (rectified-flow) path x_t = (1-t) x0 + t x1, target velocity x1 - x0.
    Optional auxiliary endpoint loss: the one-step endpoint estimate
    x1_hat = x_t + (1 - t) v is turned into a mask (SDF > 0) and supervised with
    BCE + soft Dice, i.e. the same signal the discriminative U-Net gets."""
    b = x1.shape[0]
    x0 = torch.randn_like(x1)
    t = torch.rand(b, device=x1.device)
    tt = t.view(b, 1, 1, 1)
    xt = (1 - tt) * x0 + tt * x1
    v = model(torch.cat([xt, img], 1), t).float()
    loss = F.mse_loss(v, (x1 - x0).float())
    if aux_weight > 0 and mask is not None:
        x1_hat = xt.float() + (1 - tt) * v
        logits = x1_hat * (trunc / 2.0)          # SDF unit -> ~1 logit per 2 px from the boundary
        p = torch.sigmoid(logits)
        inter = (p * mask).sum((1, 2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + mask.sum((1, 2, 3)) + 1)
        loss = loss + aux_weight * (F.binary_cross_entropy_with_logits(logits, mask) + dice.mean())
    return loss


@torch.no_grad()
def euler_sample(model, img, nfe, k=1, generator=None):
    """Integrate dx/dt = v(x, t) from t=0 (noise) to t=1 with `nfe` Euler steps.
    Returns SDF samples of shape (k, B, 1, H, W). The k samples are run as one batch."""
    b, _, h, w = img.shape
    imgk = img.repeat(k, 1, 1, 1)
    cond = None
    if getattr(model, "cond_enc", None) is not None:      # image features: once per image, reused every step
        cond = [f.repeat(k, 1, 1, 1) for f in model.encode(img)]
    x = torch.randn(k * b, 1, h, w, device=img.device, generator=generator)
    dt = 1.0 / nfe
    for i in range(nfe):
        t = torch.full((k * b,), i * dt, device=img.device)
        xin = torch.cat([x, imgk], 1)
        v = model(xin, t, cond) if cond is not None else model(xin, t)
        x = x + dt * v.float()
    return x.view(k, b, 1, h, w)


class EMA:
    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        for pe, pm in zip(self.model.parameters(), model.parameters()):
            pe.mul_(self.decay).add_(pm.detach(), alpha=1 - self.decay)
        for be, bm in zip(self.model.buffers(), model.buffers()):
            be.copy_(bm)


# ----------------------------------------------------------------- checkpoints
def save_model(model, path, extra=None):
    """Saves the whole module (needed for pruned models whose shapes differ from the config)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model, "extra": extra or {}}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    return ck["model"].to(device).eval(), ck.get("extra", {})


# ----------------------------------------------------------------- metrics
def _boundary(m):
    return m & ~binary_erosion(m, iterations=1, border_value=0)


def seg_metrics(pred, gt, nsd_tol=2.0):
    """pred, gt: bool numpy HxW. Returns dict of Dice, IoU, HD95 (px), NSD@tol, area ratio."""
    inter = np.logical_and(pred, gt).sum()
    ps, gs = pred.sum(), gt.sum()
    dice = 2 * inter / (ps + gs) if ps + gs > 0 else 1.0
    iou = inter / (ps + gs - inter) if ps + gs - inter > 0 else 1.0
    diag = math.hypot(*gt.shape)
    if ps == 0 or gs == 0:
        hd95, nsd = (0.0, 1.0) if ps == gs else (diag, 0.0)
    else:
        bp, bg = _boundary(pred), _boundary(gt)
        d_to_g = edt(~bg)[bp]          # pred-boundary -> gt-boundary distances
        d_to_p = edt(~bp)[bg]
        hd95 = max(np.percentile(d_to_g, 95), np.percentile(d_to_p, 95))
        nsd = ((d_to_g <= nsd_tol).sum() + (d_to_p <= nsd_tol).sum()) / (len(d_to_g) + len(d_to_p))
    return dict(dice=float(dice), iou=float(iou), hd95=float(hd95), nsd=float(nsd),
                area_ratio=float(ps / gs) if gs > 0 else float("nan"),
                gt_area_frac=float(gs / gt.size))


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __str__(self):
        s = int(time.time() - self.t0)
        return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s"
