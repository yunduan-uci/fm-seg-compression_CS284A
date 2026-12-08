"""Width-scalable U-Net used both as the CFM velocity network and as the
discriminative baseline. No attention layers: plain conv blocks keep the model
fast at 256x256 and easy to prune structurally."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

GN_GROUPS = 8


def timestep_freqs(dim):
    half = dim // 2
    return torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)


def timestep_embedding(t, freqs):
    """t in [0, 1], shape (B,). Sinusoidal embedding (t scaled to [0, 1000])."""
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(GN_GROUPS, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(temb_dim, cout) if temb_dim else None
        self.norm2 = nn.GroupNorm(GN_GROUPS, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        if self.temb is not None:
            h = h + self.temb(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class CondEncoder(nn.Module):
    """Separate image encoder (SegDiff/MedSegDiff-style conditioning). Produces one
    feature map per U-Net level; it does not depend on t or x_t, so at sampling time
    it runs once per image and is reused for every Euler step."""

    def __init__(self, chs, in_ch=3):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, chs[0], 3, padding=1)
        self.blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        c = chs[0]
        for i, co in enumerate(chs):
            self.blocks.append(nn.ModuleList([ResBlock(c, co, 0), ResBlock(co, co, 0)])); c = co
            self.downs.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity())

    def forward(self, img):
        h = self.stem(img)
        feats = []
        for blocks, ds in zip(self.blocks, self.downs):
            for b in blocks:
                h = b(h, None)
            feats.append(h)
            h = ds(h)
        return feats


class UNet(nn.Module):
    """
    in_ch:  input channels (CFM: 3 image + 1 noisy SDF = 4; baseline: 3)
    width:  multiplier on base_ch (1.0, 0.75, 0.5, 0.25)
    time_cond: CFM needs t; the discriminative baseline does not.
    """

    def __init__(self, in_ch=4, out_ch=1, width=1.0, base_ch=64, ch_mult=(1, 2, 4, 8),
                 num_res=2, time_cond=True, cond_encoder=False):
        super().__init__()
        def r8(c):  # keep channels divisible by the GroupNorm group count
            return max(GN_GROUPS, int(round(c / GN_GROUPS)) * GN_GROUPS)
        chs = [r8(base_ch * width * m) for m in ch_mult]
        self.config = dict(in_ch=in_ch, out_ch=out_ch, width=width, base_ch=base_ch,
                           ch_mult=tuple(ch_mult), num_res=num_res, time_cond=time_cond,
                           cond_encoder=cond_encoder)
        self.time_cond = time_cond
        temb_dim = chs[0] * 4 if time_cond else 0
        self.temb_in = chs[0]
        if time_cond:
            self.time_mlp = nn.Sequential(nn.Linear(chs[0], temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
            self.register_buffer("freqs", timestep_freqs(chs[0]), persistent=False)

        self.inc = nn.Conv2d(in_ch, chs[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.downsample = nn.ModuleList()
        c = chs[0]
        skip_chs = []
        for i, co in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(num_res):
                blocks.append(ResBlock(c, co, temb_dim)); c = co
            self.down.append(blocks)
            skip_chs.append(c)
            self.downsample.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity())
        self.mid = nn.ModuleList([ResBlock(c, c, temb_dim), ResBlock(c, c, temb_dim)])
        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        for i, co in reversed(list(enumerate(chs))):
            blocks = nn.ModuleList()
            blocks.append(ResBlock(c + skip_chs[i], co, temb_dim)); c = co
            for _ in range(num_res - 1):
                blocks.append(ResBlock(c, co, temb_dim))
            self.up.append(blocks)
            self.upconv.append(nn.Conv2d(c, c, 3, padding=1) if i > 0 else nn.Identity())
        self.out_norm = nn.GroupNorm(GN_GROUPS, c)
        self.out_conv = nn.Conv2d(c, out_ch, 3, padding=1)

        self.cond_enc = None
        if cond_encoder:
            self.cond_enc = CondEncoder(chs, in_ch=3)
            self.inj = nn.ModuleList([nn.Conv2d(co, co, 1) for co in chs])   # added to each skip
            self.inj_mid = nn.Conv2d(chs[-1], chs[-1], 1)
            for conv in list(self.inj) + [self.inj_mid]:
                nn.init.zeros_(conv.weight); nn.init.zeros_(conv.bias)

    def encode(self, img):
        """Image features for the conditioning branch (img: normalised RGB, B x 3 x H x W)."""
        return getattr(self, "cond_enc")(img)

    def forward(self, x, t=None, cond=None):
        """x: [x_t, image] (CFM) or image (baseline). cond: precomputed encode(image) features
        (optional; computed here from the image channels of x when the encoder is enabled)."""
        emb = None
        if self.time_cond:
            emb = self.time_mlp(timestep_embedding(t, self.freqs))
        cond_enc = getattr(self, "cond_enc", None)          # older checkpoints have no encoder attribute
        if cond_enc is not None and cond is None:
            cond = cond_enc(x[:, -3:])
        h = self.inc(x)
        skips = []
        for i, (blocks, ds) in enumerate(zip(self.down, self.downsample)):
            for b in blocks:
                h = b(h, emb)
            if cond is not None:
                h = h + self.inj[i](cond[i])
            skips.append(h)
            h = ds(h)
        if cond is not None:
            h = h + self.inj_mid(cond[-1])
        for b in self.mid:
            h = b(h, emb)
        for blocks, uc in zip(self.up, self.upconv):
            h = torch.cat([h, skips.pop()], dim=1)
            for b in blocks:
                h = b(h, emb)
            if not isinstance(uc, nn.Identity):
                h = uc(F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out_conv(F.silu(self.out_norm(h)))


class ActQuantModule(nn.Module):
    """Wraps a layer so the fake-quantised model pickles cleanly."""
    def __init__(self, layer, amax):
        super().__init__()
        self.layer = layer
        self.register_buffer("scale", torch.tensor(max(amax, 1e-8) / 127.0))

    def forward(self, x):
        x = torch.round(x / self.scale).clamp(-127, 127) * self.scale
        return self.layer(x)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for enc in (False, True):
        for w in (1.0, 0.75, 0.5, 0.25):
            m = UNet(width=w, cond_encoder=enc)
            y = m(torch.randn(2, 4, 64, 64), torch.rand(2))
            print(f"encoder={enc} width {w}: {n_params(m) / 1e6:.2f}M params, out {tuple(y.shape)}")
