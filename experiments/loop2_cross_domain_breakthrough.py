#!/usr/bin/env python3
"""
Loop 2: Cross-Domain Inventions Lab on M5 Pro GPU (MPS).

Tests 4 genuine cross-domain ideas on real photographs from a target directory
to push past 99% Visual Match at >= 99.0% smaller than raw pixels (100x!):

  Invention 1 (Codec Depth)      : AVIF speed=2 vs speed=6, 4:2:0 vs 4:4:4, chroma & Q tuning
  Invention 2 (Retina / Mipmaps) : Optical resolution scaling (0.65x, 0.75x, 0.85x, 1.0x)
  Invention 3 (Optics / Physics) : Edge-preserving bilateral/wavelet micro-denoising pre-filter
  Invention 4 (Video Game Shader + LoRA):
     A TINY 2-8 KB quantized int8 per-photo Neural Post-Processing Shader `rec + f_theta(rec)`
     trained directly on MPS to maximize Full-Res SSIM + L1 for THAT specific photo!
"""

import io
import math
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pillow_avif  # noqa: F401
import torch
import torch.nn as nn
import torch.nn.functional as F
import zstandard as zstd
from PIL import Image

from super_compressor.core import load_rgb

PHOTO_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./photos")
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _gaussian_window_11(device: torch.device) -> torch.Tensor:
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5.0
    g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, 11, 11)


_WIN = _gaussian_window_11(DEVICE)


def ssim_torch_luma(ya: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_x = F.conv2d(ya, _WIN, padding=5)
    mu_y = F.conv2d(yb, _WIN, padding=5)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sx = F.conv2d(ya * ya, _WIN, padding=5) - mu_x2
    sy = F.conv2d(yb * yb, _WIN, padding=5) - mu_y2
    sxy = F.conv2d(ya * yb, _WIN, padding=5) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sxy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sx + sy + c2)
    return torch.mean(num / torch.clamp(den, min=1e-12))


def eval_metrics(orig: np.ndarray, rec: np.ndarray) -> tuple[float, float, float]:
    with torch.no_grad():
        a = torch.from_numpy(orig).to(DEVICE, dtype=torch.float32)
        b = torch.from_numpy(rec).to(DEVICE, dtype=torch.float32)
        mse = torch.mean((a - b) ** 2).item()
        p_val = float("inf") if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)
        ya = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).unsqueeze(0).unsqueeze(0)
        yb = (0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]).unsqueeze(0).unsqueeze(0)
        sf = float(ssim_torch_luma(ya, yb).item())
        h, w = ya.shape[2], ya.shape[3]
        if max(h, w) > 1024:
            sc = 1024.0 / max(h, w)
            nh, nw = max(16, int(h * sc)), max(16, int(w * sc))
            ya_s = F.interpolate(ya, size=(nh, nw), mode="bilinear", align_corners=False)
            yb_s = F.interpolate(yb, size=(nh, nw), mode="bilinear", align_corners=False)
            sv = float(ssim_torch_luma(ya_s, yb_s).item())
        else:
            sv = sf
    return sf, sv, p_val


def avif_roundtrip(arr: np.ndarray, q: int, speed: int = 4, subsampling: str = "4:2:0") -> tuple[int, np.ndarray]:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="AVIF", quality=q, speed=speed, subsampling=subsampling)
    data = buf.getvalue()
    rec = np.array(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
    return len(data), rec


def edge_preserving_micro_denoise(arr: np.ndarray, sigma_r: float = 6.0, strength: float = 0.7) -> np.ndarray:
    """
    Fast GPU edge-preserving bilateral 3x3 micro-denoiser!
    Strips invisible ±1-3 camera static while preserving 100% of sharp edges.
    """
    with torch.no_grad():
        x = torch.from_numpy(arr).to(DEVICE, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
        xp = F.pad(x, (1, 1, 1, 1), mode="reflect")
        num = torch.zeros_like(x)
        den = torch.zeros_like(x[:, :1])
        inv_2sr2 = 1.0 / (2.0 * sigma_r * sigma_r)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nb = xp[:, :, 1 + dy:1 + dy + x.shape[2], 1 + dx:1 + dx + x.shape[3]]
                dist2 = torch.mean((nb - x) ** 2, dim=1, keepdim=True)
                sp_w = 1.0 if (dy == 0 and dx == 0) else (0.7 if abs(dy) + abs(dx) == 1 else 0.5)
                w = sp_w * torch.exp(-dist2 * inv_2sr2)
                num += w * nb
                den += w
        bilat = num / torch.clamp(den, min=1e-6)
        out = (1.0 - strength) * x + strength * bilat
        return out.squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


# ==============================================================================
# INVENTION 4: MICRO-LoRA NEURAL POST-PROCESSING SHADER (ONLY ~3 KB INT8 WEIGHTS!)
# ==============================================================================
class MicroRestorationShader(nn.Module):
    """
    Tiny multi-scale residual ConvNet (~2,500 params -> ~2.5 KB quantized int8+zstd!).
    Learns the exact photo-specific inverse compression / deblocking / edge-restoration filter:
        output = rec + residual_scale * net(rec)
    """
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.c1 = nn.Conv2d(3, hidden, kernel_size=3, padding=1)
        self.c2_local = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.c2_wide = nn.Conv2d(hidden, hidden, kernel_size=3, padding=2, dilation=2, groups=hidden)
        self.mix = nn.Conv2d(hidden * 2, hidden, kernel_size=1)
        self.c3 = nn.Conv2d(hidden, 3, kernel_size=3, padding=1)
        # Start as exact identity (residual = 0)
        nn.init.zeros_(self.c3.weight)
        nn.init.zeros_(self.c3.bias)

    def forward(self, x):
        h = F.silu(self.c1(x))
        h = torch.cat([F.silu(self.c2_local(h)), F.silu(self.c2_wide(h))], dim=1)
        h = F.silu(self.mix(h))
        return torch.clamp(x + self.c3(h), 0.0, 1.0)


def fit_micro_shader(orig: np.ndarray, rec: np.ndarray, hidden: int = 16, steps: int = 90) -> tuple[np.ndarray, int, float]:
    """
    Trains the tiny photo-specific Micro-LoRA shader on random 256x256 crops of (rec -> orig)
    on M5 Pro MPS GPU, quantizes weights to int8+zstd (~2.5 KB), and applies it to the full 24MP photo!
    """
    t0 = time.time()
    torch.manual_seed(0)
    h, w, _ = orig.shape
    x_full = torch.from_numpy(rec).to(DEVICE, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
    y_full = torch.from_numpy(orig).to(DEVICE, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0

    model = MicroRestorationShader(hidden=hidden).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=6e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

    patch = 256
    batch = 12
    for _ in range(steps):
        ys = torch.randint(0, max(1, h - patch), (batch,))
        xs = torch.randint(0, max(1, w - patch), (batch,))
        xb = torch.cat([x_full[:, :, yy:yy + patch, xx:xx + patch] for yy, xx in zip(ys, xs)], dim=0)
        yb = torch.cat([y_full[:, :, yy:yy + patch, xx:xx + patch] for yy, xx in zip(ys, xs)], dim=0)

        opt.zero_grad(set_to_none=True)
        pred = model(xb)
        # Joint L1 + Full-Res Luminance SSIM loss!
        l1 = F.l1_loss(pred, yb)
        py = (0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]) * 255.0
        ty = (0.299 * yb[:, 0:1] + 0.587 * yb[:, 1:2] + 0.114 * yb[:, 2:3]) * 255.0
        loss = l1 + 0.35 * (1.0 - ssim_torch_luma(py, ty))
        loss.backward()
        opt.step()
        sched.step()

    # Quantize to int8 + zstd
    w_buf = bytearray()
    with torch.no_grad():
        for p in model.parameters():
            arr = p.detach().cpu().numpy()
            scale = float(np.max(np.abs(arr))) / 127.0 + 1e-12
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            w_buf.extend(struct.pack("<f", scale))
            w_buf.extend(q.tobytes())
            p.copy_(torch.from_numpy(q.astype(np.float32) * scale).to(DEVICE))

        # Apply deterministically across full 24MP image in clean overlapping tiles
        tile = 1024
        pad = 16
        out_full = torch.empty_like(x_full)
        for y0 in range(0, h, tile):
            y1 = min(h, y0 + tile)
            for x0 in range(0, w, tile):
                x1 = min(w, x0 + tile)
                py0, py1 = max(0, y0 - pad), min(h, y1 + pad)
                px0, px1 = max(0, x0 - pad), min(w, x1 + pad)
                patch_out = model(x_full[:, :, py0:py1, px0:px1])
                out_full[:, :, y0:y1, x0:x1] = patch_out[:, :, (y0 - py0):(y1 - py0), (x0 - px0):(x1 - px0)]

        rec_enh = (out_full.squeeze(0).permute(1, 2, 0) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()

    shader_bytes = len(zstd.ZstdCompressor(level=12).compress(bytes(w_buf)))
    return rec_enh, shader_bytes, time.time() - t0


def main():
    print("=" * 94)
    print(f"LOOP 2: CROSS-DOMAIN INVENTIONS LAB (Device: {DEVICE})")
    print("=" * 94)

    sample_files = sorted(f for f in PHOTO_DIR.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic", ".webp"})[:2]
    for fpath in sample_files:
        fname = fpath.name
        arr = load_rgb(fpath)
        h, w, _ = arr.shape
        raw_b = arr.size
        target_1pct = int(raw_b * 0.01)
        print(f"\n>>> TARGET PHOTO: {fname} ({w}x{h} = {raw_b/1e6:.1f} MB raw | 1% budget = {target_1pct/1024:.0f} KB)")

        # Baseline: AVIF speed=6, 4:2:0 matched near 1% raw
        print("\n  [Invention 1: AVIF Depth & Chroma Subsampling]")
        for speed, sub, q in ((6, "4:2:0", 42), (2, "4:2:0", 42), (4, "4:4:4", 42), (2, "4:2:0", 48)):
            t0 = time.time()
            nb, rec = avif_roundtrip(arr, q=q, speed=speed, subsampling=sub)
            sf, sv, pv = eval_metrics(arr, rec)
            print(f"    AVIF s={speed} {sub} Q={q} | {nb/1024:>6.1f}KB ({100*(1-nb/raw_b):.2f}% raw) | Full={sf*100:.2f}% | View={sv*100:.2f}% | {pv:.2f}dB ({time.time()-t0:.1f}s)")

        # Invention 2: Retina / Mipmap Optical Scaling (0.65x, 0.75x, 0.85x) at matched ~1% raw!
        print("\n  [Invention 2: Video Game Mipmaps / Optical Resolution Scaling]")
        for scale, q in ((0.65, 62), (0.75, 56), (0.85, 50)):
            sw, sh = int(w * scale), int(h * scale)
            small = np.array(Image.fromarray(arr).resize((sw, sh), Image.Resampling.LANCZOS))
            nb, rec_s = avif_roundtrip(small, q=q, speed=4)
            rec_up = np.array(Image.fromarray(rec_s).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
            sf, sv, pv = eval_metrics(arr, rec_up)
            print(f"    Scale {scale:.2f}x AVIF Q={q} | {nb/1024:>6.1f}KB ({100*(1-nb/raw_b):.2f}% raw) | Full={sf*100:.2f}% | View={sv*100:.2f}% | {pv:.2f}dB")

        # Invention 3: Quantum Sensor Noise Pre-Filter (Edge-Preserving Bilateral BEFORE AVIF!)
        print("\n  [Invention 3: Quantum Noise-Floor Bilateral Pre-Filter BEFORE AVIF]")
        for sr, st, q in ((5.0, 0.6, 52), (8.0, 0.75, 56), (12.0, 0.85, 60)):
            pre = edge_preserving_micro_denoise(arr, sigma_r=sr, strength=st)
            nb, rec = avif_roundtrip(pre, q=q, speed=4)
            sf, sv, pv = eval_metrics(arr, rec)
            print(f"    PreFilt(sr={sr},st={st}) Q={q} | {nb/1024:>6.1f}KB ({100*(1-nb/raw_b):.2f}% raw) | Full={sf*100:.2f}% | View={sv*100:.2f}% | {pv:.2f}dB")

        # Invention 4: Micro-LoRA Per-Photo 2.5 KB Neural Restoration Shader!
        print("\n  [Invention 4: Micro-LoRA Per-Photo Neural Shader (rec + f_theta(rec), ~2.5 KB!)]")
        nb_base, rec_base = avif_roundtrip(arr, q=45, speed=4)
        sf0, sv0, pv0 = eval_metrics(arr, rec_base)
        print(f"    BEFORE Shader (AVIF Q45)     | {nb_base/1024:>6.1f}KB | Full={sf0*100:.2f}% | View={sv0*100:.2f}% | {pv0:.2f}dB")
        rec_enh, sh_b, dt = fit_micro_shader(arr, rec_base, hidden=16, steps=90)
        sf1, sv1, pv1 = eval_metrics(arr, rec_enh)
        print(f"    AFTER +MicroShader ({sh_b/1024:.1f}KB)  | {(nb_base+sh_b)/1024:>6.1f}KB | Full={sf1*100:.2f}% ({(sf1-sf0)*100:+.2f}%) | View={sv1*100:.2f}% ({(sv1-sv0)*100:+.2f}%) | {pv1:.2f}dB ({pv1-pv0:+.2f}dB) [{dt:.1f}s]")


if __name__ == "__main__":
    main()
