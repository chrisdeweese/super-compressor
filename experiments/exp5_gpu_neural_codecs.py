#!/usr/bin/env python3
"""
Experiment 5: GPU-Accelerated Neural Compression Lab (PyTorch on Apple M5 Pro).

Tests 3 frontier paradigms head-to-head on real Apple photographs (256x256 RGB = 196,608 raw bytes):
  5A. High-Iteration 2D Gaussian Splatting ("GaussianImage") vs. WebP & JPEG
  5B. SIREN Implicit Neural Representation ("COIN" — storing a real photo as quantized NN weights!)
  5C. Learned Causal Neural Lossless Entropy Model (DeepMind "Language Modeling Is Compression" style!)
      - Trained WITHOUT Dictionary vs. WITH Dictionary (Catalina Light -> Catalina Dark)
      - Tests whether a neural probability model beats WebP-Lossless bit-for-bit!
"""

import io
import math
import struct
import time
from pathlib import Path

import numpy as np
import pillow_heif
import torch
import torch.nn as nn
import torch.nn.functional as F
import zstandard as zstd
from PIL import Image
from scipy import ndimage

pillow_heif.register_heif_opener()

SAMPLE_DIR = Path(__file__).parent / "sample_photos"
OUT_DIR = Path(__file__).parent / "exp5_outputs"
OUT_DIR.mkdir(exist_ok=True)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        try:
            # Verify MPS actually allocates inside sandbox
            x = torch.ones(4, device="mps")
            _ = (x + 1).cpu()
            return torch.device("mps")
        except Exception as e:
            print(f"[Note] MPS detected but unavailable in sandbox ({e}); falling back to CPU.")
    return torch.device("cpu")


def load_rgb(path: Path, size=(256, 256)) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)


def encode_pil(arr: np.ndarray, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def decode_pil(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)


def ssim_lum(a: np.ndarray, b: np.ndarray) -> float:
    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = ndimage.uniform_filter(ya, 7), ndimage.uniform_filter(yb, 7)
    sa = ndimage.uniform_filter(ya * ya, 7) - ma * ma
    sb = ndimage.uniform_filter(yb * yb, 7) - mb * mb
    sab = ndimage.uniform_filter(ya * yb, 7) - ma * mb
    return float(np.mean(((2 * ma * mb + c1) * (2 * sab + c2)) / np.maximum((ma * ma + mb * mb + c1) * (sa + sb + c2), 1e-12)))


def match_budget(img: np.ndarray, fmt: str, target_bytes: int) -> tuple[int, np.ndarray]:
    lo, hi = 1, 95
    best_b, best_im = None, None
    for _ in range(9):
        mid = (lo + hi) // 2
        d = encode_pil(img, fmt, quality=mid)
        if best_b is None or abs(len(d) - target_bytes) < abs(best_b - target_bytes):
            best_b, best_im = len(d), decode_pil(d)
        if len(d) > target_bytes:
            hi = mid - 1
        else:
            lo = mid + 1
    return best_b, best_im


def zstd_bytes(data: bytes) -> int:
    return len(zstd.ZstdCompressor(level=9).compress(data))


# ==============================================================================
# TEST 5A: GPU-ACCELERATED 2D GAUSSIAN SPLATTING (256x256, 700 steps)
# ==============================================================================
def run_gaussian_splatting_torch(img: np.ndarray, k: int, steps: int, device: torch.device):
    t0 = time.time()
    torch.manual_seed(42)
    h, w, _ = img.shape
    target = torch.from_numpy(img.astype(np.float32) / 255.0).to(device)
    bg = target.mean(dim=(0, 1), keepdim=True)
    tgt_centered = (target - bg).reshape(-1, 3)  # (N, 3)

    ys = torch.linspace(0.0, 1.0, h, device=device)
    xs = torch.linspace(0.0, 1.0, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gx_f = gx.reshape(-1, 1)  # (N, 1)
    gy_f = gy.reshape(-1, 1)

    # Edge-weighted random init
    grad_mag = np.hypot(ndimage.sobel(img.mean(axis=2), 0), ndimage.sobel(img.mean(axis=2), 1))
    probs = (grad_mag + 10.0).ravel()
    probs /= probs.sum()
    rng = np.random.default_rng(42)
    chosen = rng.choice(h * w, size=k, replace=True, p=probs)
    cy, cx = np.unravel_index(chosen, (h, w))

    init_s = max(0.012, 0.55 / math.sqrt(k))
    mx = nn.Parameter(torch.tensor(cx / (w - 1), dtype=torch.float32, device=device))
    my = nn.Parameter(torch.tensor(cy / (h - 1), dtype=torch.float32, device=device))
    lsx = nn.Parameter(torch.full((k,), math.log(init_s), dtype=torch.float32, device=device))
    lsy = nn.Parameter(torch.full((k,), math.log(init_s), dtype=torch.float32, device=device))
    theta = nn.Parameter(torch.rand(k, device=device) * math.pi)
    col = nn.Parameter((target[cy, cx] - bg.squeeze(0)) * 0.4)

    opt = torch.optim.Adam([
        {"params": [mx, my], "lr": 0.012},
        {"params": [lsx, lsy, theta], "lr": 0.035},
        {"params": [col], "lr": 0.035},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.002)

    # Chunk over K if large to keep peak VRAM small & cache-friendly
    chunk = 256
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            lsx.clamp_(-5.2, -0.3)
            lsy.clamp_(-5.2, -0.3)
        pred = torch.zeros_like(tgt_centered)
        for s in range(0, k, chunk):
            e = min(k, s + chunk)
            dx = gx_f - mx[s:e].unsqueeze(0)
            dy = gy_f - my[s:e].unsqueeze(0)
            ct = torch.cos(theta[s:e]).unsqueeze(0)
            st = torch.sin(theta[s:e]).unsqueeze(0)
            un = (dx * ct + dy * st) * torch.exp(-lsx[s:e]).unsqueeze(0)
            vn = (-dx * st + dy * ct) * torch.exp(-lsy[s:e]).unsqueeze(0)
            G = torch.exp(-torch.clamp(0.5 * (un * un + vn * vn), max=18.0))
            pred = pred + G @ col[s:e]
        loss = F.mse_loss(pred, tgt_centered)
        loss.backward()
        opt.step()
        sched.step()

    # Quantize to 8 bytes/splat + zstd and decode deterministically
    with torch.no_grad():
        q_mx = torch.clamp((mx.cpu() * 255.0).round(), 0, 255).to(torch.uint8).numpy()
        q_my = torch.clamp((my.cpu() * 255.0).round(), 0, 255).to(torch.uint8).numpy()
        q_lsx = torch.clamp(((lsx.cpu() + 5.2) / 4.9 * 255.0).round(), 0, 255).to(torch.uint8).numpy()
        q_lsy = torch.clamp(((lsy.cpu() + 5.2) / 4.9 * 255.0).round(), 0, 255).to(torch.uint8).numpy()
        q_th = torch.clamp((((theta.cpu() % math.pi) / math.pi) * 255.0).round(), 0, 255).to(torch.uint8).numpy()
        q_col = torch.clamp(((col.cpu() + 1.0) * 127.5).round(), 0, 255).to(torch.uint8).numpy()
        q_bg = torch.clamp((bg.cpu().reshape(3) * 255.0).round(), 0, 255).to(torch.uint8).numpy()

        raw_stream = (
            struct.pack("<HHH", h, w, k)
            + q_bg.tobytes()
            + q_mx.tobytes() + q_my.tobytes()
            + q_lsx.tobytes() + q_lsy.tobytes()
            + q_th.tobytes() + q_col.tobytes()
        )
        nbytes = zstd_bytes(raw_stream)

        # Decode quantized parameters on device
        d_mx = torch.from_numpy(q_mx.astype(np.float32) / 255.0).to(device)
        d_my = torch.from_numpy(q_my.astype(np.float32) / 255.0).to(device)
        d_lsx = torch.from_numpy((q_lsx.astype(np.float32) / 255.0) * 4.9 - 5.2).to(device)
        d_lsy = torch.from_numpy((q_lsy.astype(np.float32) / 255.0) * 4.9 - 5.2).to(device)
        d_th = torch.from_numpy((q_th.astype(np.float32) / 255.0) * math.pi).to(device)
        d_col = torch.from_numpy((q_col.astype(np.float32) / 127.5) - 1.0).to(device)
        d_bg = torch.from_numpy(q_bg.astype(np.float32) / 255.0).to(device)

        pred = torch.zeros_like(tgt_centered)
        for s in range(0, k, chunk):
            e = min(k, s + chunk)
            dx = gx_f - d_mx[s:e].unsqueeze(0)
            dy = gy_f - d_my[s:e].unsqueeze(0)
            ct = torch.cos(d_th[s:e]).unsqueeze(0)
            st = torch.sin(d_th[s:e]).unsqueeze(0)
            un = (dx * ct + dy * st) * torch.exp(-d_lsx[s:e]).unsqueeze(0)
            vn = (-dx * st + dy * ct) * torch.exp(-d_lsy[s:e]).unsqueeze(0)
            G = torch.exp(-torch.clamp(0.5 * (un * un + vn * vn), max=18.0))
            pred = pred + G @ d_col[s:e]
        rec = torch.clamp(((pred.reshape(h, w, 3) + d_bg) * 255.0).round(), 0, 255).to(torch.uint8).cpu().numpy()

    return rec, nbytes, time.time() - t0


# ==============================================================================
# TEST 5B: SIREN IMPLICIT NEURAL REPRESENTATION (COIN — IMAGE AS TINY NN WEIGHTS)
# ==============================================================================
class SirenLayer(nn.Module):
    def __init__(self, in_f, out_f, w0=30.0, is_first=False):
        super().__init__()
        self.w0 = w0
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            bound = 1.0 / in_f if is_first else math.sqrt(6.0 / in_f) / w0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))


class SirenINR(nn.Module):
    def __init__(self, width=48, hidden_layers=3, w0=30.0):
        super().__init__()
        layers = [SirenLayer(2, width, w0=w0, is_first=True)]
        for _ in range(hidden_layers - 1):
            layers.append(SirenLayer(width, width, w0=1.0, is_first=False))
        self.net = nn.Sequential(*layers)
        self.final = nn.Linear(width, 3)
        with torch.no_grad():
            bound = math.sqrt(6.0 / width)
            self.final.weight.uniform_(-bound, bound)

    def forward(self, coords):
        return self.final(self.net(coords))


def fit_siren_inr(img: np.ndarray, width: int, hidden_layers: int, steps: int, device: torch.device):
    t0 = time.time()
    torch.manual_seed(42)
    h, w, _ = img.shape
    ys = torch.linspace(-1.0, 1.0, h, device=device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (N, 2)
    target = torch.from_numpy((img.astype(np.float32) / 127.5) - 1.0).reshape(-1, 3).to(device)

    model = SirenINR(width=width, hidden_layers=hidden_layers, w0=30.0).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = model(coords)
        loss = F.mse_loss(out, target)
        loss.backward()
        opt.step()
        sched.step()

    # Quantize every parameter tensor to per-tensor symmetric int8 + float32 scale -> zstd!
    buf = bytearray()
    with torch.no_grad():
        for p in model.parameters():
            arr = p.detach().cpu().numpy()
            scale = float(np.max(np.abs(arr))) / 127.0 + 1e-12
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            buf.extend(struct.pack("<f", scale))
            buf.extend(q.tobytes())
            # Dequantize back into model for exact decoded output!
            p.copy_(torch.from_numpy(q.astype(np.float32) * scale).to(device))

        rec_f = model(coords).reshape(h, w, 3)
        rec = torch.clamp(((rec_f + 1.0) * 127.5).round(), 0, 255).to(torch.uint8).cpu().numpy()

    nbytes = zstd_bytes(bytes(buf))
    nparams = sum(p.numel() for p in model.parameters())
    return rec, nbytes, nparams, time.time() - t0


# ==============================================================================
# TEST 5C: LEARNED CAUSAL NEURAL LOSSLESS ENTROPY MODEL (DeepMind Style!)
# ==============================================================================
def extract_causal_features(img: np.ndarray, dict_img: np.ndarray | None):
    """
    Build strictly causal features for every pixel (y, x) predicting channel c:
      - Causal 3x3 neighborhood pixels in all 3 channels (left, up, ul, ur, left2, up2) = 18 features
      - If dict_img is provided: dictionary pixel at (y, x) + causal dict deltas = +12 features
    Uses SubtractGreen reversible transform so channels are decorrelated.
    """
    # Reversible SubtractGreen transform (exact mod-256 invertible!)
    def rct(im):
        r, g, b = im[..., 0].astype(np.int16), im[..., 1].astype(np.int16), im[..., 2].astype(np.int16)
        out = np.empty_like(im, dtype=np.float32)
        out[..., 0] = g
        out[..., 1] = ((r - g + 128) & 0xFF)
        out[..., 2] = ((b - g + 128) & 0xFF)
        return out

    t = rct(img)
    h, w, _ = t.shape

    def shift_img(arr, dy, dx):
        out = np.full_like(arr, 128.0)
        y_src = slice(max(0, -dy), min(h, h - dy))
        x_src = slice(max(0, -dx), min(w, w - dx))
        y_dst = slice(max(0, dy), min(h, h + dy))
        x_dst = slice(max(0, dx), min(w, w + dx))
        out[y_dst, x_dst] = arr[y_src, x_src]
        return out

    # Strictly causal offsets (dy < 0 or (dy == 0 and dx < 0))
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0), (1, 2), (2, 1)]
    feats = [shift_img(t, dy, dx) / 255.0 for dy, dx in offsets]  # 8 * 3 = 24 features

    if dict_img is not None:
        dt = rct(dict_img)
        # Dictionary pixel at current position AND local causal dictionary neighbors!
        feats.append(dt / 255.0)
        feats.append((dt - shift_img(dt, 0, 1)) / 255.0)
        feats.append((dt - shift_img(dt, 1, 0)) / 255.0)
        feats.append((shift_img(t, 0, 1) - shift_img(dt, 0, 1)) / 255.0)
        feats.append((shift_img(t, 1, 0) - shift_img(dt, 1, 0)) / 255.0)

    X = np.concatenate(feats, axis=-1).reshape(-1, len(feats) * 3).astype(np.float32)
    Y = t.reshape(-1, 3).astype(np.float32)
    return X, Y


class CausalEntropyNet(nn.Module):
    """Predicts per-channel Laplace (delta_over_MED, scale) from strictly causal context (+ optional dictionary)."""
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),  # 3 residual deltas + 3 log_scales
        )

    def forward(self, x):
        out = self.net(x)
        delta = out[:, :3] * 16.0
        b = F.softplus(out[:, 3:]) + 0.35
        return delta, b


def train_and_eval_neural_lossless(img: np.ndarray, dict_img: np.ndarray | None, device: torch.device, epochs: int = 35):
    """
    Train causal residual neural entropy model using EXACT discrete Laplace negative log-likelihood
    over MED residuals (exact lossless arithmetic coding bits!) and evaluate BOTH raw NLL bytes & weight bytes.
    """
    t0 = time.time()
    torch.manual_seed(0)
    X_np, Y_np = extract_causal_features(img, dict_img)
    left, up, ul = X_np[:, 0:3] * 255.0, X_np[:, 3:6] * 255.0, X_np[:, 6:9] * 255.0
    mn, mx = np.minimum(left, up), np.maximum(left, up)
    med = np.where(ul >= mx, mn, np.where(ul <= mn, mx, left + up - ul))
    res_np = ((Y_np - med + 128.0) % 256.0) - 128.0

    X = torch.from_numpy(X_np).to(device)
    R = torch.from_numpy(res_np.astype(np.float32)).to(device)
    n = X.shape[0]

    model = CausalEntropyNet(X.shape[1], hidden=64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-4)

    batch = 4096
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            opt.zero_grad(set_to_none=True)
            delta, b = model(X[idx])
            d = torch.abs(R[idx] - delta)
            hi, lo = d + 0.5, d - 0.5
            p_pos = 0.5 * (torch.exp(-torch.clamp(lo, min=0.0) / b) - torch.exp(-hi / b))
            p_zero = 1.0 - 0.5 * torch.exp(-hi / b) - 0.5 * torch.exp(torch.clamp(lo, max=0.0) / b)
            p = torch.where(lo >= 0.0, p_pos, p_zero)
            p_safe = 0.999 * torch.clamp(p, min=1e-7) + 0.001 / 256.0
            nll_bits = -torch.log2(p_safe).mean()
            nll_bits.backward()
            opt.step()
        sched.step()

    w_buf = bytearray()
    with torch.no_grad():
        for param in model.parameters():
            arr = param.detach().cpu().numpy()
            scale = float(np.max(np.abs(arr))) / 127.0 + 1e-12
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            w_buf.extend(struct.pack("<f", scale))
            w_buf.extend(q.tobytes())
            param.copy_(torch.from_numpy(q.astype(np.float32) * scale).to(device))

        total_bits = 0.0
        for s in range(0, n, batch):
            delta, b = model(X[s:s + batch])
            d = torch.abs(R[s:s + batch] - delta)
            hi, lo = d + 0.5, d - 0.5
            p_pos = 0.5 * (torch.exp(-torch.clamp(lo, min=0.0) / b) - torch.exp(-hi / b))
            p_zero = 1.0 - 0.5 * torch.exp(-hi / b) - 0.5 * torch.exp(torch.clamp(lo, max=0.0) / b)
            p = torch.where(lo >= 0.0, p_pos, p_zero)
            p_safe = 0.999 * torch.clamp(p, min=1e-7) + 0.001 / 256.0
            total_bits += float(-torch.log2(p_safe).sum().cpu())

    raw_code_bytes = total_bits / 8.0
    weight_bytes = zstd_bytes(bytes(w_buf))
    return raw_code_bytes, weight_bytes, time.time() - t0


def main():
    device = get_device()
    print("=" * 90)
    print(f"EXPERIMENT 5: GPU NEURAL COMPRESSION LAB (Device: {device})")
    print("=" * 90)

    cat_light = load_rgb(SAMPLE_DIR / "Catalina Light.heic", size=(160, 160))
    cat_dark = load_rgb(SAMPLE_DIR / "Catalina Dark.heic", size=(160, 160))
    raw_b = cat_light.size  # 76,800 bytes
    webp_ll_light = len(encode_pil(cat_light, "WEBP", lossless=True, quality=75, method=4))
    webp_ll_dark = len(encode_pil(cat_dark, "WEBP", lossless=True, quality=75, method=4))
    png_ll_dark = len(encode_pil(cat_dark, "PNG", optimize=True))

    print(f"Target resolution: 160x160 RGB = {raw_b:,} raw bytes")
    print(f"Catalina Light WebP-LL: {webp_ll_light:,} B | Catalina Dark WebP-LL: {webp_ll_dark:,} B | PNG-LL: {png_ll_dark:,} B")
    print()

    # ------------------------------------------------------------------
    # 5A. 2D GAUSSIAN SPLATTING
    # ------------------------------------------------------------------
    print("--- TEST 5A: 2D GAUSSIAN SPLATTING (450 Adam steps, 160x160) vs WebP/JPEG ---")
    print(f"  {'Method':<30} | {'Bytes':>8} | {'Red%':>6} | {'PSNR':>7} | {'SSIM':>6} | {'Time':>5}")
    print("  " + "-" * 74)
    splat_strip = [cat_light]
    for k in (96, 300, 650):
        rec, nb, dt = run_gaussian_splatting_torch(cat_light, k=k, steps=450, device=device)
        print(f"  2D Gaussians (K={k:<4})         | {nb:>7,}B | {100*(1-nb/raw_b):>5.1f}% | {psnr(cat_light, rec):>5.1f}dB | {ssim_lum(cat_light, rec):>6.3f} | {dt:>4.1f}s")
        wp_b, wp_im = match_budget(cat_light, "WEBP", nb)
        jp_b, jp_im = match_budget(cat_light, "JPEG", nb)
        print(f"    vs WebP lossy (matched)      | {wp_b:>7,}B | {100*(1-wp_b/raw_b):>5.1f}% | {psnr(cat_light, wp_im):>5.1f}dB | {ssim_lum(cat_light, wp_im):>6.3f} |")
        print(f"    vs JPEG lossy (matched)      | {jp_b:>7,}B | {100*(1-jp_b/raw_b):>5.1f}% | {psnr(cat_light, jp_im):>5.1f}dB | {ssim_lum(cat_light, jp_im):>6.3f} |")
        if k == 650:
            splat_strip.extend([rec, wp_im, jp_im])
    print()

    # ------------------------------------------------------------------
    # 5B. SIREN IMPLICIT NEURAL REPRESENTATION (COIN)
    # ------------------------------------------------------------------
    print("--- TEST 5B: SIREN IMPLICIT NEURAL REPRESENTATION (Image Stored as Quantized NN Weights!) ---")
    print(f"  {'SIREN Architecture':<30} | {'Bytes':>8} | {'Red%':>6} | {'PSNR':>7} | {'SSIM':>6} | {'Time':>5}")
    print("  " + "-" * 74)
    siren_best = None
    for width, layers, steps in ((20, 3, 500), (40, 3, 600), (64, 4, 700)):
        rec, nb, nparams, dt = fit_siren_inr(cat_light, width=width, hidden_layers=layers, steps=steps, device=device)
        print(f"  SIREN w={width},L={layers} ({nparams:,}p)   | {nb:>7,}B | {100*(1-nb/raw_b):>5.1f}% | {psnr(cat_light, rec):>5.1f}dB | {ssim_lum(cat_light, rec):>6.3f} | {dt:>4.1f}s")
        wp_b, wp_im = match_budget(cat_light, "WEBP", nb)
        print(f"    vs WebP lossy (matched)      | {wp_b:>7,}B | {100*(1-wp_b/raw_b):>5.1f}% | {psnr(cat_light, wp_im):>5.1f}dB | {ssim_lum(cat_light, wp_im):>6.3f} |")
        if width == 64:
            siren_best = rec

    # Save visual comparison: Original | 2D Splats K=650 | SIREN w=64 | WebP matched
    strip = np.concatenate([cat_light, splat_strip[1], siren_best, splat_strip[2]], axis=1)
    Image.fromarray(strip).save(OUT_DIR / "compare_Orig_Splats_SIREN_WebP.png")
    print()

    # ------------------------------------------------------------------
    # 5C. LEARNED CAUSAL NEURAL LOSSLESS ENTROPY MODEL (Catalina Light -> Dark)
    # ------------------------------------------------------------------
    print("--- TEST 5C: LEARNED CAUSAL NEURAL LOSSLESS COMPRESSOR (Catalina Dark, 160x160) ---")
    raw_nd, w_nd, t_nd = train_and_eval_neural_lossless(cat_dark, dict_img=None, device=device, epochs=25)
    raw_wd, w_wd, t_wd = train_and_eval_neural_lossless(cat_dark, dict_img=cat_light, device=device, epochs=25)

    print(f"  Standalone PNG-Lossless              : {png_ll_dark:>7,} B ({100*(1-png_ll_dark/raw_b):.2f}% red)")
    print(f"  Standalone WebP-Lossless             : {webp_ll_dark:>7,} B ({100*(1-webp_ll_dark/raw_b):.2f}% red)")
    print(f"  Neural Causal Entropy (NO Dict)      : {raw_nd:>7,.0f} B raw ({100*(1-raw_nd/raw_b):.2f}% red) | +{w_nd:,}B weights = {raw_nd+w_nd:,.0f} B ({t_nd:.1f}s)")
    print(f"  Neural Causal Entropy (+CatalinaLit) : {raw_wd:>7,.0f} B raw ({100*(1-raw_wd/raw_b):.2f}% red) | +{w_wd:,}B weights = {raw_wd+w_wd:,.0f} B ({t_wd:.1f}s)")
    dict_saving = 100.0 * (1.0 - raw_wd / raw_nd)
    vs_webp = 100.0 * (1.0 - raw_wd / webp_ll_dark)
    print(f"  --> Dictionary gain (Neural +Dict vs NoDict): {dict_saving:+.2f}% fewer bits!")
    print(f"  --> Neural (+Dict, amortized weights) vs WebP-LL: {vs_webp:+.2f}%!")
    print(f"\nSaved visual comparison (Orig | 2D Splats | SIREN | WebP) to: {OUT_DIR / 'compare_Orig_Splats_SIREN_WebP.png'}")


if __name__ == "__main__":
    main()
