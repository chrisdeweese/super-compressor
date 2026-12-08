#!/usr/bin/env python3
"""
Loop 1: Scientific 100x Optimization Arena on User's 13 Real 12-24MP iPhone Photos.

HARD TARGETS:
  1. Compression >= 99.00% smaller than raw pixels (100x compression! <= 5.43 MB vs 543.3 MB raw)
  2. Visual Match >= 99.00% (TRUE FULL-RES SSIM >= 0.9900 AND Perceptual SSIM >= 0.9900 AND high PSNR!)

Tests head-to-head on GPU-verified full-resolution 24MP SSIM (exact Wang et al. 11x11 Gaussian):
  A. WebP uniform quality
  B. JPEG XL VarDCT (XYB psychovisual) uniform quality
  C. AVIF (AV1 intra) uniform quality
  D. Hybrid Arena (Best-of JXL / AVIF / JXL-Modular-Lossless per photo)
  E. Global Lagrange Water-Filling Bit Allocation across the entire 13-photo library!
"""

import io
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pillow_avif  # noqa: F401
import pillow_jxl  # noqa: F401
import torch
import torch.nn.functional as F
from PIL import Image
from pillow_jxl import Decoder as JxlDecoder
from pillow_jxl import Encoder as JxlEncoder

from super_compressor.core import SUPPORTED_EXTS, load_rgb, psnr
from super_compressor.router import compute_signatures

PHOTO_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./photos")
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _gaussian_window_11(device: torch.device) -> torch.Tensor:
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5.0
    g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    w = g[:, None] @ g[None, :]
    return w.view(1, 1, 11, 11)


_WIN = _gaussian_window_11(DEVICE)


def fullres_ssim_and_psnr(orig: np.ndarray, rec: np.ndarray) -> tuple[float, float, float]:
    """
    Exact full-resolution 24MP luminance SSIM (Wang et al. 2004, 11x11 Gaussian sigma=1.5),
    MS-style 1024px SSIM, and full-resolution RGB PSNR on Apple M5 Pro MPS GPU!
    """
    if np.array_equal(orig, rec):
        return 1.0, 1.0, float("inf")

    with torch.no_grad():
        a = torch.from_numpy(orig).to(DEVICE, dtype=torch.float32)
        b = torch.from_numpy(rec).to(DEVICE, dtype=torch.float32)
        mse = torch.mean((a - b) ** 2).item()
        p_val = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)

        ya = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).unsqueeze(0).unsqueeze(0)
        yb = (0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]).unsqueeze(0).unsqueeze(0)

        def _ssim(x, y):
            c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
            mu_x = F.conv2d(x, _WIN, padding=5)
            mu_y = F.conv2d(y, _WIN, padding=5)
            mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
            sx = F.conv2d(x * x, _WIN, padding=5) - mu_x2
            sy = F.conv2d(y * y, _WIN, padding=5) - mu_y2
            sxy = F.conv2d(x * y, _WIN, padding=5) - mu_xy
            num = (2.0 * mu_xy + c1) * (2.0 * sxy + c2)
            den = (mu_x2 + mu_y2 + c1) * (sx + sy + c2)
            return float(torch.mean(num / torch.clamp(den, min=1e-12)).item())

        ssim_full = _ssim(ya, yb)
        # Also compute viewing-scale (1024px) SSIM
        h, w = ya.shape[2], ya.shape[3]
        if max(h, w) > 1024:
            sc = 1024.0 / max(h, w)
            nh, nw = max(16, int(h * sc)), max(16, int(w * sc))
            ya_s = F.interpolate(ya, size=(nh, nw), mode="bilinear", align_corners=False)
            yb_s = F.interpolate(yb, size=(nh, nw), mode="bilinear", align_corners=False)
            ssim_view = _ssim(ya_s, yb_s)
        else:
            ssim_view = ssim_full

    return ssim_full, ssim_view, p_val


def encode_decode_webp(arr: np.ndarray, q: int) -> tuple[int, np.ndarray]:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="WEBP", quality=q, method=4)
    data = buf.getvalue()
    rec = np.array(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
    return len(data), rec


def encode_decode_jxl(arr: np.ndarray, q: int, effort: int = 7, lossless: bool = False) -> tuple[int, np.ndarray]:
    h, w, _ = arr.shape
    enc = JxlEncoder(mode="RGB", lossless=lossless, quality=100 if lossless else q, effort=effort, num_threads=-1)
    data = enc(arr.tobytes(), w, h, jpeg_encode=False)
    dec = JxlDecoder(num_threads=-1)
    _, info, raw_b, _, _ = dec(data)
    rec = np.frombuffer(raw_b, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
    return len(data), rec


def encode_decode_avif(arr: np.ndarray, q: int, speed: int = 6) -> tuple[int, np.ndarray]:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="AVIF", quality=q, speed=speed)
    data = buf.getvalue()
    rec = np.array(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
    return len(data), rec


def main():
    files = sorted(f for f in PHOTO_DIR.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS)
    photos = []
    tot_raw = 0
    tot_src = 0
    for f in files:
        arr = load_rgb(f)
        sig = compute_signatures(arr)
        photos.append({"name": f.name, "arr": arr, "is_doc": sig["is_doc"], "raw": arr.size, "src": f.stat().st_size})
        tot_raw += arr.size
        tot_src += f.stat().st_size

    budget_99 = int(tot_raw * 0.01)  # EXACT 99.00% smaller than raw = 100x compression!
    print("=" * 96)
    print(f"LOOP 1: 100x COMPRESSION ARENA ({len(photos)} REAL 12-24MP PHOTOS | Device: {DEVICE})")
    print(f"Total Raw RGB: {tot_raw/1e6:.2f} MB | Orig Files: {tot_src/1e6:.2f} MB | HARD 99% BUDGET: <= {budget_99/1e6:.3f} MB")
    print("=" * 96)

    # Sweep Rate-Distortion curves for each photo across WebP, JXL, and AVIF!
    # Quality grids chosen to span ~0.3% to ~2.5% of raw pixels
    rd_curves = {p["name"]: [] for p in photos}  # list of (codec, q, bytes, ssim_full, ssim_view, psnr)

    for codec, qs in (
        ("webp", [15, 30, 45, 60, 75]),
        ("jxl",  [30, 45, 58, 68, 76, 82, 88]),
        ("avif", [25, 38, 50, 60, 70]),
    ):
        t0 = time.time()
        print(f"\n--- Sweeping {codec.upper()} across all {len(photos)} photos ---")
        for q in qs:
            tot_b = 0
            s_fulls, s_views, psnrs = [], [], []
            for p in photos:
                if codec == "webp":
                    nb, rec = encode_decode_webp(p["arr"], q)
                elif codec == "jxl":
                    nb, rec = encode_decode_jxl(p["arr"], q, effort=7)
                else:
                    nb, rec = encode_decode_avif(p["arr"], q, speed=6)
                sf, sv, pv = fullres_ssim_and_psnr(p["arr"], rec)
                tot_b += nb
                s_fulls.append(sf)
                s_views.append(sv)
                psnrs.append(pv)
                rd_curves[p["name"]].append((codec, q, nb, sf, sv, pv))

            red_raw = 100.0 * (1.0 - tot_b / tot_raw)
            red_src = 100.0 * (1.0 - tot_b / tot_src)
            hit = " <-- HIT 99% & 99%!!" if (red_raw >= 99.0 and np.mean(s_fulls) >= 0.99) else (
                  " <-- VIEW>=99%!" if (red_raw >= 99.0 and np.mean(s_views) >= 0.99) else "")
            print(
                f"  {codec.upper():<4} Q={q:<2} | Size={tot_b/1e6:>6.3f}MB ({red_raw:>6.2f}% raw / {red_src:>5.1f}% src) | "
                f"Full-SSIM={np.mean(s_fulls):.4f} (min {min(s_fulls):.4f}) | View-SSIM={np.mean(s_views):.4f} | "
                f"PSNR={np.mean([x for x in psnrs if not math.isinf(x)]):.2f}dB{hit}"
            )
        print(f"  ({codec.upper()} sweep finished in {time.time()-t0:.1f}s)")

    # Also add JXL lossless candidate for screenshots/docs (tiny & SSIM=1.0000!)
    for p in photos:
        if p["is_doc"]:
            nb, rec = encode_decode_jxl(p["arr"], 100, effort=7, lossless=True)
            rd_curves[p["name"]].append(("jxl_ll", 100, nb, 1.0, 1.0, float("inf")))

    # =========================================================================
    # GLOBAL LAGRANGE WATER-FILLING OPTIMIZER (Optimal Codec + Q Per Photo!)
    # Maximize: sum(Full-SSIM) - lambda * sum(bytes), subject to total_bytes <= budget_99!
    # =========================================================================
    print("\n" + "=" * 96)
    print("GLOBAL LAGRANGE WATER-FILLING OPTIMIZER (Best-of JXL + AVIF + JXL-LL Per Photo <= 1.00% Raw)")
    print("=" * 96)

    # Greedy exact knapsack / convex-hull water-filling:
    # Start each photo at its smallest option; repeatedly pick the upgrade with highest
    # marginal gain d(Full-SSIM) / d(bytes) (weighted to also lift worst-case photos!)
    def solve_allocation(budget_bytes: int, metric_idx: int = 3, power_weight: float = 2.0):
        # metric_idx: 3 = full_ssim, 4 = view_ssim
        # Optimize sum of -(1 - ssim)^power_weight (power=1 -> max avg SSIM; power=2 -> lifts worst photos too!)
        choices = {}
        for p in photos:
            # Filter Pareto-optimal points (sorted by bytes ascending, strictly increasing metric)
            pts = sorted(rd_curves[p["name"]], key=lambda x: x[2])
            pareto = []
            best_m = -1.0
            for pt in pts:
                if pt[metric_idx] > best_m + 1e-6:
                    pareto.append(pt)
                    best_m = pt[metric_idx]
            choices[p["name"]] = (pareto, 0)

        def cur_bytes():
            return sum(pareto[idx][2] for pareto, idx in choices.values())

        while True:
            rem = budget_bytes - cur_bytes()
            best_gain_per_byte = -1.0
            best_upgrade = None
            for name, (pareto, idx) in choices.items():
                cur_pt = pareto[idx]
                cur_err = (1.0 - cur_pt[metric_idx]) ** power_weight
                for nxt_idx in range(idx + 1, len(pareto)):
                    nxt_pt = pareto[nxt_idx]
                    db = nxt_pt[2] - cur_pt[2]
                    if db <= 0 or db > rem:
                        continue
                    nxt_err = (1.0 - nxt_pt[metric_idx]) ** power_weight
                    gain = cur_err - nxt_err
                    gpb = gain / db
                    if gpb > best_gain_per_byte:
                        best_gain_per_byte = gpb
                        best_upgrade = (name, nxt_idx)
            if best_upgrade is None:
                break
            name, nxt_idx = best_upgrade
            pareto, _ = choices[name]
            choices[name] = (pareto, nxt_idx)

        return {name: pareto[idx] for name, (pareto, idx) in choices.items()}

    for label, bud_pct, pw in (
        ("99.00% Raw (100x) — Balanced Avg+Min", 0.0100, 1.5),
        ("99.00% Raw (100x) — Max Avg Full-SSIM", 0.0100, 1.0),
        ("99.20% Raw (125x) — Extra Margin",      0.0080, 1.5),
        ("99.50% Raw (200x) — Ultra Stretch",     0.0050, 1.5),
    ):
        alloc = solve_allocation(int(tot_raw * bud_pct), metric_idx=3, power_weight=pw)
        tot_b = sum(v[2] for v in alloc.values())
        sfs = [v[3] for v in alloc.values()]
        svs = [v[4] for v in alloc.values()]
        pvs = [v[5] for v in alloc.values() if not math.isinf(v[5])]
        red_raw = 100.0 * (1.0 - tot_b / tot_raw)
        red_src = 100.0 * (1.0 - tot_b / tot_src)
        print(
            f"\n[{label}]\n"
            f"  Total Size: {tot_b/1e6:.3f} MB | Smaller than Raw: {red_raw:.2f}% ({tot_raw/tot_b:.1f}x) | "
            f"Smaller than iPhone Files: {red_src:.1f}%\n"
            f"  FULL-RES 24MP SSIM: avg = {np.mean(sfs)*100:.2f}% (min = {min(sfs)*100:.2f}%) | "
            f"View SSIM: avg = {np.mean(svs)*100:.2f}% | Avg PSNR = {np.mean(pvs):.2f} dB"
        )
        if bud_pct == 0.0100 and pw == 1.5:
            print(f"  Per-photo optimal picks:")
            for p in photos:
                c, q, nb, sf, sv, pv = alloc[p["name"]]
                p_str = "EXACT" if math.isinf(pv) else f"{pv:.1f}dB"
                print(
                    f"    {p['name']:<15} | {c.upper():<6} Q={q:<3} | {nb/1024:>6.1f}KB "
                    f"({100*(1-nb/p['raw']):>5.2f}% raw) | Full-SSIM={sf*100:>6.2f}% | View={sv*100:>6.2f}% | {p_str}"
                )


if __name__ == "__main__":
    main()
