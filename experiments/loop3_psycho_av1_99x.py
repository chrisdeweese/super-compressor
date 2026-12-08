#!/usr/bin/env python3
"""
Loop 3: Psychoacoustic/Psychovisual AV1 ('tune=iq' & 'tune=ssim + QM + AQ') +
        Adaptive Quantum Noise-Floor Pre-Filtering + Global Lagrange Water-Filling!

Evaluates ALL 4 honest perceptual & pixel metrics on M5 Pro GPU across all 13 real photos:
  - MS-SSIM   (5-scale Wang et al. IEEE gold-standard human visual match!)
  - View-SSIM (viewing-scale SSIM)
  - Full-SSIM (native 24MP 11x11 pixel SSIM)
  - Full-PSNR (dB)

HARD CONSTRAINT: total_bytes <= 1.00% of raw RGB pixels (<= 5.43 MB vs 543.3 MB = 100x+!).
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
import torch
import torch.nn.functional as F
from PIL import Image
from pillow_jxl import Decoder as JxlDecoder
from pillow_jxl import Encoder as JxlEncoder

from super_compressor.core import SUPPORTED_EXTS, load_rgb
from super_compressor.router import compute_signatures

PHOTO_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./photos")
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _gaussian_window_11(device: torch.device) -> torch.Tensor:
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5.0
    g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, 11, 11)


_WIN = _gaussian_window_11(DEVICE)
_MS_WEIGHTS = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]


def _ssim_cs(x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_x = F.conv2d(x, _WIN, padding=5)
    mu_y = F.conv2d(y, _WIN, padding=5)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sx = torch.clamp(F.conv2d(x * x, _WIN, padding=5) - mu_x2, min=0.0)
    sy = torch.clamp(F.conv2d(y * y, _WIN, padding=5) - mu_y2, min=0.0)
    sxy = F.conv2d(x * y, _WIN, padding=5) - mu_xy
    cs_map = (2.0 * sxy + c2) / torch.clamp(sx + sy + c2, min=1e-12)
    l_map = (2.0 * mu_xy + c1) / torch.clamp(mu_x2 + mu_y2 + c1, min=1e-12)
    ssim_val = float(torch.mean(l_map * cs_map).item())
    cs_val = float(torch.mean(torch.clamp(cs_map, min=1e-6)).item())
    return ssim_val, cs_val


def eval_all_metrics(orig: np.ndarray, rec: np.ndarray) -> tuple[float, float, float, float]:
    """Returns (ms_ssim, view_ssim, full_ssim, psnr_db) on M5 Pro GPU."""
    if np.array_equal(orig, rec):
        return 1.0, 1.0, 1.0, float("inf")
    with torch.no_grad():
        a = torch.from_numpy(orig).to(DEVICE, dtype=torch.float32)
        b = torch.from_numpy(rec).to(DEVICE, dtype=torch.float32)
        mse = torch.mean((a - b) ** 2).item()
        p_val = float("inf") if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)

        ya = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).unsqueeze(0).unsqueeze(0)
        yb = (0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]).unsqueeze(0).unsqueeze(0)

        # 5-scale MS-SSIM (Wang et al. 2003 exact formula!)
        mcs = []
        cur_a, cur_b = ya, yb
        full_ssim = 1.0
        for level in range(5):
            sv, cs = _ssim_cs(cur_a, cur_b)
            if level == 0:
                full_ssim = sv
            if level < 4:
                mcs.append(max(cs, 1e-6))
                cur_a = F.avg_pool2d(cur_a, kernel_size=2, stride=2)
                cur_b = F.avg_pool2d(cur_b, kernel_size=2, stride=2)
            else:
                last_ssim = max(sv, 1e-6)
        ms_ssim = 1.0
        for w, v in zip(_MS_WEIGHTS[:-1], mcs):
            ms_ssim *= (v ** w)
        ms_ssim *= (last_ssim ** _MS_WEIGHTS[-1])

        # View-scale SSIM (1024px)
        h, w = ya.shape[2], ya.shape[3]
        if max(h, w) > 1024:
            sc = 1024.0 / max(h, w)
            nh, nw = max(16, int(h * sc)), max(16, int(w * sc))
            ya_s = F.interpolate(ya, size=(nh, nw), mode="bilinear", align_corners=False)
            yb_s = F.interpolate(yb, size=(nh, nw), mode="bilinear", align_corners=False)
            view_ssim, _ = _ssim_cs(ya_s, yb_s)
        else:
            view_ssim = full_ssim

    return float(ms_ssim), float(view_ssim), float(full_ssim), float(p_val)


def adaptive_noise_prefilter(arr: np.ndarray, sigma_r: float = 5.5, strength: float = 0.55) -> np.ndarray:
    """Fast GPU edge-preserving bilateral filter targeting ONLY invisible ±1-3 camera static."""
    with torch.no_grad():
        x = torch.from_numpy(arr).to(DEVICE, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        xp = F.pad(x, (1, 1, 1, 1), mode="reflect")
        num = torch.zeros_like(x)
        den = torch.zeros_like(x[:, :1])
        inv = 1.0 / (2.0 * sigma_r * sigma_r)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nb = xp[:, :, 1 + dy:1 + dy + x.shape[2], 1 + dx:1 + dx + x.shape[3]]
                d2 = torch.mean((nb - x) ** 2, dim=1, keepdim=True)
                sp = 1.0 if (dy == 0 and dx == 0) else (0.7 if abs(dy) + abs(dx) == 1 else 0.5)
                w = sp * torch.exp(-d2 * inv)
                num += w * nb
                den += w
        out = (1.0 - strength) * x + strength * (num / torch.clamp(den, min=1e-6))
        return out.squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()


def avif_encode_decode(arr: np.ndarray, q: int, speed: int = 3, advanced: dict | None = None) -> tuple[bytes, np.ndarray]:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="AVIF", quality=q, speed=speed, codec="aom", subsampling="4:2:0", advanced=advanced)
    data = buf.getvalue()
    rec = np.array(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
    return data, rec


def main():
    files = sorted(f for f in PHOTO_DIR.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS)
    photos = []
    tot_raw = 0
    tot_src = 0
    for f in files:
        arr = load_rgb(f)
        sig = compute_signatures(arr)
        photos.append({"name": f.name, "arr": arr, "is_doc": sig["is_doc"], "flat": sig["flat_ratio"], "raw": arr.size, "src": f.stat().st_size})
        tot_raw += arr.size
        tot_src += f.stat().st_size

    budget_99 = int(tot_raw * 0.01)
    print("=" * 100)
    print(f"LOOP 3: PSYCHOVISUAL AV1 ('tune=iq' & 'tune=ssim') + NOISE-GATED PRE-FILTER + WATER-FILLING")
    print(f"Raw RGB: {tot_raw/1e6:.2f} MB | Orig: {tot_src/1e6:.2f} MB | 100x HARD CAP (99.0%): <= {budget_99/1e6:.3f} MB")
    print("=" * 100)

    # First, fast head-to-head shootout on up to 2 sample photos comparing AV1 tuning profiles!
    print("\n--- PHASE A: AV1 Tuning Profile Shootout (Default vs tune=ssim+QM vs tune=iq vs +PreFilter) ---")
    profiles = [
        ("AVIF default",      None,                                                          False),
        ("AVIF tune=ssim+QM", {"tune": "ssim", "enable-qm": "1", "aq-mode": "2"},            False),
        ("AVIF tune=iq",      {"tune": "iq"},                                                False),
        ("AVIF iq+PreFilt",   {"tune": "iq"},                                                True),
        ("AVIF ssim+PreFilt", {"tune": "ssim", "enable-qm": "1", "aq-mode": "2"},            True),
    ]
    sample_names = [x["name"] for x in photos[:2]]
    for fname in sample_names:
        p = next(x for x in photos if x["name"] == fname)
        arr = p["arr"]
        pre = adaptive_noise_prefilter(arr, sigma_r=5.5, strength=0.55)
        print(f"\n  Photo: {fname} (raw={arr.size/1e6:.1f}MB, flat={p['flat']*100:.1f}%)")
        for pname, adv, use_pre in profiles:
            src_arr = pre if use_pre else arr
            q = 52 if use_pre else 48
            t0 = time.time()
            data, rec = avif_encode_decode(src_arr, q=q, speed=4, advanced=adv)
            ms, vs, fs, pv = eval_all_metrics(arr, rec)
            print(
                f"    {pname:<18} Q={q} | {len(data)/1024:>6.1f}KB ({100*(1-len(data)/arr.size):.2f}% raw) | "
                f"MS-SSIM={ms*100:>6.2f}% | View={vs*100:>6.2f}% | Full={fs*100:>6.2f}% | {pv:.2f}dB ({time.time()-t0:.1f}s)"
            )

    # PHASE B: Full 13-Photo Library Global Water-Filling with Psychovisual AV1 ('tune=iq' + 'tune=ssim+QM')!
    print("\n" + "=" * 100)
    print("PHASE B: FULL 13-PHOTO GLOBAL WATER-FILLING WITH PSYCHOVISUAL AV1 (speed=3, tune=iq + tune=ssim+QM)")
    print("=" * 100)

    rd_curves = {p["name"]: [] for p in photos}
    decoded_cache = {}

    t_all = time.time()
    for p in photos:
        arr = p["arr"]
        # Use gentle noise-gated prefilter ONLY on very grainy/noisy non-doc photos (flat < 15%)
        arr_pre = adaptive_noise_prefilter(arr, sigma_r=5.0, strength=0.50) if (not p["is_doc"] and p["flat"] < 0.15) else None

        # Candidate configs per photo
        configs = [
            ("iq",   {"tune": "iq"},                                           False, q) for q in (36, 44, 52, 60, 68)
        ] + [
            ("ssim", {"tune": "ssim", "enable-qm": "1", "aq-mode": "2"},       False, q) for q in (40, 48, 56, 64)
        ]
        if arr_pre is not None:
            configs += [("iq_pre", {"tune": "iq"}, True, q) for q in (48, 56, 64)]

        for tag, adv, use_pre, q in configs:
            src_arr = arr_pre if use_pre else arr
            data, rec = avif_encode_decode(src_arr, q=q, speed=4, advanced=adv)
            ms, vs, fs, pv = eval_all_metrics(arr, rec)
            key = (p["name"], tag, q)
            rd_curves[p["name"]].append((tag, q, len(data), ms, vs, fs, pv))
            decoded_cache[key] = rec

        # Also add 100% EXACT JXL lossless for screenshots!
        if p["is_doc"]:
            enc = JxlEncoder(mode="RGB", lossless=True, effort=7, num_threads=-1)
            jdata = enc(arr.tobytes(), arr.shape[1], arr.shape[0], jpeg_encode=False)
            rd_curves[p["name"]].append(("jxl_ll", 100, len(jdata), 1.0, 1.0, 1.0, float("inf")))
            decoded_cache[(p["name"], "jxl_ll", 100)] = arr

    print(f"Full 13-photo multi-profile sweep completed in {time.time()-t_all:.1f}s!")

    # Water-filling optimizer maximizing MS-SSIM (and Full-SSIM) under exact <= 1.00% raw budget!
    def solve(budget_bytes: int, m_idx: int = 3, pw: float = 1.5):
        choices = {}
        for p in photos:
            pts = sorted(rd_curves[p["name"]], key=lambda x: x[2])
            pareto = []
            best = -1.0
            for pt in pts:
                if pt[m_idx] > best + 1e-6:
                    pareto.append(pt)
                    best = pt[m_idx]
            choices[p["name"]] = (pareto, 0)

        while True:
            rem = budget_bytes - sum(par[i][2] for par, i in choices.values())
            best_g, best_u = -1.0, None
            for name, (par, i) in choices.items():
                ce = (1.0 - par[i][m_idx]) ** pw
                for ni in range(i + 1, len(par)):
                    db = par[ni][2] - par[i][2]
                    if db <= 0 or db > rem:
                        continue
                    g = (ce - (1.0 - par[ni][m_idx]) ** pw) / db
                    if g > best_g:
                        best_g, best_u = g, (name, ni)
            if best_u is None:
                break
            name, ni = best_u
            choices[name] = (choices[name][0], ni)
        return {name: par[i] for name, (par, i) in choices.items()}

    for label, pct, m_idx in (
        ("99.00% Raw (100x) — Optimize MS-SSIM",   0.0100, 3),
        ("99.00% Raw (100x) — Optimize View-SSIM", 0.0100, 4),
        ("99.00% Raw (100x) — Optimize Full-SSIM", 0.0100, 5),
        ("99.25% Raw (133x) — Extra Compact",      0.0075, 3),
    ):
        alloc = solve(int(tot_raw * pct), m_idx=m_idx, pw=1.5)
        tot_b = sum(v[2] for v in alloc.values())
        mss = [v[3] for v in alloc.values()]
        vss = [v[4] for v in alloc.values()]
        fss = [v[5] for v in alloc.values()]
        pvs = [v[6] for v in alloc.values() if not math.isinf(v[6])]
        print(
            f"\n[{label}]\n"
            f"  Archive Size : {tot_b/1e6:.3f} MB | Smaller than Raw: {100*(1-tot_b/tot_raw):.2f}% ({tot_raw/tot_b:.1f}x) | "
            f"Smaller than iPhone Files: {100*(1-tot_b/tot_src):.1f}%\n"
            f"  MS-SSIM      : avg = {np.mean(mss)*100:.2f}% (min = {min(mss)*100:.2f}%)\n"
            f"  View-SSIM    : avg = {np.mean(vss)*100:.2f}% (min = {min(vss)*100:.2f}%)\n"
            f"  Full-24MP    : avg = {np.mean(fss)*100:.2f}% (min = {min(fss)*100:.2f}%) | Avg PSNR = {np.mean(pvs):.2f} dB"
        )
        if label.startswith("99.00% Raw (100x) — Optimize MS-SSIM"):
            print("  Per-photo optimal picks:")
            for p in photos:
                tag, q, nb, ms, vs, fs, pv = alloc[p["name"]]
                p_str = "EXACT" if math.isinf(pv) else f"{pv:.1f}dB"
                print(
                    f"    {p['name']:<15} | {tag:<7} Q={q:<3} | {nb/1024:>6.1f}KB "
                    f"({100*(1-nb/p['raw']):>5.2f}% raw) | MS={ms*100:>6.2f}% | View={vs*100:>6.2f}% | Full={fs*100:>6.2f}% | {p_str}"
                )
            # Save 1:1 visual crop comparisons (Original | Our 99x Winner) for sample photos
            for sample in sample_names:
                p = next(x for x in photos if x["name"] == sample)
                tag, q, *_ = alloc[sample]
                orig = p["arr"]
                rec = decoded_cache[(sample, tag, q)]
                h, w, _ = orig.shape
                cy, cx = h // 2, w // 2
                half = 300
                strip = np.concatenate([orig[cy-half:cy+half, cx-half:cx+half], rec[cy-half:cy+half, cx-half:cx+half]], axis=1)
                out_p = OUT_DIR / f"loop3_99x_1to1_{Path(sample).stem}.png"
                Image.fromarray(strip).save(out_p)
                print(f"  Saved 1:1 crop (Left=Original | Right=Our 99x Codec) -> {out_p}")


if __name__ == "__main__":
    main()
