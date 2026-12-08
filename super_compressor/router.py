"""
Smart Photo Router & Geometric/Photometric Alignment Engine.

Automatically classifies and links photos across a corpus:
  1. Document / Screenshot / UI detector (flat-pixel ratio + sharp-edge bimodality)
  2. Burst / Near-Duplicate Sub-Pixel Aligner (FFT phase correlation with quadratic
     sub-pixel peak refinement + per-channel affine exposure gain/bias fit)
  3. Same-Scene Relighting Detector (exposure-invariant Sobel gradient correlation +
     16x16 smooth spatially-varying affine relighting grid)
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage


def to_luma(img: np.ndarray) -> np.ndarray:
    return (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float64)


def compute_signatures(img: np.ndarray) -> dict:
    """
    Fast multi-view signatures for corpus clustering:
      - low_rgb  : normalized 32x32 RGB vector (for burst / exact / near-dup matching)
      - grad_vec : normalized 32x32 Sobel gradient magnitude vector (invariant to lighting/relighting!)
      - is_doc   : bool, True if image is a crisp screenshot / UI / receipt / graphic
    """
    small = np.array(Image.fromarray(img).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float64)
    low32 = np.array(Image.fromarray(img).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float64)

    # Zero-mean unit-norm color signature
    v_col = low32.ravel()
    v_col = v_col - v_col.mean()
    n_col = np.linalg.norm(v_col) + 1e-8
    v_col = v_col / n_col

    # Lighting-invariant Sobel gradient magnitude signature on 64x64 -> pooled to 32x32
    lum64 = to_luma(small)
    gx = ndimage.sobel(lum64, axis=1)
    gy = ndimage.sobel(lum64, axis=0)
    gmag = np.hypot(gx, gy)
    g32 = gmag.reshape(32, 2, 32, 2).mean(axis=(1, 3)).ravel()
    g32 = g32 - g32.mean()
    n_g = np.linalg.norm(g32) + 1e-8
    g32 = g32 / n_g

    # Document / UI / Screenshot detector:
    # Screenshots & receipts have high fraction of exact zero-gradient pixels AND sharp text edges!
    lum = to_luma(img)
    dx = np.abs(np.diff(lum, axis=1))
    dy = np.abs(np.diff(lum, axis=0))
    flat_ratio = float(0.5 * (np.mean(dx == 0) + np.mean(dy == 0)))
    sharp_ratio = float(0.5 * (np.mean(dx > 25) + np.mean(dy > 25)))
    # Also check unique quantized colors in a 128x128 sample
    is_doc = (flat_ratio > 0.52 and sharp_ratio > 0.015) or (flat_ratio > 0.72)

    return {
        "v_col": v_col,
        "v_grad": g32,
        "is_doc": is_doc,
        "flat_ratio": flat_ratio,
        "shape": img.shape,
    }


def estimate_subpixel_shift(anchor: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    """
    FFT Phase Correlation with Hanning window + parabolic sub-pixel peak interpolation.
    Finds (dy, dx) such that shifting `anchor` by (dy, dx) aligns it onto `target`.
    Returns (dy, dx, peak_confidence).
    """
    a = to_luma(anchor)
    b = to_luma(target)
    h, w = a.shape

    # Remove mean + apply 2D Hann window to prevent wrap-around edge ringing
    win = np.outer(np.hanning(h), np.hanning(w))
    a_w = (a - a.mean()) * win
    b_w = (b - b.mean()) * win

    fa = np.fft.rfft2(a_w)
    fb = np.fft.rfft2(b_w)
    cross = fb * np.conj(fa)
    denom = np.abs(cross) + 1e-8
    corr = np.fft.irfft2(cross / denom, s=(h, w))

    # Find integer peak
    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    peak = float(corr[iy, ix])

    # Parabolic sub-pixel interpolation around peak (mod h, mod w)
    def quad_offset(c_minus: float, c_0: float, c_plus: float) -> float:
        d = c_minus - 2.0 * c_0 + c_plus
        if abs(d) < 1e-12:
            return 0.0
        return float(np.clip(0.5 * (c_minus - c_plus) / d, -0.5, 0.5))

    off_y = quad_offset(corr[(iy - 1) % h, ix], corr[iy, ix], corr[(iy + 1) % h, ix])
    off_x = quad_offset(corr[iy, (ix - 1) % w], corr[iy, ix], corr[iy, (ix + 1) % w])

    dy = (iy if iy <= h // 2 else iy - h) + off_y
    dx = (ix if ix <= w // 2 else ix - w) + off_x
    return float(dy), float(dx), peak


def warp_and_fit_exposure(anchor: np.ndarray, target: np.ndarray, dy: float, dx: float) -> tuple[np.ndarray, list[float], list[float]]:
    """
    Sub-pixel cubic-spline warp of `anchor` by (dy, dx) + per-channel affine exposure fit.
    Returns (predicted_uint8, gains[3], biases[3]).
    """
    if abs(dy) < 1e-3 and abs(dx) < 1e-3:
        warped = anchor.astype(np.float64)
    else:
        warped = np.stack(
            [ndimage.shift(anchor[..., c].astype(np.float64), shift=(dy, dx), order=3, mode="nearest") for c in range(3)],
            axis=-1,
        )

    # Exclude border pixels affected by shift when fitting exposure gain/bias
    pad_y = min(anchor.shape[0] // 4, int(math.ceil(abs(dy))) + 2)
    pad_x = min(anchor.shape[1] // 4, int(math.ceil(abs(dx))) + 2)
    w_in = warped[pad_y:anchor.shape[0] - pad_y, pad_x:anchor.shape[1] - pad_x, :]
    t_in = target[pad_y:target.shape[0] - pad_y, pad_x:target.shape[1] - pad_x, :].astype(np.float64)

    gains, biases = [], []
    for c in range(3):
        xv = w_in[..., c].ravel()
        yv = t_in[..., c].ravel()
        xm, ym = float(xv.mean()), float(yv.mean())
        vx = float(np.mean((xv - xm) ** 2))
        cov = float(np.mean((xv - xm) * (yv - ym)))
        g = float(np.clip((cov + 10.0) / (vx + 10.0), 0.2, 3.0))
        b = float(np.clip(ym - g * xm, -128.0, 128.0))
        gains.append(round(g, 4))
        biases.append(round(b, 2))

    pred = render_burst_warp(anchor, dy, dx, gains, biases)
    return pred, gains, biases


def render_burst_warp(anchor: np.ndarray, dy: float, dx: float, gains: list[float], biases: list[float]) -> np.ndarray:
    """100% deterministic (temperature = 0) decoder for burst_warp strategy."""
    if abs(dy) < 1e-3 and abs(dx) < 1e-3:
        warped = anchor.astype(np.float64)
    else:
        warped = np.stack(
            [ndimage.shift(anchor[..., c].astype(np.float64), shift=(dy, dx), order=3, mode="nearest") for c in range(3)],
            axis=-1,
        )
    g = np.array(gains, dtype=np.float64).reshape(1, 1, 3)
    b = np.array(biases, dtype=np.float64).reshape(1, 1, 3)
    return np.clip(np.round(warped * g + b), 0, 255).astype(np.uint8)


def fit_relight_grid(anchor: np.ndarray, target: np.ndarray, grid_n: int = 16) -> tuple[np.ndarray, bytes]:
    """
    Fits a compact quantized (grid_n x grid_n) smooth local affine relighting field.
    Returns (predicted_uint8, raw_grid_bytes).
    """
    h, w, _ = anchor.shape
    s = anchor.astype(np.float64)
    d = target.astype(np.float64)
    a_grid = np.ones((grid_n, grid_n, 3), dtype=np.float64)
    b_grid = np.zeros((grid_n, grid_n, 3), dtype=np.float64)
    ys = np.linspace(0, h, grid_n + 1, dtype=int)
    xs = np.linspace(0, w, grid_n + 1, dtype=int)

    for gy in range(grid_n):
        for gx in range(grid_n):
            sb = s[ys[gy]:ys[gy + 1], xs[gx]:xs[gx + 1], :]
            db = d[ys[gy]:ys[gy + 1], xs[gx]:xs[gx + 1], :]
            for c in range(3):
                xv = sb[..., c].ravel()
                yv = db[..., c].ravel()
                xm, ym = xv.mean(), yv.mean()
                vx = np.mean((xv - xm) ** 2)
                cov = np.mean((xv - xm) * (yv - ym))
                gain = float(np.clip((cov + 15.0 * 0.7) / (vx + 15.0), 0.0, 2.5))
                bias = float(np.clip(ym - gain * xm, -128.0, 127.0))
                a_grid[gy, gx, c] = gain
                b_grid[gy, gx, c] = bias

    q_a = np.clip(np.round(a_grid / 2.5 * 255.0), 0, 255).astype(np.uint8)
    q_b = np.clip(np.round(b_grid), -128, 127).astype(np.int8)
    grid_bytes = q_a.tobytes() + q_b.tobytes()
    pred = render_relight_grid(anchor, grid_bytes, grid_n)
    return pred, grid_bytes


def render_relight_grid(anchor: np.ndarray, grid_bytes: bytes, grid_n: int = 16) -> np.ndarray:
    """100% deterministic decoder for relight_grid strategy."""
    h, w, _ = anchor.shape
    n_el = grid_n * grid_n * 3
    q_a = np.frombuffer(grid_bytes[:n_el], dtype=np.uint8).reshape(grid_n, grid_n, 3)
    q_b = np.frombuffer(grid_bytes[n_el:2 * n_el], dtype=np.int8).reshape(grid_n, grid_n, 3)
    da = (q_a.astype(np.float64) / 255.0) * 2.5
    db = q_b.astype(np.float64)
    a_full = np.stack([ndimage.zoom(da[..., c], (h / grid_n, w / grid_n), order=1) for c in range(3)], axis=-1)[:h, :w, :]
    b_full = np.stack([ndimage.zoom(db[..., c], (h / grid_n, w / grid_n), order=1) for c in range(3)], axis=-1)[:h, :w, :]
    return np.clip(np.round(a_full * anchor.astype(np.float64) + b_full), 0, 255).astype(np.uint8)


import math  # noqa: E402
