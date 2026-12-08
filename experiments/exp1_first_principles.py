#!/usr/bin/env python3
"""
Experiment 1: First-Principles Stress Test of 99% Lossless Generative Compression.

Instead of assuming 99% lossless compression is impossible, we INVERT the problem:
Assume we HAVE an omniscient "Personal Dictionary + Generative World Model" that
reconstructs a scene from compact JSON, paired with an exact lossless residual
coder:

    Compressed = Dictionary_Ref + JSON + EntropyCode(Original - Predicted)
    Decoded    = Predicted + Decode(Residual)  == Original  (100% bit-exact!)

We then empirically measure the EXACT conditions required to hit >= 99% lossless
compression (100:1), and pinpoint the exact mathematical walls where it breaks:

  Test A: Zero-noise deterministic world (perfect dictionary + perfect geometry)
  Test B: Sub-pixel / 1-pixel / 2-pixel alignment drift (simulating 2D diffusion drift)
  Test C: Quantum photon shot noise wall (sigma = 0 .. 8 out of 255) with a GOD-TIER predictor
  Test D: "Noise-Floor Deadzone" (strip invisible +/-k sensor noise, lossless on signal)
"""

import json
import lzma
import math
import random
import zlib
from collections import Counter

W, H = 256, 256
RAW_BYTES = W * H * 3  # 196,608 bytes (24-bit RGB)


def clamp(v: float) -> int:
    if v < 0:
        return 0
    if v > 255:
        return 255
    return int(round(v))


def render_scene(dictionary: dict, scene_json: dict) -> bytearray:
    """
    Deterministic 'world model' renderer (temperature = 0).
    Takes a reusable Personal Dictionary (e.g., Chris's face/glasses/shirt/room)
    and a tiny per-photo JSON scene description, and renders an RGB image.
    """
    buf = bytearray(RAW_BYTES)

    # Background room from dictionary
    room = dictionary["rooms"][scene_json["room_id"]]
    bg_r, bg_g, bg_b = room["wall_rgb"]
    grad_y = room["lighting_gradient"]
    light_x, light_y = scene_json["light_pos"]

    # Subject ("Chris") from dictionary
    subj = dictionary["subjects"][scene_json["subject_id"]]
    cx, cy = scene_json["subject_pos"]
    scale = scene_json["scale"]
    head_r = subj["head_radius"] * scale
    skin = subj["skin_rgb"]
    shirt = dictionary["clothes"][scene_json["clothes_id"]]["rgb"]
    glasses_r = subj["glasses_radius"] * scale
    glasses_rgb = subj["glasses_rgb"]
    eye_dx = subj["eye_offset_x"] * scale
    eye_dy = subj["eye_offset_y"] * scale

    idx = 0
    for y in range(H):
        # Smooth lighting + wall texture pattern
        wall_factor = 1.0 - grad_y * (y / H)
        base_r = bg_r * wall_factor
        base_g = bg_g * wall_factor
        base_b = bg_b * wall_factor

        dy_head = y - cy
        dy_torso = y - (cy + head_r * 1.65)
        dy_eye = y - (cy - eye_dy)

        for x in range(W):
            # Subtle radial lamp falloff
            dl = math.hypot(x - light_x, y - light_y)
            lamp = 1.0 + 0.18 * math.exp(-(dl * dl) / 18000.0)

            r = base_r * lamp
            g = base_g * lamp
            b = base_b * lamp

            # Torso (ellipse)
            dx_t = (x - cx) / (head_r * 1.55)
            dy_t = dy_torso / (head_r * 1.25)
            if dx_t * dx_t + dy_t * dy_t <= 1.0:
                shade = 0.85 + 0.25 * (1.0 - (x - cx) / (head_r * 2.0))
                r = shirt[0] * shade * lamp
                g = shirt[1] * shade * lamp
                b = shirt[2] * shade * lamp

            # Head (shaded sphere)
            dx_h = x - cx
            dist_h2 = dx_h * dx_h + dy_head * dy_head
            if dist_h2 <= head_r * head_r:
                nz = math.sqrt(max(0.0, 1.0 - dist_h2 / (head_r * head_r)))
                shade = 0.55 + 0.45 * nz
                r = skin[0] * shade * lamp
                g = skin[1] * shade * lamp
                b = skin[2] * shade * lamp

                # Round glasses (ring around each eye)
                for side in (-1.0, 1.0):
                    ex = cx + side * eye_dx
                    de = math.hypot(x - ex, dy_eye)
                    if abs(de - glasses_r) <= 1.6 * scale:
                        r, g, b = glasses_rgb
                    elif de < glasses_r * 0.35:
                        r, g, b = 35, 30, 28

                # Smile arc
                sm_dx = dx_h / (head_r * 0.45)
                sm_dy = (dy_head - head_r * 0.28) / (head_r * 0.22)
                if -1.0 <= sm_dx <= 1.0 and abs(sm_dy - 0.5 * (1.0 - sm_dx * sm_dx)) < 0.22:
                    r, g, b = 150, 75, 75

            buf[idx] = clamp(r)
            buf[idx + 1] = clamp(g)
            buf[idx + 2] = clamp(b)
            idx += 3

    return buf


def shannon_entropy_bytes(data: bytes) -> float:
    """Exact empirical 0th-order Shannon entropy (total bits / 8 = theoretical ideal arithmetic code bytes)."""
    n = len(data)
    if n == 0:
        return 0.0
    counts = Counter(data)
    bits = 0.0
    for c in counts.values():
        p = c / n
        bits -= c * math.log2(p)
    return bits / 8.0


def compute_residual(orig: bytearray, pred: bytearray) -> bytes:
    """Modulo-256 exact lossless residual (100% invertible)."""
    return bytes((a - b) & 0xFF for a, b in zip(orig, pred))


def reconstruct_from_residual(pred: bytearray, residual: bytes) -> bytearray:
    """Exact bit-for-bit lossless reconstruction."""
    return bytearray((b + r) & 0xFF for b, r in zip(pred, residual))


def compute_psnr(a: bytearray, b: bytearray) -> float:
    mse = sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
    if mse == 0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)


def add_sensor_noise(img: bytearray, sigma: float, seed: int = 42) -> bytearray:
    """Simulate camera CMOS photon shot / read noise (Gaussian N(0, sigma^2))."""
    if sigma == 0:
        return bytearray(img)
    rng = random.Random(seed)
    return bytearray(clamp(px + rng.gauss(0.0, sigma)) for px in img)


def deadzone_residual(orig: bytearray, pred: bytearray, tolerance: int) -> tuple[bytes, bytearray]:
    """
    'Signal-lossless' residual: if |orig - pred| <= tolerance (invisible sensor noise),
    store 0; otherwise store exact residual. Returns (residual_bytes, reconstructed_img).
    """
    res = bytearray(len(orig))
    rec = bytearray(len(orig))
    for i, (a, b) in enumerate(zip(orig, pred)):
        diff = a - b
        if abs(diff) <= tolerance:
            res[i] = 0
            rec[i] = b
        else:
            res[i] = diff & 0xFF
            rec[i] = a
    return bytes(res), rec


def main():
    dictionary = {
        "subjects": {
            "chris_01": {
                "head_radius": 44.0,
                "skin_rgb": [228, 188, 162],
                "glasses_radius": 13.0,
                "glasses_rgb": [30, 30, 35],
                "eye_offset_x": 16.0,
                "eye_offset_y": 6.0,
            }
        },
        "clothes": {
            "navy_hoodie": {"rgb": [42, 64, 108]},
        },
        "rooms": {
            "home_office": {"wall_rgb": [195, 202, 212], "lighting_gradient": 0.25},
        },
    }

    scene = {
        "subject_id": "chris_01",
        "clothes_id": "navy_hoodie",
        "room_id": "home_office",
        "subject_pos": [128.0, 118.0],
        "scale": 1.0,
        "light_pos": [60.0, 40.0],
    }

    dict_bytes = lzma.compress(json.dumps(dictionary, separators=(",", ":")).encode())
    scene_bytes = lzma.compress(json.dumps(scene, separators=(",", ":")).encode())

    clean_img = render_scene(dictionary, scene)
    baseline_zlib = len(zlib.compress(clean_img, level=9))
    baseline_lzma = len(lzma.compress(clean_img))

    print("=" * 78)
    print("EXPERIMENT 1: FIRST-PRINCIPLES STRESS TEST OF 99% LOSSLESS COMPRESSION")
    print("=" * 78)
    print(f"Image resolution : {W}x{H} RGB = {RAW_BYTES:,} raw bytes (24 bpp)")
    print(f"Traditional zlib : {baseline_zlib:,} bytes ({100*(1 - baseline_zlib/RAW_BYTES):.2f}% reduction)")
    print(f"Traditional lzma : {baseline_lzma:,} bytes ({100*(1 - baseline_lzma/RAW_BYTES):.2f}% reduction)")
    print(f"Dictionary (lzma): {len(dict_bytes)} bytes (shared across entire library)")
    print(f"Scene JSON (lzma): {len(scene_bytes)} bytes per photo")
    print()

    # ------------------------------------------------------------------
    # TEST A: Perfect World Model + Zero Noise
    # ------------------------------------------------------------------
    print("--- TEST A: Zero-Noise Deterministic World (100% Bit-Exact Lossless) ---")
    pred_exact = render_scene(dictionary, scene)
    res_exact = compute_residual(clean_img, pred_exact)
    rec_exact = reconstruct_from_residual(pred_exact, res_exact)
    assert rec_exact == clean_img, "Bit-exact round-trip failed!"

    res_lzma = len(lzma.compress(res_exact))
    # Amortize dictionary over 1,000 photos
    total_single = len(dict_bytes) + len(scene_bytes) + res_lzma
    total_amort = len(dict_bytes) / 1000.0 + len(scene_bytes) + res_lzma
    print(f"  Residual (lzma)       : {res_lzma:,} bytes (all zeros!)")
    print(f"  1 photo total         : {total_single:,} bytes -> {100*(1 - total_single/RAW_BYTES):.3f}% compression (EXACT)")
    print(f"  1,000-photo amortized : {total_amort:,.1f} bytes/img -> {100*(1 - total_amort/RAW_BYTES):.3f}% compression (EXACT)")
    print()

    # ------------------------------------------------------------------
    # TEST B: Sub-Pixel & Pixel Alignment Drift (Zero Noise, Bit-Exact Lossless)
    # ------------------------------------------------------------------
    print("--- TEST B: Geometry / Alignment Drift (Noise=0, 100% Bit-Exact Lossless) ---")
    print(f"  {'Shift (px)':>10} | {'Pred PSNR':>9} | {'Ideal Ent(B)':>12} | {'LZMA Res(B)':>11} | {'Lossless Red%':>13}")
    print("  " + "-" * 67)
    for shift in (0.0, 0.25, 0.5, 1.0, 2.0, 5.0):
        drifted_scene = dict(scene)
        drifted_scene["subject_pos"] = [scene["subject_pos"][0] + shift, scene["subject_pos"][1]]
        pred = render_scene(dictionary, drifted_scene)
        res = compute_residual(clean_img, pred)
        assert reconstruct_from_residual(pred, res) == clean_img
        ent_b = shannon_entropy_bytes(res)
        lzma_b = len(lzma.compress(res))
        total_b = len(scene_bytes) + lzma_b
        red = 100.0 * (1.0 - total_b / RAW_BYTES)
        psnr = compute_psnr(clean_img, pred)
        psnr_str = "inf" if math.isinf(psnr) else f"{psnr:.1f} dB"
        print(f"  {shift:10.2f} | {psnr_str:>9} | {ent_b:12,.0f} | {lzma_b:11,} | {red:12.2f}%")
    print()

    # ------------------------------------------------------------------
    # TEST C: Quantum Photon Shot Noise Wall (GOD-TIER 0.00px Predictor!)
    # ------------------------------------------------------------------
    print("--- TEST C: Quantum Sensor Noise Wall (0.00px Perfect Predictor, Bit-Exact) ---")
    print(f"  {'Noise σ':>8} | {'bpd (ideal)':>11} | {'Ideal Total':>11} | {'LZMA Total':>10} | {'Max Lossless%':>13}")
    print("  " + "-" * 67)
    for sigma in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        noisy_img = add_sensor_noise(clean_img, sigma)
        # Even a GOD-TIER predictor predicts the clean ground-truth image with 0 error
        res = compute_residual(noisy_img, pred_exact)
        assert reconstruct_from_residual(pred_exact, res) == noisy_img
        ent_b = shannon_entropy_bytes(res)
        bpd = (ent_b * 8.0) / RAW_BYTES
        lzma_b = len(lzma.compress(res))
        ideal_total = len(scene_bytes) + ent_b
        lzma_total = len(scene_bytes) + lzma_b
        max_red = 100.0 * (1.0 - ideal_total / RAW_BYTES)
        print(f"  {sigma:8.2f} | {bpd:11.3f} | {ideal_total:10,.0f}B | {lzma_total:9,}B | {max_red:12.2f}%")
    print()

    # ------------------------------------------------------------------
    # TEST D: "Signal-Lossless" (Deadzone = Strip Invisible Sensor Noise)
    # ------------------------------------------------------------------
    print("--- TEST D: Signal-Lossless Deadzone on Realistic Camera Noise (σ = 2.0) ---")
    noisy_cam = add_sensor_noise(clean_img, sigma=2.0)
    print(f"  {'Tol (±)':>7} | {'PSNR vs Noisy':>13} | {'PSNR vs Clean':>13} | {'Total (LZMA)':>12} | {'Compression%':>12}")
    print("  " + "-" * 69)
    for tol in (0, 2, 4, 6, 8):
        res, rec = deadzone_residual(noisy_cam, pred_exact, tol)
        total_b = len(scene_bytes) + len(lzma.compress(res))
        red = 100.0 * (1.0 - total_b / RAW_BYTES)
        p_noisy = compute_psnr(noisy_cam, rec)
        p_clean = compute_psnr(clean_img, rec)
        pn_str = "inf" if math.isinf(p_noisy) else f"{p_noisy:.1f} dB"
        pc_str = "inf" if math.isinf(p_clean) else f"{p_clean:.1f} dB"
        print(f"  {tol:7d} | {pn_str:>13} | {pc_str:>13} | {total_b:11,}B | {red:11.2f}%")


if __name__ == "__main__":
    main()
