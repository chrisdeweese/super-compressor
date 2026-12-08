#!/usr/bin/env python3
"""
Experiment 7: REAL Local AI 99% Representation Codec on Apple M5 Pro GPU (MPS).

Compresses a real high-resolution photo down to ~28 KB (~99% smaller than JPEG) using:
  1. BLIP Vision-Language Model -> Real semantic JSON scene description
  2. Tiny ~28 KB structural anchor (compressed low-res representation)
  3. Compares 3 Decoders head-to-head on M5 Pro GPU:
       - Lanczos baseline (blurry traditional upscale)
       - Swin2SR 4x Real-World Transformer SR (sharp, identity-faithful neural decoder)
       - SD-Turbo 1-step deterministic (seed=0) Diffusion guided by the JSON caption!
"""

import io
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from PIL import Image
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    Swin2SRForImageSuperResolution,
    Swin2SRImageProcessor,
)
from diffusers import AutoPipelineForImage2Image

from super_compressor.core import decode_image_bytes, encode_webp, load_rgb, psnr

PHOTO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./sample.jpg")
OUT_DIR = Path(__file__).parent.parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def get_device():
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def encode_tiny_anchor(arr: np.ndarray, max_dim: int = 512, target_bytes: int = 28000) -> tuple[bytes, tuple[int, int]]:
    h, w, _ = arr.shape
    sc = min(1.0, max_dim / max(h, w))
    sw, sh = max(64, int(w * sc)), max(64, int(h * sc))
    small = np.array(Image.fromarray(arr).resize((sw, sh), Image.Resampling.LANCZOS))
    lo, hi = 10, 85
    best = None
    for _ in range(6):
        mid = (lo + hi) // 2
        d = encode_webp(small, lossless=False, quality=mid, method=4)
        if best is None or abs(len(d) - target_bytes) < abs(len(best) - target_bytes):
            best = d
        if len(d) > target_bytes:
            hi = mid - 1
        else:
            lo = mid + 1
    return best, (w, h)


def run_swin2sr(pil_small: Image.Image, processor, model, device: torch.device) -> Image.Image:
    inputs = processor(pil_small, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    out = outputs.reconstruction.data.squeeze().float().cpu().clamp_(0, 1).numpy()
    out = np.moveaxis(out, 0, -1)
    out = (out * 255.0).round().astype(np.uint8)
    out = out[:pil_small.height * 4, :pil_small.width * 4, :]
    return Image.fromarray(out)


def main():
    device = get_device()
    print(f"=== EXPERIMENT 7: REAL LOCAL AI 99% CODEC ON {device} ===")
    orig_bytes = PHOTO.stat().st_size
    arr = load_rgb(PHOTO)
    h, w, _ = arr.shape
    print(f"Input: {PHOTO.name} ({w}x{h} = {arr.size/1e6:.1f} MB raw | {orig_bytes/1e6:.2f} MB JPEG)")

    # 1. Extract real semantic JSON description using BLIP on MPS!
    t0 = time.time()
    print("Loading BLIP captioner...")
    blip_proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_mod = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
    pil_512 = Image.fromarray(arr).resize((512, int(512 * h / w)), Image.Resampling.LANCZOS)
    b_in = blip_proc(pil_512, return_tensors="pt").to(device)
    with torch.no_grad():
        cap_ids = blip_mod.generate(**b_in, max_new_tokens=40, do_sample=False)
    caption = blip_proc.decode(cap_ids[0], skip_special_tokens=True)
    print(f"  BLIP JSON caption ({time.time()-t0:.2f}s): \"{caption}\"")
    del blip_mod
    if device.type == "mps":
        torch.mps.empty_cache()

    # 2. Create tiny ~28 KB structural anchor (99.4% smaller than JPEG, 99.96% smaller than raw!)
    anchor_bytes, (ow, oh) = encode_tiny_anchor(arr, max_dim=512, target_bytes=28000)
    rep_json = {
        "caption": caption,
        "width": ow,
        "height": oh,
        "anchor_bytes": len(anchor_bytes),
        "seed": 0,
    }
    json_bytes = len(json.dumps(rep_json).encode())
    tot_rep = len(anchor_bytes) + json_bytes
    print(f"  Total AI Representation: {tot_rep:,} B ({100*(1-tot_rep/orig_bytes):.2f}% smaller than JPEG | {100*(1-tot_rep/arr.size):.4f}% smaller than raw!)")

    small_arr = decode_image_bytes(anchor_bytes)
    pil_small = Image.fromarray(small_arr)

    # Compare at 2048px width (4x Swin2SR native output) against ground truth resized to 2048px!
    target_w = pil_small.width * 4
    target_h = pil_small.height * 4
    gt_2k = np.array(Image.fromarray(arr).resize((target_w, target_h), Image.Resampling.LANCZOS), dtype=np.uint8)

    # Decoder 1: Traditional Lanczos upscale
    lanczos_2k = np.array(pil_small.resize((target_w, target_h), Image.Resampling.LANCZOS), dtype=np.uint8)
    print(f"\n[Decoder 1] Lanczos baseline : PSNR = {psnr(gt_2k, lanczos_2k):.2f} dB")

    # Decoder 2: Swin2SR 4x Real-World Neural Super-Resolution on M5 Pro GPU!
    t1 = time.time()
    print("Loading Swin2SR 4x real-world neural decoder...")
    sr_proc = Swin2SRImageProcessor.from_pretrained("caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr")
    sr_mod = Swin2SRForImageSuperResolution.from_pretrained("caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr").to(device)
    swin_im = run_swin2sr(pil_small, sr_proc, sr_mod, device).resize((target_w, target_h), Image.Resampling.LANCZOS)
    swin_2k = np.array(swin_im, dtype=np.uint8)
    print(f"[Decoder 2] Swin2SR 4x AI    : PSNR = {psnr(gt_2k, swin_2k):.2f} dB ({time.time()-t1:.2f}s)")
    del sr_mod
    if device.type == "mps":
        torch.mps.empty_cache()

    # Decoder 3: SD-Turbo Deterministic (seed=0) Generative Diffusion guided by BLIP JSON + anchor!
    t2 = time.time()
    print("Loading SD-Turbo deterministic generative diffusion decoder...")
    pipe = AutoPipelineForImage2Image.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=torch.float16 if device.type == "mps" else torch.float32,
        variant="fp16" if device.type == "mps" else None,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    # SD-Turbo works best at 512-768px then Swin2SR or direct compare
    sd_w = (pil_small.width // 8) * 8
    sd_h = (pil_small.height // 8) * 8
    gen = torch.Generator(device="cpu").manual_seed(0)
    sd_out = pipe(
        prompt=f"{caption}, sharp high-resolution photograph, natural lighting, crisp details",
        image=pil_small.resize((sd_w, sd_h), Image.Resampling.LANCZOS),
        num_inference_steps=4,
        strength=0.30,
        guidance_scale=0.0,
        generator=gen,
    ).images[0]
    sd_2k = np.array(sd_out.resize((target_w, target_h), Image.Resampling.LANCZOS), dtype=np.uint8)
    print(f"[Decoder 3] SD-Turbo AI Gen  : PSNR = {psnr(gt_2k, sd_2k):.2f} dB ({time.time()-t2:.2f}s)")

    # Save 1:1 center crop comparison: Original | Lanczos 28KB | Swin2SR AI 28KB | SD-Turbo AI 28KB
    cy, cx = target_h // 2, target_w // 2
    half = 240
    strip = np.concatenate([
        gt_2k[cy-half:cy+half, cx-half:cx+half],
        lanczos_2k[cy-half:cy+half, cx-half:cx+half],
        swin_2k[cy-half:cy+half, cx-half:cx+half],
        sd_2k[cy-half:cy+half, cx-half:cx+half],
    ], axis=1)
    out_path = OUT_DIR / f"exp7_ai_99_compare_{PHOTO.stem}.png"
    Image.fromarray(strip).save(out_path)
    print(f"\nSaved 4-way visual comparison (Orig | Lanczos | Swin2SR AI | SD-Turbo AI) -> {out_path}")


if __name__ == "__main__":
    main()
