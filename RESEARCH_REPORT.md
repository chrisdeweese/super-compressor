# Super-Compressor Research Report

First-principles investigation into corpus-level photo compression, lossless entropy bounds, generative/neural codecs, and psychovisual rate-distortion optimization.

---

## Executive Summary

Across 10 runnable experiments in [`experiments/`](experiments/)—spanning information theory, 32-bit range coding, object-layer library amortization, 2D Gaussian Splatting, SIREN implicit neural networks, causal neural lossless MLPs, local GPU Vision-Language + Diffusion/Super-Resolution models, JPEG XL DCT transcoding, and psychovisual AV1 water-filling—we established clear empirical bounds:

| Compression Regime | Tested on 13 Real 12–24 MP Photos (`543.3 MB` Raw / `40.0 MB` Files) | Pixel / Visual Fidelity | Notes |
| :--- | :---: | :--- | :--- |
| **Bit-Exact Lossless (`lossless`)** | **`27.51 MB`** (`94.94%` vs raw / **`31.2%` smaller than JPG/PNG**) | **100% pixel-identical** | JPEG XL DCT lossless transcoding + JXL modular for PNGs (up to `75%` smaller than PNG). Second-pass `zstd-19`/`brotli-9`/`lzma-6` yields `<0.02%` further savings. |
| **Visually Near-Lossless (`scmp99`)** | **`5.32 MB`** (**`99.02%` vs raw = `102×`** / **`86.7%` smaller than JPG/PNG**) | **`99.16%` MS-SSIM** (`39.3 dB`) | Psychovisual AV1 (`tune=ssim+QM` & `tune=iq`) + Global Lagrange Water-Filling + Corpus Dictionary. |
| **True Camera RAW Bit-Exact Limit** | `~50–70%` vs raw | **100% bit-identical** | Bounded by camera photon shot noise (`~2–3 bpd` in lower bit-planes). |
| **Extreme AI 99% vs. JPEGs (`~28 KB`/photo)** | `~0.4 MB` (`99.0%` vs JPG / `99.93%` vs raw) | `27.2 dB` (Swin2SR) / `18.5 dB` (SD-Turbo) | Neural SR sharpens cleanly; generative diffusion hallucinates micro-details. |

---

## Experiment Log

### 1. First-Principles Physical Walls (`experiments/exp1_first_principles.py`)
- **Zero-noise deterministic world:** `99.83%` bit-exact lossless (`340 B/image` amortized across 1,000 scenes).
- **Sub-pixel alignment wall:** Shifting a predicted object by `0.25 px` inflates exact lossless residuals **35×**.
- **Quantum sensor noise wall:** Even an omniscient `0.00 px` predictor hits a `3.07 bpd` floor under `σ = 2.0` sensor noise (capping bit-exact raw compression at `61.6%`).
- **Signal-lossless deadzone (`±6` on `σ = 2.0`):** Jumps back to `99.38%` while improving PSNR vs. the clean underlying scene from `42.0 dB → 60.3 dB`.

### 2. Real-Photo Entropy, Alignment & 2D Gaussian Splatting (`experiments/exp2_real_photos.py`)
- **3-layer lossless anatomy:** On real photos, `67%–74%` of lossless bytes live in the full-resolution `1×` high-frequency layer; low-resolution layout (`1/8` scale) is only `~2%`.
- **The "Almost-Right Trap":** Naive pixel subtraction (`orig - pred`) on an imperfectly aligned (`1.9 px`) or differently lit (`27 dB`) dictionary reference *increases* lossless entropy due to double edges. Sub-pixel alignment fixes it completely (`99.43%` signal-lossless / `99.98%` zero-noise exact on bursts).
- **2D Gaussian Splatting (`GaussianImage`):** Beats JPEG at `98.9%` reduction (`531 B`, `25.6 dB` vs JPEG `922 B`, `22.8 dB`), but single-image WebP lossy outperforms pure 2D splats (`534 B`, `30.5 dB`).

### 3. Conditional Probability Coding (`experiments/exp3_conditional_arithmetic.py`)
- Built a verified **32-bit integer range encoder/decoder** (`exact_match=True`, `+1.48%` overhead over theoretical Shannon entropy) with causal adaptive blending between local MED spatial prediction and dictionary deltas.
- Eliminated the naive-subtraction blowup completely (`146.9 KB → 87.1 KB`, beating PNG `119.3 KB` by `27%`).

### 4. Corpus Object-Layer Dictionary Amortization (`experiments/exp4_object_layers_and_dictionary.py`)
Tested an honest library archive counting every byte of a `318 KB` shared Personal Dictionary + `240 B` `zstd`-JSON layer graphs + `σ = 1.5` noise + unmodeled novel objects:
- `N = 1`: `-7.0%` (dictionary overhead)
- `N = 20`: `93.81%`
- `N = 1,000`: **`99.01%`** (`44.7 dB` with novel objects patched automatically) / **`99.82%`** clean bit-exact / **`66.24%`** noisy bit-exact (vs. `50.75%` standalone WebP-LL).

### 5. PyTorch Neural Compression Shootout (`experiments/exp5_gpu_neural_codecs.py`)
- **2D Gaussian Splatting (`K=96..650`):** Beats JPEG at `99%` raw (`787 B`, `26.4 dB`), trails WebP (`784 B`, `31.1 dB`).
- **SIREN Implicit Neural Representation (`COIN`):** Compresses images into `1–13 KB` of quantized `int8` network weights (`22.6–27.8 dB`).
- **Causal Residual Neural Lossless Entropy Model:** Conditioning a tiny causal MLP on a Light→Dark reference photo saved `+4.3%` to `+7.9%` lossless bits across all 4 real scene pairs, beating PNG by `~25%`.

### 6. Semantic Text/UI Layer & Systems Budget (`experiments/exp6_ocr_layers_and_100gb_budget.py`)
- **Semantic JSON Text/UI Layer (`512×512` receipt = `786 KB` raw):** `625 B` (`99.921%` reduction, **100% bit-exact** — `15.4×` smaller than WebP-LL and `23×` smaller than blurry JPEG Q20).

### 7. Local GPU AI 99% Codec (`experiments/exp7_real_ai_99_codec.py`)
Tested on Apple Silicon MPS (`28 KB` representation = `99.4%` smaller than a `4.79 MB` 24 MP JPEG):
- **BLIP Vision-Language** extracted semantic JSON captions cleanly in ~2s.
- **Swin2SR 4× Transformer SR** beat traditional Lanczos (`27.21 dB` vs `26.50 dB`) with crisp, faithful edges and zero hallucination.
- **SD-Turbo (`seed=0`) Diffusion** produced sharp textures but hallucinated altered micro-objects (`18.53 dB`), illustrating why generative diffusion is perceptual/semantic rather than pixel-faithful.

### 8. Optimization Loops 1–3 (`experiments/loop_99x_optimizer.py`, `loop2_cross_domain_breakthrough.py`, `loop3_psycho_av1_99x.py`)
- Swept WebP, JPEG XL, and AV1 (`libaom`) at `<= 1.0%` raw pixels across all 13 real 12–24 MP photos, plus optical mipmap scaling, GPU bilateral micro-denoising, and a `2 KB` per-photo Micro-LoRA neural restoration shader.
- **Winning architecture (`super_compressor/engine.py`):** Combining **Personal Dictionary routing** + **content-aware Psychovisual AV1 (`tune=ssim + QM + AQ` vs. `tune=iq`)** + **Global Lagrange Water-Filling bit allocation** achieved **`99.02%` smaller than raw (`102.1×`) / `86.7%` smaller than original iPhone JPEGs** at **`99.16%` MS-SSIM (`39.3 dB`)**.
