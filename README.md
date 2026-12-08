<p align="center">
  <img src="outputs/banner.png" alt="Super-Compressor Banner" width="100%" />
</p>

<p align="center">
  <a href="https://chrislaunches.com"><img src="https://img.shields.io/badge/Built%20by-Chris%20DeWeese-34d399?style=for-the-badge" alt="Built by Chris DeWeese" /></a>
  <a href="https://chrislaunches.com"><img src="https://img.shields.io/badge/Website-chrislaunches.com-38bdf8?style=for-the-badge" alt="chrislaunches.com" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-a78bfa?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Codecs-AV1%20%2B%20JPEG--XL-1e293b?style=for-the-badge" alt="AV1 + JPEG-XL" />
</p>

<p align="center">
  <strong>A corpus-level photo library compressor (<code>.scmp</code>), interactive Before/After web studio, and open first-principles compression research lab.</strong>
</p>

---

## What Is Super-Compressor?

Most image compressors look at **one photo at a time** and apply **one flat quality setting** to everything. **Super-Compressor** treats an entire folder of photos as a connected corpus:

- **Personal Corpus Dictionary:** Automatically deduplicates exact copies (`0 bytes`), aligns handheld burst shots to sub-pixel precision via FFT phase correlation (`burst_warp`), and links Day/Night same-scene pairs with compact `16×16` local relighting grids (`relight_grid`).
- **Psychovisual AV1 + Global Lagrange Water-Filling (`scmp99`):** Instead of using one fixed quality slider, a GPU rate-distortion optimizer allocates bits across your entire library—taking bytes from easy photos (like screenshots) and giving them to complex fine textures (like fur and foliage) to hit **≥99% reduction vs. raw pixels (`100×+`)** while maximizing **IEEE 5-scale MS-SSIM (`≥99%` visual match)**.
- **Bit-Exact Lossless (`lossless`):** Uses JPEG XL DCT-domain lossless transcoding for existing JPEGs (recompressing coefficients losslessly and stripping unused trailing HDR/MPF metadata while keeping **100% pixel-identical RGB**) plus JPEG XL modular lossless for PNGs and screenshots.
- **Interactive Web Studio (`super-compressor serve`):** Drag & drop photos, inspect a **1:1 pixel zoom Before/After slider**, run a live **8 Bit-Plane X-Ray** to see where entropy hides in your photos, inspect the per-photo JSON representation, and test full `.scmp` download/decompress round-trips.

---

## Architecture

```mermaid
flowchart LR
    Input["Photo Folder<br/>(HEIC / JPEG / PNG / WebP)"] --> Router["Smart Photo Router<br/>Signatures + Flatness + Gradients"]

    Router -->|"Exact Match"| Exact["exact_ref<br/>(0 bytes)"]
    Router -->|"Burst / Shift"| Burst["FFT Sub-Pixel Aligner<br/>(burst_warp JSON + residual)"]
    Router -->|"Day / Night Pair"| Relight["16x16 Local Relighting<br/>(relight_grid)"]
    Router -->|"Unique Anchor"| Mode{"Mode"}

    Mode -->|"scmp99 (Default)"| WF["Global Lagrange Water-Filling<br/>Psychovisual AV1 (tune=ssim+QM / tune=iq)<br/>Optimized on GPU for MS-SSIM"]
    Mode -->|"lossless"| JXL["JPEG XL Lossless<br/>DCT Transcoding (JPG) + Modular (PNG)"]

    Exact & Burst & Relight & WF & JXL --> Archive[("Single .scmp Archive<br/>JSON Manifest + Personal Dictionary")]
    Archive --> Decode["Deterministic Decoder<br/>(temperature = 0)"]
```

---

## Honest Benchmarks

Tested on a 13-photo mixed library of full-resolution 12–24 MP smartphone JPEGs and PNG screenshots (`543.3 MB` uncompressed RGB pixels / `40.0 MB` original files on disk):

| Mode | `.scmp` Size | Smaller vs. Raw Pixels | Smaller vs. Original Files | Visual Fidelity |
| :--- | :---: | :---: | :---: | :--- |
| **`scmp99`** *(Visually Near-Lossless)* | **`5.32 MB`** | **`99.02%` (`102×`)** | **`86.7%` (`7.5×`)** | **`99.16%` MS-SSIM** (`39.3 dB`) |
| **`lossless`** *(100% Pixel-Exact)* | **`27.51 MB`** | **`94.94%` (`20×`)** | **`31.2%`** *(up to `75%` on PNG screenshots)* | **`100.0%` bit-exact pixels** |

> **Full scientific transparency:** Smartphone cameras already perform ~92% lossy JPEG compression at capture time, so `lossless` mode squeezes an additional ~31% losslessly out of existing JPEGs/PNGs. On never-compressed camera RAW sensor dumps, true bit-exact lossless compression is physically bounded by camera shot noise (~50–70%), explored in detail in [RESEARCH_REPORT.md](RESEARCH_REPORT.md).

---

## Interactive Web Playground

Launch the local studio UI with a single command and open **http://127.0.0.1:8787**:

- **Drag & Drop Compression** (HEIC, JPEG, PNG, WebP) or load the built-in 12-photo **Dictionary Demo** (bursts + Day/Night relighting + duplicates + receipts) in 1 click.
- **1:1 Pixel Zoom Before/After Slider** to compare original pixels against `.scmp` reconstructions side-by-side.
- **8 Bit-Plane X-Ray** visualizing Bit 7 (coarse shapes) down to Bit 0 (sensor noise static) with per-plane compressibility bars.
- **Full `.scmp` Round-Trip:** Download the single `.scmp` file, switch to **Decompress `.scmp` → Photos**, drop it back in, and reconstruct every photo deterministically.

---

## Visual Experiments Gallery

Included in `outputs/` from our open research lab:

| Corpus Object-Layer Dictionary (`exp4`) | 2D Gaussian Splats vs. SIREN Neural Weights vs. WebP (`exp5`) |
| :---: | :---: |
| ![Object-Layer Dictionary Gallery](outputs/library_layers_gallery.png) | ![Splats vs SIREN vs WebP](outputs/compare_Orig_Splats_SIREN_WebP.png) |
| *Original (with noise + novel unmodeled objects) · Pure JSON+Dict · Dict+Novel Patch (`99.01%` amortized at N=1,000)* | *Left → Right: Original · 2D Gaussian Splats · SIREN Quantized NN Weights · WebP (byte-matched)* |

---

## Quick Start

Requires **Python 3.10+**. Runs on Apple Silicon (`MPS`), CUDA, or CPU.

```bash
git clone https://github.com/chrisdeweese/super-compressor.git
cd super-compressor

# Install with uv (recommended) or pip
uv venv && source .venv/bin/activate
uv pip install -e .

# Launch the interactive web studio -> http://127.0.0.1:8787
super-compressor serve
```

> **Tip:** Set `SCMP_PRESET_DIR=/path/to/photos` before starting `super-compressor serve` to add a 1-click folder preset button in the UI.

### CLI Commands

```bash
# Compress a folder of photos into a single .scmp archive (default: scmp99)
super-compressor encode /path/to/photos -o library.scmp

# Compress in 100% bit-exact pixel-lossless mode
super-compressor encode /path/to/photos -o library_exact.scmp --mode lossless

# Decode a .scmp archive back to PNGs and verify pixel/MS-SSIM accuracy
super-compressor decode library.scmp -o ./restored --verify-dir /path/to/photos

# Benchmark scmp99 and lossless modes side-by-side on any folder
super-compressor benchmark /path/to/photos

# Run automated round-trip tests
python -m unittest discover -s tests -v
```

---

## Open Research Lab (`experiments/`)

All 10 first-principles and ML experiments that led to this architecture are included and runnable—see [RESEARCH_REPORT.md](RESEARCH_REPORT.md) for full findings:

| Script | What It Tests |
| :--- | :--- |
| [`exp1_first_principles.py`](experiments/exp1_first_principles.py) | Quantum shot-noise floor, sub-pixel alignment sensitivity (`0.25 px` drift = 35× residual), and noise-floor deadzones |
| [`exp2_real_photos.py`](experiments/exp2_real_photos.py) | Real-photo 3-layer frequency anatomy (`73%` high-frequency cliff), Light→Dark relighting, and NumPy 2D Gaussian Splatting |
| [`exp3_conditional_arithmetic.py`](experiments/exp3_conditional_arithmetic.py) | Verified 32-bit integer range coder with causal MED + Dictionary adaptive probability blending |
| [`exp4_object_layers_and_dictionary.py`](experiments/exp4_object_layers_and_dictionary.py) | Honest corpus amortization curve (`N = 1 → 1,000` photos) with shared photographic objects & novel patches |
| [`exp5_gpu_neural_codecs.py`](experiments/exp5_gpu_neural_codecs.py) | PyTorch 2D Gaussian Splatting vs. SIREN Implicit Neural Representations (`COIN`) vs. Causal Neural Lossless MLP |
| [`exp6_ocr_layers_and_100gb_budget.py`](experiments/exp6_ocr_layers_and_100gb_budget.py) | Semantic JSON text/receipt layer (`99.92%` bit-exact) & full 100 GB photo-library storage budget model |
| [`exp7_real_ai_99_codec.py`](experiments/exp7_real_ai_99_codec.py) | Local GPU BLIP captioning + Swin2SR 4× Transformer SR vs. SD-Turbo (`seed=0`) Diffusion at `~28 KB` (`99.4%` vs JPEG) |
| [`loop_99x_optimizer.py`](experiments/loop_99x_optimizer.py) | Full-res GPU SSIM shootout across WebP, JPEG XL, AVIF, and Global Lagrange Water-Filling |
| [`loop2_cross_domain_breakthrough.py`](experiments/loop2_cross_domain_breakthrough.py) | Optical mipmap scaling, bilateral noise pre-filtering, and `2 KB` per-photo Micro-LoRA GPU restoration shaders |
| [`loop3_psycho_av1_99x.py`](experiments/loop3_psycho_av1_99x.py) | Psychovisual AV1 (`tune=ssim+QM` & `tune=iq`) + water-filling achieving `102×` vs raw at `99.2%` MS-SSIM |

---

## Author

Created by **Chris DeWeese** — **[chrislaunches.com](https://chrislaunches.com)**

## License

MIT License — see [LICENSE](LICENSE).
