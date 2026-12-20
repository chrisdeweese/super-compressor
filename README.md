<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <img src="assets/banner-light.png" alt="Super-Compressor: 13 images, 40 MB of original files. 5.32 MB with lossy scmp99 or 27.51 MB with lossless compression." width="100%">
</picture>

<p>
  <a href="https://github.com/chrisdeweese/super-compressor/actions/workflows/tests.yml"><img src="https://github.com/chrisdeweese/super-compressor/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-555?style=flat-square" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-555?style=flat-square" alt="Python 3.10 or later">
  <img src="https://img.shields.io/badge/runs%20on-MPS%20%C2%B7%20CUDA%20%C2%B7%20CPU-555?style=flat-square" alt="Runs on Apple Silicon, CUDA or CPU">
</p>

Super-Compressor packs a folder of photos into one `.scmp` archive on your machine. It stores exact duplicates once and shares data between similar shots in a burst.

**40 MB of original files → 5.32 MB** on the [13-image benchmark](#benchmark). The default `scmp99` mode is lossy. Choose `lossless` to preserve every decoded RGB pixel.

## Install

Use Python 3.10 or later and Git. The compressor runs on CPU, Apple Silicon (MPS) or CUDA. GitHub Actions tests Python 3.11 on CPU.

```bash
git clone https://github.com/chrisdeweese/super-compressor.git
cd super-compressor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
super-compressor serve
```

On Windows, use `py -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1` in PowerShell.

Open [127.0.0.1:8787](http://127.0.0.1:8787) and load the built-in demo to try it without your own photos. Press Ctrl+C in the terminal to stop the server.

## The studio

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/studio-dark.png">
  <img src="assets/studio-light.png" alt="The studio after compressing the 12-photo demo: a 33.2 KB .scmp file, 99.27% smaller than raw pixels, 98.03% visual match." width="100%">
</picture>

The studio runs on your machine and nothing is uploaded anywhere.

- **Compress.** Drop photos (HEIC, JPEG, PNG, WebP), type a folder path, or load the 12-photo demo, which has bursts, day and night pairs, a duplicate and 2 receipts.
- **Compare.** Drag the split across a photo to see the original and the `.scmp` version side by side, at 1:1 pixels or whole.
- **Bit planes.** See all 8 bits of a photo's green channel. Bit 7 holds the shapes. Bit 0 is mostly sensor noise and barely compresses.
- **Round trip.** Download the `.scmp` file, switch to Decompress, drop it back in, and every photo is rebuilt.

Set `SCMP_PRESET_DIR=/path/to/photos` before `super-compressor serve` to get a one-press button for that folder.

## Command line

```bash
# Compress a folder into one .scmp file (scmp99 by default)
super-compressor encode ~/Pictures/Lisbon -o lisbon.scmp

# Keep every pixel identical
super-compressor encode ~/Pictures/Lisbon -o lisbon-lossless.scmp --mode lossless

# Rebuild the photos as PNGs and check them against the originals
super-compressor decode lisbon-lossless.scmp -o ./restored --verify-dir ~/Pictures/Lisbon

# Run both modes on a folder and compare
super-compressor benchmark ~/Pictures/Lisbon
```

## How it works

```mermaid
flowchart LR
    Input["Photo folder<br/>HEIC, JPEG, PNG, WebP"] --> Router["Router<br/>signatures, flatness, gradients"]

    Router -->|"Exact copy"| Exact["exact_ref<br/>0 bytes"]
    Router -->|"Burst shot"| Burst["burst_warp<br/>sub-pixel shift + residual"]
    Router -->|"Day and night pair"| Relight["relight_grid<br/>16×16 light map"]
    Router -->|"Unique photo"| Mode{"Mode"}

    Mode -->|"scmp99"| WF["AV1, tuned for MS-SSIM<br/>bytes shared across the library"]
    Mode -->|"lossless"| JXL["JPEG XL lossless<br/>JPEG transcode or pixels"]

    Exact & Burst & Relight & WF & JXL --> Archive[("One .scmp file<br/>manifest + photo dictionary")]
    Archive --> Decode["Decoder<br/>same output every time"]
```

1. **A dictionary of your own photos.** Exact copies are stored as a reference. Burst shots are aligned to one anchor photo with FFT phase correlation, to a fraction of a pixel, and only the difference is kept. A day and night shot of the same scene keeps one photo plus a 16×16 grid of light changes.
2. **One byte budget for the whole library.** `scmp99` does not use one quality setting for every photo. It gives the library a budget of 0.98% of its raw size, then a GPU rate-distortion search spends it where MS-SSIM gains most: fewer bytes for easy photos like screenshots, more for hard ones like fur and foliage.
3. **AV1 tuned for how people see.** Anchor photos are encoded with AV1 using `tune=ssim` with quantization matrices, or `tune=iq` for fine texture.
4. **Lossless that stays lossless.** In `lossless` mode, existing JPEGs are transcoded to JPEG XL at the DCT level, which keeps every decoded pixel identical while dropping unused trailing data. PNGs and screenshots use JPEG XL's modular lossless mode.

## Benchmark

The [research report](RESEARCH_REPORT.md) measured 13 images (12 to 24 MP). The original JPEG and PNG files occupied **40.0 MB on disk**.

| Mode | Archive | Space saved on disk | Reconstruction |
| :--- | ---: | ---: | :--- |
| `scmp99` (default, lossy) | **5.32 MB** | **86.7%** | 99.16% MS-SSIM, 39.3 dB PSNR |
| `lossless` | 27.51 MB | 31.2% | Identical RGB pixels |

**Why 102×?** Decoding the same files into uncompressed RGB pixels takes 543.3 MB. That is 102× the size of the 5.32 MB archive. The files you actually store are 7.5× its size.

MS-SSIM measures visual similarity, not the percentage of identical pixels. Lossless mode restores pixels to PNGs, not the original file bytes or metadata. Keep your originals until you have verified the results.

Results depend on your mix of photos. Run `super-compressor benchmark ~/Pictures/Lisbon` with your own folder to compare both modes against the files on disk and the decoded pixels.

## Research lab

The 10 experiments that led to this design are in [`experiments/`](experiments/) and all of them run. Findings are in [RESEARCH_REPORT.md](RESEARCH_REPORT.md).

| Script | What it measures |
| :--- | :--- |
| [`exp1_first_principles.py`](experiments/exp1_first_principles.py) | The shot-noise floor, and how sensitive alignment is: 0.25 px of drift makes the residual 35× larger |
| [`exp2_real_photos.py`](experiments/exp2_real_photos.py) | Where a real photo's bytes sit by frequency (73% in high frequencies), light-to-dark relighting, and 2D Gaussian splatting in NumPy |
| [`exp3_conditional_arithmetic.py`](experiments/exp3_conditional_arithmetic.py) | A verified 32-bit range coder with MED prediction blended with dictionary probabilities |
| [`exp4_object_layers_and_dictionary.py`](experiments/exp4_object_layers_and_dictionary.py) | How a shared dictionary pays off from 1 to 1,000 photos, including objects it has never seen |
| [`exp5_gpu_neural_codecs.py`](experiments/exp5_gpu_neural_codecs.py) | PyTorch 2D Gaussian splatting against SIREN neural representations (COIN) and a causal lossless MLP |
| [`exp6_ocr_layers_and_100gb_budget.py`](experiments/exp6_ocr_layers_and_100gb_budget.py) | Storing receipt text as JSON (99.92% bit-exact) and a storage budget for a 100 GB library |
| [`exp7_real_ai_99_codec.py`](experiments/exp7_real_ai_99_codec.py) | BLIP captions with Swin2SR 4× upscaling against SD-Turbo diffusion at about 28 KB per photo |
| [`loop_99x_optimizer.py`](experiments/loop_99x_optimizer.py) | Full-resolution SSIM comparison of WebP, JPEG XL, AVIF and library-wide byte sharing |
| [`loop2_cross_domain_breakthrough.py`](experiments/loop2_cross_domain_breakthrough.py) | Mipmap scaling, bilateral noise filtering, and 2 KB per-photo restoration networks |
| [`loop3_psycho_av1_99x.py`](experiments/loop3_psycho_av1_99x.py) | Tuned AV1 plus library-wide byte sharing, which reached 102× relative to raw RGB at 99.2% MS-SSIM |

| Object-layer dictionary (`exp4`) | Splats, SIREN and WebP at the same size (`exp5`) |
| :---: | :---: |
| ![Original, dictionary only, and dictionary plus a patch for new objects](outputs/library_layers_gallery.png) | ![Left to right: original, 2D Gaussian splats, SIREN network weights, WebP](outputs/compare_Orig_Splats_SIREN_WebP.png) |
| Original, dictionary only, dictionary plus a patch for new objects. 99.01% smaller per photo at 1,000 photos. | Left to right: original, 2D Gaussian splats, SIREN network weights, WebP. |

## Contributing

Fork the repository, follow [Install](#install) with your fork’s URL, and create a branch for your change. Add a regression test for a bug fix, then run the same round-trip tests as [GitHub Actions](https://github.com/chrisdeweese/super-compressor/actions/workflows/tests.yml):

```bash
python -m unittest discover -s tests -v
```

Open a pull request against `main` with the change and test results. For compression changes, include before and after archive sizes, source file sizes, and quality scores on the same images. No need to share private photos.

If Super-Compressor saved you space, a star helps other photographers find it.

## Author

Made by Chris DeWeese · [chrislaunches.com](https://chrislaunches.com)

The studio borrows its look from juice, Chris's design system.

## License

MIT. See [LICENSE](LICENSE).
