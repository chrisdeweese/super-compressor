# Super-Compressor

A corpus-level photo library compression engine (`.scmp`), interactive web playground, and open research lab exploring the limits of image compression.

## Highlights

- **Psychovisual AV1 + Global Lagrange Water-Filling (`scmp99`):** Solves a library-wide rate-distortion budget on GPU (Apple Silicon MPS / CPU), allocating bits where they buy the highest MS-SSIM gain per kilobyte instead of applying a flat quality setting to every photo.
- **Personal Corpus Dictionary:** Automatically detects exact duplicates (`0 B`), aligns handheld bursts to sub-pixel precision via FFT phase correlation (`burst_warp`), and links Day/Night same-scene pairs with compact `16×16` local relighting grids (`relight_grid`).
- **Bit-Exact Lossless (`lossless`):** Uses JPEG XL DCT-domain lossless transcoding for existing JPEGs (stripping redundant trailing MPF/HDR metadata while keeping 100% pixel-exact RGB) and JPEG XL modular lossless for PNGs/screenshots.
- **Interactive Web Playground (`super-compressor serve`):** Drag & drop photos, inspect a 1:1 Before/After comparison slider, explore all 8 bit-planes in the **Bit-Plane X-Ray**, inspect the per-photo JSON representation, and test full `.scmp` download/decompress round-trips.

## Honest Benchmarks

Tested on a 13-photo mixed set of full-resolution 12–24 MP smartphone JPEGs and PNG screenshots (`543.3 MB` uncompressed RGB pixels / `40.0 MB` original files on disk):

| Mode | `.scmp` Archive | Smaller vs. Raw Pixels | Smaller vs. Original Files | Visual Match |
| :--- | :---: | :---: | :---: | :--- |
| **`scmp99`** *(Visually Near-Lossless)* | **`5.32 MB`** | **`99.02%` (`102×`)** | **`86.7%` (`7.5×`)** | **`99.16%` MS-SSIM** (`39.3 dB`) |
| **`lossless`** *(100% Bit-Exact Pixels)* | **`27.51 MB`** | **`94.94%` (`20×`)** | **`31.2%`** *(up to `75%` on PNG screenshots)* | **`100.0%` pixel-identical** |

> **Note on lossless limits:** Smartphone JPEGs already perform ~92% lossy compression at capture time; our `lossless` mode achieves an additional ~31% pixel-exact reduction on existing JPEGs/PNGs. On never-compressed camera RAW sensor data, true bit-exact lossless compression is bounded by sensor shot noise (~50–70%), as documented in [RESEARCH_REPORT.md](RESEARCH_REPORT.md).

## Quick Start

Requires Python 3.10+.

```bash
# Install with uv (recommended) or pip
uv venv && source .venv/bin/activate
uv pip install -e .

# Launch the interactive web playground at http://127.0.0.1:8787
super-compressor serve
```

Optionally set `SCMP_PRESET_DIR=/path/to/photos` before running `super-compressor serve` to add a 1-click folder button in the UI.

### CLI Usage

```bash
# Compress a folder of photos into a single .scmp archive (default: scmp99)
super-compressor encode /path/to/photos -o library.scmp

# Or use 100% bit-exact lossless mode
super-compressor encode /path/to/photos -o library_exact.scmp --mode lossless

# Decode back to full-resolution PNGs and verify against originals
super-compressor decode library.scmp -o ./restored --verify-dir /path/to/photos

# Run a side-by-side benchmark on any photo folder
super-compressor benchmark /path/to/photos
```

## Project Structure

```text
super-compressor/
├── super_compressor/    # Core .scmp engine, router, CLI, and web playground
│   ├── core.py          # Archive container, JPEG-XL/WebP/residual helpers
│   ├── router.py        # Signatures, FFT burst alignment, local relighting grid
│   ├── engine.py        # Global water-filling AV1 + JXL lossless encoder/decoder
│   ├── web.py           # Zero-dependency local HTTP playground server
│   ├── cli.py           # CLI entrypoint (encode / decode / benchmark / serve)
│   └── static/          # Interactive Before/After + Bit-Plane X-Ray UI
├── experiments/         # First-principles & ML research scripts (exp1–exp7, loops 1–3)
├── outputs/             # Non-personal visual comparisons from experiments
├── tests/               # End-to-end round-trip verification tests
├── RESEARCH_REPORT.md   # Full summary of all experiments & information-theory findings
└── pyproject.toml
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
