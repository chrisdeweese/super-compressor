"""CLI entrypoint for Super-Compressor."""

from __future__ import annotations

import argparse
import io
import math
import shutil
import tempfile
from pathlib import Path

from PIL import Image

from .core import SUPPORTED_EXTS, encode_webp, load_rgb
from .engine import decode_library, encode_library, verify_reconstruction
from .web import run_server


def _fmt_bytes(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f} MB"
    if n >= 1_000:
        return f"{n / 1_000:.1f} KB"
    return f"{n} B"


def cmd_encode(args: argparse.Namespace) -> None:
    stats = encode_library(
        input_dir=Path(args.input_dir),
        archive_path=Path(args.output),
        mode=args.mode,
    )
    red_raw = 100.0 * (1.0 - stats.archive_bytes / max(1, stats.raw_bytes))
    red_src = 100.0 * (1.0 - stats.archive_bytes / max(1, stats.source_file_bytes))
    print(f"Encoded {stats.photo_count} photos -> {args.output} in {stats.elapsed_sec:.2f}s")
    print(f"  Raw RGB pixels : {_fmt_bytes(stats.raw_bytes)}")
    print(f"  Source files   : {_fmt_bytes(stats.source_file_bytes)}")
    print(f"  .scmp archive  : {_fmt_bytes(stats.archive_bytes)} ({red_raw:.2f}% vs raw | {red_src:+.2f}% vs source)")
    print(f"  Router split   : {stats.strategy_counts}")


def cmd_decode(args: argparse.Namespace) -> None:
    reconstructed = decode_library(Path(args.archive), Path(args.output_dir))
    print(f"Decoded {len(reconstructed)} photos -> {args.output_dir}")
    if args.verify_dir:
        v = verify_reconstruction(Path(args.verify_dir), reconstructed)
        p_str = "inf (EXACT)" if math.isinf(v["avg_finite_psnr"]) else f"{v['avg_finite_psnr']:.2f} dB"
        print(
            f"  Verified vs {args.verify_dir}: exact={v['exact_matches']}/{v['total']} | "
            f"MS-SSIM={v['avg_ms_ssim']*100:.2f}% | avg_PSNR={p_str}"
        )


def cmd_benchmark(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    paths = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
    if not paths:
        raise FileNotFoundError(f"No supported images found in {input_dir}")

    raw_tot = 0
    src_tot = 0
    webp_ll_tot = 0
    for p in paths:
        arr = load_rgb(p)
        raw_tot += arr.size
        src_tot += p.stat().st_size
        webp_ll_tot += len(encode_webp(arr, lossless=True, quality=60, method=2))

    print("=" * 94)
    print(f"SUPER-COMPRESSOR BENCHMARK ({len(paths)} photos in {input_dir})")
    print("=" * 94)
    print(f"  Raw RGB pixels        : {_fmt_bytes(raw_tot):>10}  (0.00% vs raw)")
    print(f"  Original files on disk: {_fmt_bytes(src_tot):>10}  ({100*(1-src_tot/raw_tot):.2f}% vs raw)")
    print(f"  Standalone WebP-LL    : {_fmt_bytes(webp_ll_tot):>10}  ({100*(1-webp_ll_tot/raw_tot):.2f}% vs raw)")
    print()

    tmp_dir = Path(tempfile.mkdtemp(prefix="scmp_bench_"))
    try:
        print(f"{'Mode':<12} | {'Archive':>9} | {'vs Raw':>8} | {'vs Orig':>9} | {'Exact':>6} | {'MS-SSIM':>8} | {'PSNR':>11} | {'Time':>5}")
        print("-" * 94)
        for mode in ("scmp99", "lossless"):
            arch = tmp_dir / f"lib_{mode}.scmp"
            out = tmp_dir / f"dec_{mode}"
            stats = encode_library(input_dir, arch, mode=mode)
            reconstructed = decode_library(arch, out)
            v = verify_reconstruction(input_dir, reconstructed)

            vs_raw = 100.0 * (1.0 - stats.archive_bytes / max(1, raw_tot))
            vs_src = 100.0 * (1.0 - stats.archive_bytes / max(1, src_tot))
            p_str = "inf (EXACT)" if math.isinf(v["avg_finite_psnr"]) else f"{v['avg_finite_psnr']:.1f} dB"
            print(
                f"{mode:<12} | {_fmt_bytes(stats.archive_bytes):>9} | {vs_raw:>7.2f}% | {vs_src:>+8.1f}% | "
                f"{v['exact_matches']:>2}/{v['total']:<3} | {v['avg_ms_ssim']*100:>7.2f}% | {p_str:>11} | {stats.elapsed_sec:>4.1f}s"
            )
            print(f"   router -> {stats.strategy_counts}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("=" * 94)


def main() -> None:
    parser = argparse.ArgumentParser(prog="super-compressor", description="Super-Compressor Photo Library Archive CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode", help="Encode a folder of photos into a single .scmp archive")
    p_enc.add_argument("input_dir", help="Directory containing photos")
    p_enc.add_argument("-o", "--output", required=True, help="Output .scmp archive path")
    p_enc.add_argument("--mode", choices=["scmp99", "lossless"], default="scmp99", help="Compression mode (default: scmp99)")
    p_enc.set_defaults(func=cmd_encode)

    p_dec = sub.add_parser("decode", help="Decode a .scmp archive back into full-resolution photos")
    p_dec.add_argument("archive", help="Path to .scmp archive")
    p_dec.add_argument("-o", "--output-dir", required=True, help="Directory to write reconstructed PNGs")
    p_dec.add_argument("--verify-dir", help="Optional original photo directory for pixel/MS-SSIM verification")
    p_dec.set_defaults(func=cmd_decode)

    p_bench = sub.add_parser("benchmark", help="Benchmark scmp99 and lossless modes on a photo folder")
    p_bench.add_argument("input_dir", help="Directory containing photos")
    p_bench.set_defaults(func=cmd_benchmark)

    p_web = sub.add_parser("serve", help="Launch the interactive Super-Compressor Studio web playground")
    p_web.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=8787, help="Port to listen on (default: 8787)")
    p_web.set_defaults(func=lambda a: run_server(host=a.host, port=a.port))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
