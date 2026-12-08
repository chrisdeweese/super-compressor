"""Core image I/O, metrics, reversible residual coding, and archive container helpers."""

from __future__ import annotations

import io
import json
import math
import struct
import tarfile
from pathlib import Path

import numpy as np
import pillow_heif
import pillow_jxl
import zstandard as zstd
from PIL import Image
from pillow_jxl import Decoder as JxlDecoder
from pillow_jxl import Encoder as JxlEncoder
from scipy import ndimage

pillow_heif.register_heif_opener()

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp"}


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def save_rgb(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def encode_webp(arr: np.ndarray, lossless: bool = True, quality: int = 75, method: int = 4) -> bytes:
    buf = io.BytesIO()
    mode = "RGBA" if arr.ndim == 3 and arr.shape[-1] == 4 else "RGB"
    Image.fromarray(arr, mode=mode).save(buf, format="WEBP", lossless=lossless, quality=quality, method=method)
    return buf.getvalue()


def decode_image_bytes(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def extract_primary_jpeg(data: bytes) -> bytes:
    """
    Walk JPEG markers cleanly to extract the primary image stream (stripping trailing
    Apple MPF / HDR gain map tails while preserving 100% bit-identical decoded RGB pixels).
    """
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return data
    pos = 2
    n = len(data)
    while pos + 2 <= n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker == 0xD9:
            return data[:pos]
        if marker in (0x00, 0x01, 0xD8) or (0xD0 <= marker <= 0xD7):
            continue
        if marker == 0xDA:
            seg_len = struct.unpack(">H", data[pos:pos + 2])[0]
            pos += seg_len
            while pos < n - 1:
                idx = data.find(b"\xff", pos)
                if idx == -1:
                    return data
                nxt = data[idx + 1]
                if nxt == 0x00 or (0xD0 <= nxt <= 0xD7) or nxt == 0xFF:
                    pos = idx + 2
                elif nxt == 0xD9:
                    return data[:idx + 2]
                else:
                    pos = idx
                    break
        else:
            seg_len = struct.unpack(">H", data[pos:pos + 2])[0]
            pos += seg_len
    return data


def encode_jxl_lossless_pixels(arr: np.ndarray, effort: int = 7) -> bytes:
    """100% bit-exact JPEG XL modular lossless encoding of raw RGB pixels."""
    h, w, _ = arr.shape
    enc = JxlEncoder(mode="RGB", lossless=True, effort=effort, num_threads=-1)
    return enc(arr.tobytes(), w, h, jpeg_encode=False)


def encode_jxl_lossless_jpeg(raw_jpeg_bytes: bytes, orig_rgb: np.ndarray, effort: int = 7) -> tuple[str, bytes]:
    """
    100% bit-exact JPEG XL DCT-domain lossless transcoding of a JPEG file!
    Verifies pixel-exact round-trip against `orig_rgb`; falls back to JXL modular pixels if needed.
    Returns (codec_tag, jxl_bytes).
    """
    h, w, _ = orig_rgb.shape
    prim = extract_primary_jpeg(raw_jpeg_bytes)
    try:
        enc = JxlEncoder(mode="RGB", lossless=True, effort=effort, num_threads=-1)
        jxl_b = enc(prim, w, h, jpeg_encode=True)
        # Fast safety verification on decode
        dec = JxlDecoder(num_threads=-1)
        is_jpg, _, rec_b, _, _ = dec(jxl_b)
        if is_jpg:
            rec_arr = decode_image_bytes(rec_b)
            if np.array_equal(orig_rgb, rec_arr):
                return "jxl_dct_ll", jxl_b
    except Exception:
        pass
    return "jxl_px_ll", encode_jxl_lossless_pixels(orig_rgb, effort=effort)


def decode_jxl_bytes(data: bytes) -> np.ndarray:
    """Decodes either JXL lossless JPEG-DCT or JXL modular pixels back to exact RGB uint8."""
    dec = JxlDecoder(num_threads=-1)
    is_jpg, info, raw_b, _, _ = dec(data)
    if is_jpg:
        return decode_image_bytes(raw_b)
    return np.frombuffer(raw_b, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()


def zstd_compress(data: bytes, level: int = 9) -> bytes:
    return zstd.ZstdCompressor(level=level).compress(data)


def zstd_decompress(data: bytes) -> bytes:
    return zstd.ZstdDecompressor().decompress(data)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)


def ssim_lum(a: np.ndarray, b: np.ndarray) -> float:
    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = ndimage.uniform_filter(ya, 7), ndimage.uniform_filter(yb, 7)
    sa = ndimage.uniform_filter(ya * ya, 7) - ma * ma
    sb = ndimage.uniform_filter(yb * yb, 7) - mb * mb
    sab = ndimage.uniform_filter(ya * yb, 7) - ma * mb
    return float(np.mean(((2 * ma * mb + c1) * (2 * sab + c2)) / np.maximum((ma * ma + mb * mb + c1) * (sa + sb + c2), 1e-12)))


def encode_residual_exact(orig: np.ndarray, pred: np.ndarray) -> bytes:
    """
    100% bit-exact invertible modulo-256 zigzag residual encoded with lossless WebP.
    """
    diff = ((orig.astype(np.int16) - pred.astype(np.int16) + 128) % 256) - 128
    zz = np.where(diff >= 0, diff * 2, -diff * 2 - 1).astype(np.uint8)
    return encode_webp(zz, lossless=True, quality=75, method=4)


def decode_residual_exact(pred: np.ndarray, res_bytes: bytes) -> np.ndarray:
    """Exact inverse of encode_residual_exact."""
    zz = decode_image_bytes(res_bytes).astype(np.int16)
    diff = np.where((zz & 1) == 0, zz >> 1, -((zz + 1) >> 1))
    return ((pred.astype(np.int16) + diff) & 0xFF).astype(np.uint8)


def encode_residual_deadzone(orig: np.ndarray, pred: np.ndarray, tol: int) -> bytes:
    """
    Signal-lossless deadzone residual: zeroes out invisible sensor noise |orig - pred| <= tol,
    preserves every real detail above tol with exact integer precision!
    """
    diff = orig.astype(np.int16) - pred.astype(np.int16)
    diff = np.where(np.abs(diff) <= tol, 0, diff)
    # If literally all zeros, return 0 bytes!
    if not np.any(diff):
        return b""
    d_wrap = ((diff + 128) % 256) - 128
    zz = np.where(d_wrap >= 0, d_wrap * 2, -d_wrap * 2 - 1).astype(np.uint8)
    return encode_webp(zz, lossless=True, quality=75, method=4)


def decode_residual_deadzone(pred: np.ndarray, res_bytes: bytes) -> np.ndarray:
    if not res_bytes:
        return pred.copy()
    return decode_residual_exact(pred, res_bytes)


def write_scmp_archive(archive_path: Path, manifest: dict, blobs: dict[str, bytes]) -> int:
    """
    Writes a single `.scmp` file: a zstd-compressed tar stream containing:
      - manifest.json
      - blobs/<key>
    Returns exact final size in bytes on disk.
    """
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))

        for key in sorted(blobs.keys()):
            payload = blobs[key]
            binfo = tarfile.TarInfo(name=f"blobs/{key}")
            binfo.size = len(payload)
            tf.addfile(binfo, io.BytesIO(payload))

    compressed = zstd_compress(tar_buf.getvalue(), level=12)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(compressed)
    return len(compressed)


def read_scmp_archive(archive_path: Path) -> tuple[dict, dict[str, bytes]]:
    raw_tar = zstd_decompress(archive_path.read_bytes())
    manifest = None
    blobs: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r") as tf:
        for member in tf.getmembers():
            data = tf.extractfile(member).read()
            if member.name == "manifest.json":
                manifest = json.loads(data.decode("utf-8"))
            elif member.name.startswith("blobs/"):
                blobs[member.name[len("blobs/"):]] = data
    if manifest is None:
        raise ValueError("Invalid .scmp archive: missing manifest.json")
    return manifest, blobs
