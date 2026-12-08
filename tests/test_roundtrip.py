"""End-to-end round-trip tests for Super-Compressor (lossless & scmp99)."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from super_compressor.engine import decode_archive_in_memory, encode_items


def _make_test_scene(w: int = 256, h: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.clip(90 + 110 * np.sin(xx / 28.0) * np.cos(yy / 34.0), 0, 255)
    g = np.clip(120 + 85 * np.cos(yy / 24.0), 0, 255)
    b = np.clip(140 + 70 * np.sin((xx + yy) / 38.0), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _to_jpeg_bytes(arr: np.ndarray, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class TestSuperCompressorRoundTrip(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _make_test_scene()
        # Shifted + slightly re-exposed burst shot
        shifted = np.stack(
            [ndimage.shift(self.base[..., c].astype(np.float64), shift=(2.2, -1.5), order=3, mode="nearest") for c in range(3)],
            axis=-1,
        )
        self.burst = np.clip(np.round(shifted * 0.96 + 3.0), 0, 255).astype(np.uint8)
        self.dupe = self.base.copy()

        # Also create a real JPEG source to test JXL DCT lossless transcoding
        jpg_bytes = _to_jpeg_bytes(self.base, quality=92)
        jpg_rgb = np.array(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"), dtype=np.uint8)
        png_b = _to_png_bytes(self.base)
        burst_b = _to_png_bytes(self.burst)

        self.items = [
            ("01_scene.jpg", jpg_rgb, len(jpg_bytes), jpg_bytes),
            ("02_scene_dupe.png", jpg_rgb.copy(), len(png_b), png_b),
            ("03_burst.png", self.burst, len(burst_b), burst_b),
        ]

    def test_lossless_bit_exact_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arch = Path(td) / "lossless.scmp"
            stats, manifest = encode_items(self.items, arch, mode="lossless")
            self.assertEqual(stats.photo_count, 3)
            self.assertEqual(stats.strategy_counts.get("exact_ref"), 1)
            self.assertGreater(stats.archive_bytes, 0)

            _, decoded = decode_archive_in_memory(arch)
            for name, orig_arr, _, _ in self.items:
                self.assertTrue(np.array_equal(orig_arr, decoded[name]), f"Pixel mismatch on {name}")

    def test_scmp99_roundtrip_and_compression(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            arch = Path(td) / "scmp99.scmp"
            stats, manifest = encode_items(self.items, arch, mode="scmp99")
            self.assertEqual(stats.photo_count, 3)
            self.assertEqual(stats.strategy_counts.get("exact_ref"), 1)
            self.assertLess(stats.archive_bytes, stats.raw_bytes * 0.05)

            _, decoded = decode_archive_in_memory(arch)
            self.assertEqual(set(decoded.keys()), {r[0] for r in self.items})
            for name, orig_arr, _, _ in self.items:
                self.assertEqual(orig_arr.shape, decoded[name].shape)


if __name__ == "__main__":
    unittest.main()
