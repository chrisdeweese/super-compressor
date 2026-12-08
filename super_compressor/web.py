"""
Super-Compressor 99x Studio — Clean, Focused Interactive Web Playground.

Focused on one core mission:
  - Flagship `scmp99`: >= 99.0% smaller than raw pixels (100x+) AND >= 99.0% visual match (MS-SSIM)
    using Psychovisual AV1 (`tune=ssim+QM` / `tune=iq`) + Personal Dictionary + Global Lagrange Water-Filling.
  - Optional `lossless`: 100% Bit-Exact Lossless via JPEG-XL DCT Transcoding + Burst Warp (~95% vs raw).
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import zstandard as zstd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .core import SUPPORTED_EXTS, load_rgb
from .engine import compute_visual_metrics, decode_archive_in_memory, encode_items

STATIC_DIR = Path(__file__).parent / "static"
SESSIONS_ROOT = Path(tempfile.gettempdir()) / "super_compressor_studio_sessions"
SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)

_SESSIONS: dict[str, dict] = {}
_LOCK = threading.Lock()


def _img_to_png_bytes(arr: np.ndarray, max_dim: int | None = None) -> bytes:
    im = Image.fromarray(arr, mode="RGB")
    if max_dim is not None and max(im.size) > max_dim:
        scale = max_dim / max(im.size)
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _center_crop(arr: np.ndarray, size: int = 640) -> np.ndarray:
    h, w, _ = arr.shape
    ch, cw = min(h, size), min(w, size)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return arr[y0:y0 + ch, x0:x0 + cw]


def _compute_bitplanes(arr: np.ndarray, out_dir: Path, idx: int) -> list[dict]:
    g_full = arr[..., 1]
    crop = _center_crop(arr, 384)[..., 1]
    planes = []
    comp = zstd.ZstdCompressor(level=6)
    for bit in range(7, -1, -1):
        plane_full = ((g_full >> bit) & 1).astype(np.uint8)
        packed = np.packbits(plane_full).tobytes()
        zb = len(comp.compress(packed))
        pct = round(100.0 * (1.0 - zb / max(1, len(packed))), 2)

        vis = (((crop >> bit) & 1) * 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(vis, mode="L").save(buf, format="PNG")
        (out_dir / f"{idx}_bp_{bit}.png").write_bytes(buf.getvalue())

        planes.append({
            "bit": bit,
            "weight": 1 << bit,
            "raw_bytes": len(packed),
            "compressed_bytes": zb,
            "compress_pct": pct,
            "label": "Shapes" if bit >= 6 else ("Tones" if bit >= 4 else ("Fine detail" if bit >= 2 else "Sensor noise")),
        })
    return planes


def _build_session_from_items(
    raw_items: list[tuple[str, np.ndarray, int, bytes | None]],
    mode: str = "scmp99",
    source_label: str = "Uploaded photos",
) -> dict:
    sid = uuid.uuid4().hex[:10]
    sdir = SESSIONS_ROOT / sid
    sdir.mkdir(parents=True, exist_ok=True)
    archive_path = sdir / f"photos_{mode}.scmp"

    stats, manifest = encode_items(raw_items, archive_path=archive_path, mode=mode)
    t_dec = time.time()
    _, reconstructed = decode_archive_in_memory(archive_path)
    decode_sec = time.time() - t_dec

    orig_map = {row[0]: row[1] for row in raw_items}
    photos_meta = []
    exact_count = 0
    ms_ssims, full_ssims, psnrs = [], [], []

    # Compute GPU MS-SSIM cleanly sequentially, write preview PNGs in parallel
    metrics = []
    for idx, rec in enumerate(manifest["photos"]):
        name = rec["path"]
        orig = orig_map[name]
        dec = reconstructed[name]
        is_exact = bool(np.array_equal(orig, dec))
        ms, fs, pv = compute_visual_metrics(orig, dec)
        metrics.append((idx, rec, orig, dec, is_exact, ms, fs, pv))

    def _write_previews(row):
        idx, rec, orig, dec, is_exact, ms, fs, pv = row
        (sdir / f"{idx}_orig.png").write_bytes(_img_to_png_bytes(orig, max_dim=1400))
        (sdir / f"{idx}_rec.png").write_bytes(_img_to_png_bytes(dec, max_dim=1400))
        (sdir / f"{idx}_orig_crop.png").write_bytes(_img_to_png_bytes(_center_crop(orig, 640)))
        (sdir / f"{idx}_rec_crop.png").write_bytes(_img_to_png_bytes(_center_crop(dec, 640)))
        (sdir / f"{idx}_thumb.png").write_bytes(_img_to_png_bytes(dec, max_dim=260))

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(metrics)))) as ex:
        list(ex.map(_write_previews, metrics))

    for idx, rec, orig, dec, is_exact, ms, fs, pv in metrics:
        if is_exact:
            exact_count += 1
        ms_ssims.append(ms)
        full_ssims.append(fs)
        psnrs.append(pv)
        photos_meta.append({
            "index": idx,
            "name": rec["path"],
            "width": rec["width"],
            "height": rec["height"],
            "orig_bytes": rec["orig_bytes"],
            "raw_bytes": rec["raw_bytes"],
            "stored_bytes": rec["stored_bytes"],
            "strategy": rec["strategy"],
            "codec_detail": rec.get("codec_detail", rec["strategy"]),
            "detected_type": rec["detected_type"],
            "anchor_id": rec.get("anchor_id"),
            "palette": rec.get("dominant_palette", []),
            "exact": is_exact,
            "psnr": None if math.isinf(pv) else round(pv, 2),
            "ms_ssim": round(ms, 4),
            "full_ssim": round(fs, 4),
            "representation_json": rec,
        })

    fin_p = [p for p in psnrs if not math.isinf(p)]
    red_raw = 100.0 * (1.0 - stats.archive_bytes / max(1, stats.raw_bytes))
    red_src = 100.0 * (1.0 - stats.archive_bytes / max(1, stats.source_file_bytes))
    summary = {
        "session_id": sid,
        "type": "compressed",
        "source_label": source_label,
        "mode": mode,
        "archive_name": archive_path.name,
        "photo_count": stats.photo_count,
        "raw_bytes": stats.raw_bytes,
        "source_bytes": stats.source_file_bytes,
        "archive_bytes": stats.archive_bytes,
        "ratio_vs_raw": round(stats.raw_bytes / max(1, stats.archive_bytes), 1),
        "reduction_vs_raw_pct": round(red_raw, 2),
        "reduction_vs_source_pct": round(red_src, 2),
        "exact_count": exact_count,
        "avg_ms_ssim": round(float(np.mean(ms_ssims)), 4) if ms_ssims else 1.0,
        "min_ms_ssim": round(float(min(ms_ssims)), 4) if ms_ssims else 1.0,
        "avg_full_ssim": round(float(np.mean(full_ssims)), 4) if full_ssims else 1.0,
        "avg_psnr": None if not fin_p else round(float(np.mean(fin_p)), 2),
        "encode_sec": round(stats.elapsed_sec, 2),
        "decode_sec": round(decode_sec, 2),
        "dictionary_count": len(manifest["dictionary"]),
        "strategy_counts": stats.strategy_counts,
        "photos": photos_meta,
    }

    with _LOCK:
        _SESSIONS[sid] = {
            "dir": sdir,
            "archive": archive_path,
            "summary": summary,
            "orig_arrays": [orig_map[r["path"]] for r in manifest["photos"]],
            "bitplanes": {},
        }
    return summary


def _build_session_from_scmp(archive_name: str, archive_bytes: bytes) -> dict:
    sid = uuid.uuid4().hex[:10]
    sdir = SESSIONS_ROOT / sid
    sdir.mkdir(parents=True, exist_ok=True)
    archive_path = sdir / (Path(archive_name).name or "uploaded.scmp")
    archive_path.write_bytes(archive_bytes)

    t0 = time.time()
    manifest, reconstructed = decode_archive_in_memory(archive_path)
    decode_sec = time.time() - t0

    photos_meta = []
    rec_arrays = []
    for idx, rec in enumerate(manifest["photos"]):
        dec = reconstructed[rec["path"]]
        rec_arrays.append(dec)
        (sdir / f"{idx}_rec.png").write_bytes(_img_to_png_bytes(dec, max_dim=1400))
        (sdir / f"{idx}_rec_crop.png").write_bytes(_img_to_png_bytes(_center_crop(dec, 640)))
        (sdir / f"{idx}_thumb.png").write_bytes(_img_to_png_bytes(dec, max_dim=260))
        photos_meta.append({
            "index": idx,
            "name": rec["path"],
            "width": int(dec.shape[1]),
            "height": int(dec.shape[0]),
            "orig_bytes": rec.get("orig_bytes", dec.size),
            "raw_bytes": rec.get("raw_bytes", dec.size),
            "stored_bytes": rec.get("stored_bytes", 0),
            "strategy": rec["strategy"],
            "codec_detail": rec.get("codec_detail", rec["strategy"]),
            "detected_type": rec.get("detected_type", "photograph"),
            "anchor_id": rec.get("anchor_id"),
            "palette": rec.get("dominant_palette", []),
            "exact": manifest.get("mode") == "lossless",
            "psnr": None,
            "ms_ssim": None,
            "full_ssim": None,
            "representation_json": rec,
        })

    raw_b = manifest.get("raw_bytes", sum(p["raw_bytes"] for p in photos_meta))
    src_b = manifest.get("source_file_bytes", sum(p["orig_bytes"] for p in photos_meta))
    arch_b = len(archive_bytes)

    summary = {
        "session_id": sid,
        "type": "decompressed",
        "source_label": f"Decoded from {archive_path.name}",
        "mode": manifest.get("mode", "scmp99"),
        "archive_name": archive_path.name,
        "photo_count": len(photos_meta),
        "raw_bytes": raw_b,
        "source_bytes": src_b,
        "archive_bytes": arch_b,
        "ratio_vs_raw": round(raw_b / max(1, arch_b), 1),
        "reduction_vs_raw_pct": round(100.0 * (1.0 - arch_b / max(1, raw_b)), 2),
        "reduction_vs_source_pct": round(100.0 * (1.0 - arch_b / max(1, src_b)), 2),
        "exact_count": len(photos_meta) if manifest.get("mode") == "lossless" else 0,
        "avg_ms_ssim": None,
        "min_ms_ssim": None,
        "avg_full_ssim": None,
        "avg_psnr": None,
        "encode_sec": 0.0,
        "decode_sec": round(decode_sec, 2),
        "dictionary_count": len(manifest.get("dictionary", [])),
        "strategy_counts": {},
        "photos": photos_meta,
    }
    for p in photos_meta:
        s = p["strategy"]
        summary["strategy_counts"][s] = summary["strategy_counts"].get(s, 0) + 1

    with _LOCK:
        _SESSIONS[sid] = {
            "dir": sdir,
            "archive": archive_path,
            "summary": summary,
            "orig_arrays": rec_arrays,
            "bitplanes": {},
        }
    return summary


def _generate_builtin_demo_items() -> list[tuple[str, np.ndarray, int, bytes | None]]:
    rng = np.random.default_rng(42)
    items: list[tuple[str, np.ndarray, int, bytes | None]] = []
    thumbs_dir = Path("/System/Library/Desktop Pictures/.thumbnails")

    def _add(name: str, arr: np.ndarray):
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        b = buf.getvalue()
        items.append((name, arr, len(b), b))

    def _make_burst(base: np.ndarray, dy: float, dx: float, gain: float, bias: float) -> np.ndarray:
        sh = np.stack(
            [ndimage.shift(base[..., c].astype(np.float64), shift=(dy, dx), order=3, mode="nearest") for c in range(3)],
            axis=-1,
        )
        noisy = sh * gain + bias + rng.normal(0.0, 1.2, size=base.shape)
        return np.clip(np.round(noisy), 0, 255).astype(np.uint8)

    if (thumbs_dir / "Catalina Light.heic").exists():
        cat_l = load_rgb(thumbs_dir / "Catalina Light.heic")
        cat_d = load_rgb(thumbs_dir / "Catalina Dark.heic")
        bs_l = load_rgb(thumbs_dir / "Big Sur Light.heic")
        bs_d = load_rgb(thumbs_dir / "Big Sur Dark.heic")
        cl_l = load_rgb(thumbs_dir / "The Cliffs Light.heic")
    else:
        yy, xx = np.mgrid[0:360, 0:360]
        cat_l = np.stack([
            np.clip(80 + 120 * np.sin(xx / 45.0) * np.cos(yy / 55.0), 0, 255),
            np.clip(110 + 90 * np.cos(yy / 40.0), 0, 255),
            np.clip(160 + 60 * np.sin((xx + yy) / 60.0), 0, 255),
        ], axis=-1).astype(np.uint8)
        cat_d = np.clip(cat_l * 0.45 + 10, 0, 255).astype(np.uint8)
        bs_l = np.rot90(cat_l)
        bs_d = np.clip(bs_l * 0.5, 0, 255).astype(np.uint8)
        cl_l = np.flipud(cat_l)

    _add("01_catalina_day.png", cat_l)
    _add("02_catalina_night.png", cat_d)
    _add("03_catalina_burst_1.png", _make_burst(cat_l, 2.3, -1.8, 0.96, 3.0))
    _add("04_catalina_burst_2.png", _make_burst(cat_l, -1.5, 3.1, 1.04, -2.0))
    _add("05_catalina_duplicate.png", cat_l.copy())
    _add("06_bigsur_day.png", bs_l)
    _add("07_bigsur_night.png", bs_d)
    _add("08_bigsur_burst_1.png", _make_burst(bs_l, 1.9, 2.4, 0.95, 2.5))
    _add("09_cliffs_day.png", cl_l)
    _add("10_cliffs_burst_1.png", _make_burst(cl_l, -2.6, -1.4, 1.03, -1.5))

    for i in range(2):
        im = Image.new("RGB", (360, 360), (247, 249, 252))
        dr = ImageDraw.Draw(im)
        font = ImageFont.load_default()
        dr.rounded_rectangle([16, 16, 344, 72], radius=8, fill=(24, 42, 84))
        dr.rounded_rectangle([16, 86, 344, 344], radius=8, fill=(255, 255, 255), outline=(210, 215, 225), width=2)
        dr.text((28, 30), f"COFFEE RECEIPT #{2041 + i}", fill=(255, 255, 255), font=font)
        dr.text((28, 50), f"2026-12-0{i+1} | TOKYO | VISA *4242", fill=(180, 200, 240), font=font)
        dr.text((30, 115), "Matcha Latte (Oat)          $6.25", fill=(25, 25, 30), font=font)
        dr.text((30, 148), "Almond Croissant            $4.75", fill=(25, 25, 30), font=font)
        dr.text((30, 181), "Pour-Over Ethiopia          $7.00", fill=(25, 25, 30), font=font)
        dr.line([(28, 225), (332, 225)], fill=(180, 185, 195), width=1)
        dr.text((30, 248), f"TOTAL PAID:                ${18.00 + i:.2f}", fill=(20, 40, 90), font=font)
        dr.text((30, 290), "AUTO-DETECTED AS SCREENSHOT/DOC", fill=(30, 130, 70), font=font)
        _add(f"{11+i:02d}_receipt_screenshot_{i+1}.png", np.array(im, dtype=np.uint8))

    return items


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, data: bytes, content_type: str, download_name: str | None = None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            return self._send_bytes((STATIC_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")

        if path == "/api/presets":
            presets = []
            env_dir = os.environ.get("SCMP_PRESET_DIR")
            if env_dir:
                preset_path = Path(env_dir).expanduser()
                if preset_path.exists() and preset_path.is_dir():
                    cnt = sum(1 for f in preset_path.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS)
                    if cnt > 0:
                        presets.append({
                            "id": "custom_preset",
                            "label": preset_path.name,
                            "folder": str(preset_path),
                            "count": cnt,
                        })
            return self._send_json({"presets": presets})

        parts = [p for p in path.split("/") if p]
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "session" and parts[3] == "archive.scmp":
            sid = parts[2]
            with _LOCK:
                sess = _SESSIONS.get(sid)
            if not sess:
                return self._send_json({"error": "Session not found"}, 404)
            arch = sess["archive"]
            return self._send_bytes(arch.read_bytes(), "application/octet-stream", download_name=arch.name)

        if len(parts) == 5 and parts[0] == "api" and parts[1] == "session" and parts[3] == "bitplanes":
            sid, idx = parts[2], int(parts[4])
            with _LOCK:
                sess = _SESSIONS.get(sid)
            if not sess or idx >= len(sess["orig_arrays"]):
                return self._send_json({"error": "Photo not found"}, 404)
            if idx not in sess["bitplanes"]:
                sess["bitplanes"][idx] = _compute_bitplanes(sess["orig_arrays"][idx], sess["dir"], idx)
            return self._send_json({"planes": sess["bitplanes"][idx]})

        if len(parts) == 6 and parts[0] == "api" and parts[1] == "session" and parts[3] == "bpimg":
            sid, idx, bit = parts[2], int(parts[4]), int(parts[5])
            with _LOCK:
                sess = _SESSIONS.get(sid)
            if not sess:
                return self._send_json({"error": "Session not found"}, 404)
            p = sess["dir"] / f"{idx}_bp_{bit}.png"
            if not p.exists():
                return self._send_json({"error": "Bitplane not generated"}, 404)
            return self._send_bytes(p.read_bytes(), "image/png")

        if len(parts) == 6 and parts[0] == "api" and parts[1] == "session" and parts[3] == "img":
            sid, idx_s, kind = parts[2], parts[4], parts[5]
            if kind not in {"orig", "rec", "orig_crop", "rec_crop", "thumb"}:
                return self._send_json({"error": "Invalid image kind"}, 400)
            with _LOCK:
                sess = _SESSIONS.get(sid)
            if not sess:
                return self._send_json({"error": "Session not found"}, 404)
            img_path = sess["dir"] / f"{int(idx_s)}_{kind}.png"
            if not img_path.exists():
                return self._send_json({"error": "Image not available"}, 404)
            return self._send_bytes(img_path.read_bytes(), "image/png")

        return self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
            mode = body.get("mode", "scmp99")
            if mode not in ("scmp99", "lossless"):
                mode = "scmp99"

            if path == "/api/compress/demo":
                items = _generate_builtin_demo_items()
                return self._send_json(_build_session_from_items(items, mode=mode, source_label="Demo library"))

            if path == "/api/compress/folder":
                folder = Path(body.get("folder", "")).expanduser()
                if not folder.exists() or not folder.is_dir():
                    return self._send_json({"error": f"There is no folder at {folder}. Check the path and try again."}, 400)
                paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)
                if not paths:
                    return self._send_json({"error": f"{folder} has no HEIC, JPEG, PNG or WebP photos. Pick a folder that does."}, 400)

                def _read_one(p: Path):
                    rf = p.read_bytes()
                    return (p.name, load_rgb(p), len(rf), rf)

                with ThreadPoolExecutor(max_workers=min(8, len(paths))) as ex:
                    items = list(ex.map(_read_one, paths))
                return self._send_json(_build_session_from_items(items, mode=mode, source_label=str(folder)))

            if path == "/api/compress/upload":
                files = body.get("files", [])
                if not files:
                    return self._send_json({"error": "No photos arrived. Choose at least one and try again."}, 400)
                items = []
                for f in files:
                    raw_b = base64.b64decode(f["data_b64"])
                    with Image.open(io.BytesIO(raw_b)) as im:
                        arr = np.array(im.convert("RGB"), dtype=np.uint8)
                    items.append((Path(f["name"]).name, arr, len(raw_b), raw_b))
                return self._send_json(_build_session_from_items(items, mode=mode, source_label="Uploaded photos"))

            if path == "/api/decompress/scmp":
                name = body.get("name", "archive.scmp")
                raw_b = base64.b64decode(body["data_b64"])
                return self._send_json(_build_session_from_scmp(name, raw_b))

            return self._send_json({"error": "Not found"}, 404)
        except Exception as e:
            return self._send_json({"error": str(e)}, 500)


def run_server(host: str = "127.0.0.1", port: int = 8787) -> None:
    server = ThreadingHTTPServer((host, port), StudioHandler)
    print(f"Super-Compressor 99x Studio running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
