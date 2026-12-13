#!/usr/bin/env python3
"""Generate FITS Preview icon (.ico) and Microsoft Store MSIX visual assets.

Uses only the Python standard library and NumPy so it works cleanly on headless
CI runners without Pillow or a GUI display server.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import struct
import zlib

import numpy as np


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_rgba_png(rgba: np.ndarray) -> bytes:
    """Encode an (H, W, 4) uint8 RGBA array into PNG bytes."""
    h, w, c = rgba.shape
    if c != 4:
        raise ValueError(f"Expected RGBA array with 4 channels, got {c}")
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw, level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _render_emblem(size: int, rounded: bool = True) -> np.ndarray:
    """Render a crisp astrophotography star + FITS reticle emblem at (size, size, 4)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx + 0.5) / size * 2.0 - 1.0
    ny = (yy + 0.5) / size * 2.0 - 1.0

    # Deep space background gradient (#101422 -> #1b2440)
    radial = np.sqrt(nx * nx + ny * ny)
    r = np.full((size, size), 16.0, dtype=np.float32)
    g = np.full((size, size), 20.0, dtype=np.float32)
    b = np.full((size, size), 36.0, dtype=np.float32)

    # Subtle blue-cyan nebula halo + warm gold core tint
    nebula = np.exp(-radial * radial * 2.4)
    r += nebula * 24.0
    g += nebula * 46.0
    b += nebula * 96.0

    # Primary 4-point diffraction star slightly left-of-center
    sx, sy = -0.06, -0.04
    dx = nx - sx
    dy = ny - sy
    dist = np.sqrt(dx * dx + dy * dy) + 1e-4

    core = np.exp(-(dist * dist) / (0.11 * 0.11))
    halo = np.exp(-dist * 4.5) * 0.55
    spike_h = np.exp(-np.abs(dy) * 34.0) * np.exp(-np.abs(dx) * 3.0)
    spike_v = np.exp(-np.abs(dx) * 34.0) * np.exp(-np.abs(dy) * 3.0)
    star = np.clip(core + halo + 0.85 * (spike_h + spike_v), 0.0, 1.35)

    r += star * 215.0
    g += star * 225.0
    b += star * 245.0

    # Secondary warm-gold companion star
    c_dx = nx - 0.38
    c_dy = ny + 0.34
    c_dist2 = c_dx * c_dx + c_dy * c_dy
    comp = np.exp(-c_dist2 / (0.065 * 0.065))
    r += comp * 255.0
    g += comp * 205.0
    b += comp * 125.0

    # Faint cyan FITS framing corner reticles (visible at >= 32 px)
    if size >= 24:
        thickness = max(1.0 / size * 2.2, 0.032)
        outer = 0.72
        arm = 0.24
        ax = np.abs(nx)
        ay = np.abs(ny)
        on_h = (np.abs(ay - outer) < thickness) & (ax >= outer - arm) & (ax <= outer + thickness)
        on_v = (np.abs(ax - outer) < thickness) & (ay >= outer - arm) & (ay <= outer + thickness)
        reticle = (on_h | on_v).astype(np.float32) * 0.7
        r = r * (1.0 - reticle) + 110.0 * reticle
        g = g * (1.0 - reticle) + 195.0 * reticle
        b = b * (1.0 - reticle) + 255.0 * reticle

    alpha = np.full((size, size), 255.0, dtype=np.float32)
    if rounded:
        # Smooth rounded-square alpha mask for desktop / taskbar icon
        radius = 0.28
        limit = 1.0 - radius
        qx = np.maximum(np.abs(nx) - limit, 0.0)
        qy = np.maximum(np.abs(ny) - limit, 0.0)
        sdf = np.sqrt(qx * qx + qy * qy) - radius
        aa = 2.0 / size
        alpha = np.clip(0.5 - sdf / max(aa, 1e-4), 0.0, 1.0) * 255.0

    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(r, 0.0, 255.0).astype(np.uint8)
    rgba[:, :, 1] = np.clip(g, 0.0, 255.0).astype(np.uint8)
    rgba[:, :, 2] = np.clip(b, 0.0, 255.0).astype(np.uint8)
    rgba[:, :, 3] = np.clip(alpha, 0.0, 255.0).astype(np.uint8)
    return rgba


def _render_wide_tile(width: int = 310, height: int = 150) -> np.ndarray:
    """Render Wide310x150Logo.png with matching dark space backdrop and centered emblem."""
    canvas = np.empty((height, width, 4), dtype=np.uint8)
    canvas[:, :, 0] = 16
    canvas[:, :, 1] = 20
    canvas[:, :, 2] = 36
    canvas[:, :, 3] = 255

    emblem_size = min(width, height) - 24
    emblem = _render_emblem(emblem_size, rounded=False)
    x0 = (width - emblem_size) // 2
    y0 = (height - emblem_size) // 2
    canvas[y0 : y0 + emblem_size, x0 : x0 + emblem_size] = emblem
    return canvas


def build_ico(png_blobs: list[tuple[int, bytes]]) -> bytes:
    """Pack multiple PNG-encoded square images into a multi-resolution .ico file."""
    header = struct.pack("<HHH", 0, 1, len(png_blobs))
    offset = 6 + 16 * len(png_blobs)
    entries = []
    payloads = []
    for size, blob in png_blobs:
        dim = 0 if size >= 256 else size
        entries.append(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(blob), offset))
        payloads.append(blob)
        offset += len(blob)
    return header + b"".join(entries) + b"".join(payloads)


def generate_icons(out_dir: Path) -> dict[str, Path]:
    """Generate all desktop and Microsoft Store icon assets in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)

    ico_sizes = (16, 24, 32, 48, 64, 128, 256)
    ico_blobs: list[tuple[int, bytes]] = []
    png_256 = b""
    for sz in ico_sizes:
        blob = encode_rgba_png(_render_emblem(sz, rounded=True))
        ico_blobs.append((sz, blob))
        if sz == 256:
            png_256 = blob

    outputs: dict[str, Path] = {}

    ico_path = out_dir / "icon.ico"
    ico_path.write_bytes(build_ico(ico_blobs))
    outputs["icon.ico"] = ico_path

    icon_png_path = out_dir / "icon.png"
    icon_png_path.write_bytes(png_256)
    outputs["icon.png"] = icon_png_path

    store_specs = {
        "StoreLogo.png": _render_emblem(50, rounded=False),
        "Square44x44Logo.png": _render_emblem(44, rounded=False),
        "Square150x150Logo.png": _render_emblem(150, rounded=False),
        "Wide310x150Logo.png": _render_wide_tile(310, 150),
    }
    for filename, pixels in store_specs.items():
        path = out_dir / filename
        path.write_bytes(encode_rgba_png(pixels))
        outputs[filename] = path

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FITS Preview icon and Store assets")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for generated icons")
    args = parser.parse_args()
    outputs = generate_icons(args.out)
    for name, path in outputs.items():
        print(f"Generated {name}: {path}")


if __name__ == "__main__":
    main()
