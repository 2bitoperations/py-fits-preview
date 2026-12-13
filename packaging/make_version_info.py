#!/usr/bin/env python3
"""Generate a PyInstaller Windows VSVersionInfo resource file."""
from __future__ import annotations

import argparse
from pathlib import Path
import re


def parse_version_tuple(version: str) -> tuple[int, int, int, int]:
    """Parse X.Y.Z[.W] into a 4-element integer tuple for PE VERSIONINFO."""
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?", version.strip())
    if not match:
        raise ValueError(f"Expected numeric version X.Y.Z, got: {version!r}")
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    build = int(match.group(4) or 0)
    return (major, minor, patch, build)


def render_version_info(version: str) -> str:
    """Render PyInstaller VSVersionInfo Python structure text."""
    v = parse_version_tuple(version)
    ver_4 = f"{v[0]}.{v[1]}.{v[2]}.{v[3]}"
    ver_3 = f"{v[0]}.{v[1]}.{v[2]}"
    return f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={v},
    prodvers={v},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
        StringTable(
          u'040904B0',
          [
            StringStruct(u'CompanyName', u'2bitoperations'),
            StringStruct(u'FileDescription', u'FITS Preview - Fast FITS Image Viewer'),
            StringStruct(u'FileVersion', u'{ver_4}'),
            StringStruct(u'InternalName', u'fits-preview'),
            StringStruct(u'OriginalFilename', u'fits-preview.exe'),
            StringStruct(u'ProductName', u'FITS Preview'),
            StringStruct(u'ProductVersion', u'{ver_3}'),
          ]
        )
      ]
    ),
    VarFileInfo([VarStruct(u'Translation', [1033, 1200])])
  ]
)
"""


def write_version_info(version: str, out_path: Path) -> Path:
    """Write the rendered VSVersionInfo file to out_path."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_version_info(version), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PyInstaller Windows version info file")
    parser.add_argument("--version", required=True, help="Semantic version X.Y.Z")
    parser.add_argument("--out", type=Path, required=True, help="Output file path")
    args = parser.parse_args()
    write_version_info(args.version, args.out)


if __name__ == "__main__":
    main()
