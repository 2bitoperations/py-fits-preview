#!/usr/bin/env python3
"""Bump canonical package version across pyproject.toml, version.py, and uv.lock."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")
_PYPROJECT_VER_RE = re.compile(r'(?m)^(\s*version\s*=\s*")([^"]+)(")')
_VERSION_PY_RE = re.compile(r'(?m)^(__version__\s*=\s*")([^"]+)(")')


def validate_version(version: str) -> str:
    """Validate strict numeric X.Y.Z version string."""
    cleaned = version.strip()
    if not _SEMVER_RE.match(cleaned):
        raise ValueError(f"Expected strict X.Y.Z version, got: {version!r}")
    return cleaned


def bump_files(version: str, root: Path, update_lock: bool = False) -> list[Path]:
    """Update pyproject.toml, version.py, and optionally uv.lock in root."""
    ver = validate_version(version)
    changed: list[Path] = []

    pyproject_path = root / "pyproject.toml"
    pyproject_text = pyproject_path.read_text(encoding="utf-8")
    new_pyproject, count = _PYPROJECT_VER_RE.subn(rf"\g<1>{ver}\g<3>", pyproject_text, count=1)
    if count != 1:
        raise RuntimeError(f"Could not find project version field in {pyproject_path}")
    if new_pyproject != pyproject_text:
        pyproject_path.write_text(new_pyproject, encoding="utf-8")
    changed.append(pyproject_path)

    version_py_path = root / "version.py"
    if version_py_path.is_file():
        version_text = version_py_path.read_text(encoding="utf-8")
        new_version_py, vcount = _VERSION_PY_RE.subn(rf"\g<1>{ver}\g<3>", version_text, count=1)
        if vcount != 1:
            raise RuntimeError(f"Could not find __version__ assignment in {version_py_path}")
        if new_version_py != version_text:
            version_py_path.write_text(new_version_py, encoding="utf-8")
        changed.append(version_py_path)

    if update_lock:
        subprocess.run(["uv", "lock"], cwd=str(root), check=True)
        lock_path = root / "uv.lock"
        if lock_path.is_file():
            changed.append(lock_path)

    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description="Bump py-fits-preview version files")
    parser.add_argument("--version", required=True, help="Target version (X.Y.Z)")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    parser.add_argument("--lock", action="store_true", help="Run 'uv lock' after updating files")
    args = parser.parse_args()
    changed = bump_files(args.version, args.root, update_lock=args.lock)
    for path in changed:
        print(f"Updated {path}")


if __name__ == "__main__":
    main()
