import importlib.util
import os
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

import pytest

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

import compute_backend
import entry
import version


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


make_icons = _load_script("repo_make_icons", "packaging/make_icons.py")
make_version_info = _load_script("repo_make_version_info", "packaging/make_version_info.py")
bump_version = _load_script("repo_bump_version", "packaging/bump_version.py")


def test_version_resolved():
    assert version.__version__
    parts = version.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


def test_configure_numba_cache_respects_existing(monkeypatch, tmp_path):
    custom = str(tmp_path / "custom-numba")
    monkeypatch.setenv("NUMBA_CACHE_DIR", custom)
    resolved = compute_backend._configure_numba_cache()
    assert resolved == Path(custom)
    assert os.environ["NUMBA_CACHE_DIR"] == custom


def test_configure_numba_cache_sets_writable_default(monkeypatch, tmp_path):
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    if sys.platform == "win32":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    else:
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    resolved = compute_backend._configure_numba_cache()
    assert resolved is not None
    assert resolved.exists()
    assert os.environ["NUMBA_CACHE_DIR"] == str(resolved)


def test_entry_ipc_bypass_and_arg_parsing():
    assert entry.should_try_ipc([]) is True
    assert entry.should_try_ipc(["C:\\images\\M33.fits"]) is True
    assert entry.should_try_ipc(["--version"]) is False
    assert entry.should_try_ipc(["--headless", "--out", "out.png", "a.fit"]) is False
    assert entry.should_try_ipc(["-h"]) is False

    assert entry.first_file_arg([]) is None
    assert entry.first_file_arg(["--ahead", "10", "C:\\img\\sub.fits"]) == "C:\\img\\sub.fits"
    assert entry.first_file_arg(["--debug", "light.fts"]) == "light.fts"


def _png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png_bytes[16:24])
    return width, height


def test_make_icons_outputs(tmp_path):
    outputs = make_icons.generate_icons(tmp_path)
    expected_dims = {
        "icon.png": (256, 256),
        "StoreLogo.png": (50, 50),
        "Square44x44Logo.png": (44, 44),
        "Square150x150Logo.png": (150, 150),
        "Wide310x150Logo.png": (310, 150),
    }
    for name, dims in expected_dims.items():
        path = outputs[name]
        assert path.is_file()
        assert _png_dimensions(path.read_bytes()) == dims

    ico_bytes = outputs["icon.ico"].read_bytes()
    reserved, img_type, count = struct.unpack("<HHH", ico_bytes[:6])
    assert (reserved, img_type) == (0, 1)
    assert count == 7


def test_make_version_info(tmp_path):
    out = tmp_path / "version_info.txt"
    make_version_info.write_version_info("1.2.3", out)
    text = out.read_text(encoding="utf-8")
    assert "filevers=(1, 2, 3, 0)" in text
    assert "prodvers=(1, 2, 3, 0)" in text
    assert "u'ProductVersion', u'1.2.3'" in text
    assert "u'OriginalFilename', u'fits-preview.exe'" in text


def test_appx_manifest_template_valid_xml():
    manifest_in = Path(__file__).parent.parent / "packaging" / "windows" / "AppxManifest.xml.in"
    rendered = (
        manifest_in.read_text(encoding="utf-8")
        .replace("@APP_VERSION@", "0.1.0.0")
        .replace("@PUBLISHER@", "CN=2bitoperations")
    )
    root = ET.fromstring(rendered)
    xml_text = ET.tostring(root, encoding="unicode")
    assert "Microsoft.VCLibs.140.00.UWPDesktop" in xml_text
    assert ".fits" in xml_text
    assert ".fit" in xml_text
    assert ".fts" in xml_text
    assert "app\\fits-preview.exe" in xml_text


def test_bump_version_updates_files(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "py-fits-preview"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    (tmp_path / "version.py").write_text(
        '__version__ = "0.1.0"\n',
        encoding="utf-8",
    )

    changed = bump_version.bump_files("0.2.5", tmp_path, update_lock=False)
    assert tmp_path / "pyproject.toml" in changed
    assert tmp_path / "version.py" in changed
    assert 'version = "0.2.5"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert '__version__ = "0.2.5"' in (tmp_path / "version.py").read_text(encoding="utf-8")


def test_bump_version_rejects_invalid(tmp_path):
    with pytest.raises(ValueError):
        bump_version.bump_files("v1.2.3", tmp_path)
    with pytest.raises(ValueError):
        bump_version.bump_files("1.2", tmp_path)
