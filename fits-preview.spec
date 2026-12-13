# -*- mode: python ; coding: utf-8 -*-
import os
from pathlib import Path
import re
import sys
from PyInstaller.utils.hooks import collect_dynamic_libs

_datas = []
_icon_dir = Path("build") / "icons"
for _name in ("icon.ico", "icon.png"):
    _candidate = _icon_dir / _name
    if _candidate.is_file():
        _datas.append((str(_candidate), "."))

_binaries = []
_binaries.extend(collect_dynamic_libs("llvmlite"))

_hiddenimports = [
    "main",
    "ipc",
    "compute_backend",
    "version",
    "astropy",
    "astropy.io.fits",
    "astropy.visualization",
    "numpy",
    "cv2",
    "numba",
    "llvmlite",
    "llvmlite.binding",
]

_excludes = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtQuick",
    "PySide6.QtQml",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtPdf",
    "tkinter",
    "matplotlib",
    "pytest",
    "astropy.visualization.wcsaxes",
]

_icon_env = os.environ.get("FITS_PREVIEW_ICON", "").strip()
_icon_arg = _icon_env if (_icon_env and Path(_icon_env).is_file()) else None

_version_env = os.environ.get("FITS_PREVIEW_VERSION_FILE", "").strip()
_version_arg = _version_env if (_version_env and Path(_version_env).is_file()) else None

_app_version = os.environ.get("BUILD_VERSION", "").strip()
if not _app_version:
    _ver_match = re.search(
        r'^__version__\s*=\s*"([^"]+)"',
        Path("version.py").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    _app_version = _ver_match.group(1) if _ver_match else "0.1.0"

a = Analysis(
    ["entry.py"],
    pathex=[],
    binaries=_binaries,
    datas=_datas,
    hiddenimports=_hiddenimports,
    hookspath=["packaging/hooks"],
    hooksconfig={},
    runtime_hooks=[],
    excludes=_excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="fits-preview",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=_icon_arg,
    version=_version_arg,
    # argv_emulation converts Apple Events -> argv as a fallback;
    # our QFileOpenEvent handler is the primary mechanism.
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="fits-preview",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="FITS Preview.app",
        icon=_icon_arg,
        bundle_identifier="io.fitspreview.app",
        info_plist={
            "CFBundleShortVersionString": _app_version,
            "CFBundleVersion": _app_version,
            # High-DPI support
            "NSHighResolutionCapable": True,
            "NSPrincipalClass": "NSApplication",
            # Minimum macOS version
            "LSMinimumSystemVersion": "11.0",
            # Register the app to handle FITS files
            "CFBundleDocumentTypes": [
                {
                    "CFBundleTypeName": "FITS Image",
                    "CFBundleTypeRole": "Viewer",
                    "LSHandlerRank": "Default",
                    "CFBundleTypeExtensions": ["fits", "fit", "fts"],
                    "LSItemContentTypes": ["io.fitspreview.fits-image"],
                }
            ],
            # Export a custom UTI for FITS so Finder can identify the file type
            "UTExportedTypeDeclarations": [
                {
                    "UTTypeIdentifier": "io.fitspreview.fits-image",
                    "UTTypeDescription": "FITS Image",
                    "UTTypeConformsTo": ["public.data", "public.image"],
                    "UTTypeTagSpecification": {
                        "public.filename-extension": ["fits", "fit", "fts"],
                        "public.mime-type": ["image/fits", "application/fits"],
                    },
                }
            ],
        },
    )
