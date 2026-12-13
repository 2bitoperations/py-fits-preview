"""Custom PyInstaller hook for astropy.

Overrides _pyinstaller_hooks_contrib's hook-astropy.py to skip
astropy.visualization.wcsaxes (whose __init__.py calls pytest.importorskip('matplotlib')
and aborts PyInstaller submodule collection when pytest is installed in dev)
as well as astropy test subpackages.
"""
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_submodules,
    copy_metadata,
    is_module_satisfies,
)


def _astropy_filter(name: str) -> bool:
    if name == "astropy.visualization.wcsaxes" or name.startswith("astropy.visualization.wcsaxes."):
        return False
    return True


datas = collect_data_files("astropy")
hiddenimports = collect_submodules("astropy", filter=_astropy_filter, on_error="warn once")

ply_files = []
for path, target in collect_data_files("astropy", include_py_files=True):
    if path.endswith(("_parsetab.py", "_lextab.py")):
        ply_files.append((path, target))
datas += ply_files

if is_module_satisfies("astropy >= 5.0"):
    datas += copy_metadata("astropy")
    datas += copy_metadata("numpy")

hiddenimports += ["numpy.lib.recfunctions"]
