"""Canonical application version for source, installed, and frozen builds."""
import os

__version__ = "0.1.0"


def get_version() -> str:
    """Return the runtime version, allowing BUILD_VERSION override when set."""
    override = os.environ.get("BUILD_VERSION", "").strip()
    return override if override else __version__


__version__ = get_version()
