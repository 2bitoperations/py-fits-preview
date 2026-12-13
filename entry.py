"""Frozen/installed bootstrap entrypoint for FITS Preview.

Kept strictly stdlib-only at module top level so double-clicking a FITS file
when a daemon is already running checks the named pipe / Unix socket and exits
in milliseconds without importing PySide6, astropy, numba, or OpenCV.
"""
import multiprocessing
import sys

_BYPASS_IPC_FLAGS = frozenset({"--headless", "--version", "-h", "--help"})
_VALUE_FLAGS = frozenset({"--ahead", "--behind", "--cache", "--out", "--stretch"})


def should_try_ipc(argv: list[str]) -> bool:
    """Return True when argv represents a normal GUI launch eligible for IPC handoff."""
    return not any(arg in _BYPASS_IPC_FLAGS for arg in argv)


def first_file_arg(argv: list[str]) -> str | None:
    """Extract the first positional file path from argv, if any."""
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg in _VALUE_FLAGS:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        return arg
    return None


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--version" in args:
        from version import __version__

        print(f"py-fits-preview {__version__}")
        return

    if should_try_ipc(args):
        import ipc

        if ipc.connect_to_daemon(first_file_arg(args)):
            return

    import main as app_main

    app_main.main()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
