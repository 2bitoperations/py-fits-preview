import logging
import os
from pathlib import Path
import sys
import threading

import numpy as np


def _configure_numba_cache() -> Path | None:
    """Point NUMBA_CACHE_DIR at a user-writable cache directory before importing numba."""
    existing = os.environ.get("NUMBA_CACHE_DIR", "").strip()
    if existing:
        return Path(existing)

    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        cache_dir = base / "py-fits-preview" / "numba_cache"
    elif sys.platform == "darwin":
        cache_dir = Path.home() / "Library" / "Caches" / "py-fits-preview" / "numba_cache"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg) if xdg else Path.home() / ".cache"
        cache_dir = base / "py-fits-preview" / "numba_cache"

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)
        return cache_dir
    except OSError:
        return None


_configure_numba_cache()

_log = logging.getLogger(__name__)

# In frozen PyInstaller builds, source modules live inside PYZ without a filesystem
# locator, so numba's cache=True raises RuntimeError at import time.
_CACHE_JIT = not getattr(sys, "frozen", False)

# Try importing backends
try:
    import numba as nb
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

# The Numba "workqueue" threading layer (default on Apple Silicon) is not thread-safe 
# when invoked concurrently from multiple Python threads. Since Numba's parallel=True 
# already saturates all CPU cores, we serialize access to it to prevent both crashes 
# and massive CPU oversubscription.
_numba_lock = threading.Lock()

if HAS_NUMBA:
    _log.info("Using Numba backend for MTF stretch.")
    
    @nb.njit(parallel=True, fastmath=True, cache=_CACHE_JIT)
    def _apply_mtf_color_numba(u16: np.ndarray, black: np.ndarray, span: np.ndarray, M_luma: float) -> np.ndarray:
        """
        Numba-accelerated color MTF stretch.
        One parallel pass over the image; no full-size float intermediates.
        """
        H, W, C = u16.shape
        out = np.empty((H, W, 3), dtype=np.uint8)
        
        # black and span are expected to be 1D float32 arrays of size 3
        for i in nb.prange(H):
            for j in range(W):
                # 1. Normalize linear input to [0, 1]
                r_lin = u16[i, j, 0] / 65535.0
                g_lin = u16[i, j, 1] / 65535.0
                b_lin = u16[i, j, 2] / 65535.0
                
                # 2. Apply per-channel black point and span
                r_sub = (r_lin - black[0]) / span[0]
                if r_sub < 0.0: r_sub = 0.0
                elif r_sub > 1.0: r_sub = 1.0
                
                g_sub = (g_lin - black[1]) / span[1]
                if g_sub < 0.0: g_sub = 0.0
                elif g_sub > 1.0: g_sub = 1.0
                
                b_sub = (b_lin - black[2]) / span[2]
                if b_sub < 0.0: b_sub = 0.0
                elif b_sub > 1.0: b_sub = 1.0
                
                # 3. Linear luminance (Rec.709)
                luma = 0.2126 * r_sub + 0.7152 * g_sub + 0.0722 * b_sub
                if luma <= 0.0:
                    out[i, j, 0] = 0
                    out[i, j, 1] = 0
                    out[i, j, 2] = 0
                    continue

                # 4. PixInsight rational MTF on luminance.  For M in (0, 1)
                #    and luma in (0, 1] the denominator is always < 0, but
                #    guard it like the NumPy path does.
                denom = (2.0 * M_luma - 1.0) * luma - M_luma
                if abs(denom) < 1e-12:
                    denom = 1.0
                x_mtf = ((M_luma - 1.0) * luma) / denom

                # 5. Chrominance preservation (scale RGB by MTF/Luma ratio)
                ratio = x_mtf / luma
                
                out[i, j, 0] = min(255, int(r_sub * ratio * 255.0))
                out[i, j, 1] = min(255, int(g_sub * ratio * 255.0))
                out[i, j, 2] = min(255, int(b_sub * ratio * 255.0))
                
        return out

    @nb.njit(fastmath=True, cache=_CACHE_JIT)
    def estimate_fwhm(crop: np.ndarray, centroids: np.ndarray) -> float:
        """
        Numba-accelerated geometric FWHM estimation.
        centroids: (N, 2) array of (x, y) integer coordinates.
        crop: 2D float32 array.
        Returns the median FWHM in pixels.
        """
        N = centroids.shape[0]
        fwhms = np.zeros(N, dtype=np.float32)
        valid_count = 0
        
        H, W = crop.shape
        
        for i in range(N):
            cx = centroids[i, 0]
            cy = centroids[i, 1]
            
            r = 7 # 15x15 patch
            x0 = max(0, cx - r)
            x1 = min(W, cx + r + 1)
            y0 = max(0, cy - r)
            y1 = min(H, cy + r + 1)
            
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
                
            patch = crop[y0:y1, x0:x1]
            ph, pw = patch.shape
            
            bg_sum = 0.0
            bg_count = 0
            peak = -1e9
            
            for py in range(ph):
                for px in range(pw):
                    val = patch[py, px]
                    if val > peak:
                        peak = val
                    if py == 0 or py == ph - 1 or px == 0 or px == pw - 1:
                        bg_sum += val
                        bg_count += 1
                        
            if bg_count == 0: continue
            bg = bg_sum / bg_count
            if peak <= bg: continue
            
            half_max = bg + (peak - bg) * 0.5
            
            area = 0
            for py in range(ph):
                for px in range(pw):
                    if patch[py, px] > half_max:
                        area += 1
                        
            if area > 0:
                fwhms[valid_count] = 2.0 * np.sqrt(area / np.pi)
                valid_count += 1
                
        if valid_count == 0:
            return 0.0
            
        valid_fwhms = fwhms[:valid_count]
        valid_fwhms.sort()
        if valid_count % 2 == 1:
            return float(valid_fwhms[valid_count // 2])
        else:
            return float((valid_fwhms[valid_count // 2 - 1] + valid_fwhms[valid_count // 2]) / 2.0)
        
    def apply_mtf_color(u16: np.ndarray, black: np.ndarray, span: np.ndarray, M_luma: float) -> np.ndarray:
        with _numba_lock:
            return _apply_mtf_color_numba(u16, black, span, M_luma)

else:
    _log.warning("Numba not found. Using slow pure-NumPy fallback for MTF stretch.")
    
    def apply_mtf_color(u16: np.ndarray, black: np.ndarray, span: np.ndarray, M_luma: float) -> np.ndarray:
        """
        Pure NumPy fallback. Highly memory intensive due to intermediate array allocations.
        """
        lin = u16.astype(np.float32) / 65535.0
        bg_sub = np.clip((lin - black[np.newaxis, np.newaxis, :]) / span[np.newaxis, np.newaxis, :], 0.0, 1.0)
        luma_lin = (0.2126 * bg_sub[:, :, 0] + 0.7152 * bg_sub[:, :, 1] + 0.0722 * bg_sub[:, :, 2])
        
        denom = (2.0 * M_luma - 1.0) * luma_lin - M_luma
        safe = np.where(np.abs(denom) < 1e-12, 1.0, denom)
        result_luma = (M_luma - 1.0) * luma_lin / safe
        luma_str = np.where(luma_lin == 0.0, 0.0, np.clip(result_luma, 0.0, 1.0))
        
        safe_luma = np.where(luma_lin > 1e-6, luma_lin, 1.0)
        ratio = np.where(luma_lin > 1e-6, luma_str / safe_luma, 0.0)
        result = np.clip(bg_sub * ratio[:, :, np.newaxis], 0.0, 1.0)
        return (result * 255.0).astype(np.uint8)
