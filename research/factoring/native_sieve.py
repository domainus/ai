"""Auto-compiled C99 L1-cache-blocked sieve backend for APEX-SIQS."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "c_sieve.c"
_LIB_PATH = _DIR / "_c_sieve.so"

_LIB: Optional[ctypes.CDLL] = None
_COMPILE_ERROR: Optional[str] = None


def _ensure_compiled() -> Optional[ctypes.CDLL]:
    global _LIB, _COMPILE_ERROR
    if _LIB is not None:
        return _LIB
    if not _SRC.exists():
        _COMPILE_ERROR = f"Missing {_SRC}"
        return None
    needs_compile = (not _LIB_PATH.exists()) or (_SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime)
    if needs_compile:
        cmd = [
            "gcc",
            "-O3",
            "-march=native",
            "-std=c99",
            "-shared",
            "-fPIC",
            str(_SRC),
            "-o",
            str(_LIB_PATH),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
        except Exception as exc:
            _COMPILE_ERROR = str(exc)
            return None
        if proc.returncode != 0:
            _COMPILE_ERROR = proc.stderr.strip() or f"gcc exited with {proc.returncode}"
            return None

    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        fn = lib.siqs_sieve_blocked
        fn.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        fn.restype = ctypes.c_int32
        _LIB = lib
    except Exception as exc:
        _COMPILE_ERROR = str(exc)
        return None
    return _LIB


_ensure_compiled()
NATIVE_SIEVE_AVAILABLE: bool = _LIB is not None


def get_native_sieve_error() -> Optional[str]:
    """Return compilation/load error string if native sieve is unavailable."""
    return _COMPILE_ERROR


def sieve_blocked_c(
    sieve_len: int,
    block_size: int,
    primes: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    logp: np.ndarray,
    seg_thresh: np.ndarray,
    out_buf: np.ndarray | None = None,
) -> np.ndarray:
    """Run the L1-cache-blocked C99 sieve kernel and return surviving indices (int32)."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"Native C sieve unavailable: {_COMPILE_ERROR}")

    n_primes = int(primes.shape[0])
    num_segments = int(seg_thresh.shape[0])
    if out_buf is None or out_buf.shape[0] < sieve_len:
        out_buf = np.empty(sieve_len, dtype=np.int32)

    p_c = primes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    s1_c = s1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    s2_c = s2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    lp_c = logp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    th_c = seg_thresh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    out_c = out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    count = int(
        lib.siqs_sieve_blocked(
            ctypes.c_int32(sieve_len),
            ctypes.c_int32(block_size),
            ctypes.c_int32(n_primes),
            p_c,
            s1_c,
            s2_c,
            lp_c,
            ctypes.c_int32(num_segments),
            th_c,
            out_c,
            ctypes.c_int32(int(out_buf.shape[0])),
        )
    )
    if count < 0:
        raise RuntimeError(f"siqs_sieve_blocked failed with code {count}")
    return out_buf[:count]
