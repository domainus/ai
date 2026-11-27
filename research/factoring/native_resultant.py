"""Auto-compiled C99 + GMP Multi-Modular CRT bivariate resultant wrapper."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Optional

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "c_resultant.c"
_LIB_PATH = _DIR / "_c_resultant.so"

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
            "-I/home/linuxbrew/.linuxbrew/include",
            "-L/home/linuxbrew/.linuxbrew/lib",
            "-Wl,-rpath,/home/linuxbrew/.linuxbrew/lib",
            str(_SRC),
            "-lgmp",
            "-lm",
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
        fn = lib.gmp_bivar_resultant_y
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
        ]
        fn.restype = ctypes.c_int

        free_fn = lib.gmp_resultant_free
        free_fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        free_fn.restype = None
        _LIB = lib
    except Exception as exc:
        _COMPILE_ERROR = str(exc)
        return None
    return _LIB


_ensure_compiled()
NATIVE_RESULTANT_AVAILABLE: bool = _LIB is not None


def get_native_resultant_error() -> Optional[str]:
    return _COMPILE_ERROR


def resultant_y_c(
    poly_a: dict[tuple[int, int], int],
    poly_b: dict[tuple[int, int], int],
) -> list[int]:
    """Compute exact Res_y(A(x, y), B(x, y)) -> [c_0, c_1, ..., c_dx] via C99+GMP CRT.

    Polynomials map (deg_x, deg_y) -> integer coefficient. Returns [] if resultant is zero.
    """
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"Native GMP resultant unavailable: {_COMPILE_ERROR}")

    nz_a = {k: int(v) for k, v in poly_a.items() if v != 0}
    nz_b = {k: int(v) for k, v in poly_b.items() if v != 0}
    if not nz_a or not nz_b:
        return []

    dx_a = max(bx for bx, _ in nz_a)
    dy_a = max(cy for _, cy in nz_a)
    dx_b = max(bx for bx, _ in nz_b)
    dy_b = max(cy for _, cy in nz_b)

    stride_a = dx_a + 1
    grid_a = [b"0"] * ((dy_a + 1) * stride_a)
    for (bx, cy), val in nz_a.items():
        grid_a[cy * stride_a + bx] = format(val, "x").encode("ascii")

    stride_b = dx_b + 1
    grid_b = [b"0"] * ((dy_b + 1) * stride_b)
    for (bx, cy), val in nz_b.items():
        grid_b[cy * stride_b + bx] = format(val, "x").encode("ascii")

    arr_a = (ctypes.c_char_p * len(grid_a))(*grid_a)
    arr_b = (ctypes.c_char_p * len(grid_b))(*grid_b)
    out_deg = ctypes.c_int(-1)
    out_ptr = ctypes.POINTER(ctypes.c_void_p)()

    rc = int(
        lib.gmp_bivar_resultant_y(
            ctypes.c_int(dx_a),
            ctypes.c_int(dy_a),
            arr_a,
            ctypes.c_int(dx_b),
            ctypes.c_int(dy_b),
            arr_b,
            ctypes.byref(out_deg),
            ctypes.byref(out_ptr),
        )
    )
    if rc != 0:
        raise RuntimeError(f"gmp_bivar_resultant_y failed with code {rc}")

    deg = int(out_deg.value)
    if deg < 0 or not out_ptr:
        return []

    count = deg + 1
    try:
        out = []
        for idx in range(count):
            ptr = out_ptr[idx]
            s = ctypes.cast(ptr, ctypes.c_char_p).value.decode("ascii")
            out.append(int(s, 16))
        return out
    finally:
        lib.gmp_resultant_free(ctypes.c_int(count), out_ptr)
