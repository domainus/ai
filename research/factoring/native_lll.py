"""Auto-compiled C99 + GMP arbitrary-precision LLL wrapper."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Optional

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "c_lll.c"
_LIB_PATH = _DIR / "_c_lll.so"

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
            "-std=gnu99",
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
        fn = lib.gmp_lll_reduce
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_double,
            ctypes.c_int,
        ]
        fn.restype = ctypes.c_int

        bkz_fn = lib.gmp_bkz_reduce
        bkz_fn.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
        ]
        bkz_fn.restype = ctypes.c_int

        free_fn = lib.gmp_lll_free_strings
        free_fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
        free_fn.restype = None
        _LIB = lib
    except Exception as exc:
        _COMPILE_ERROR = str(exc)
        return None
    return _LIB


_ensure_compiled()
NATIVE_LLL_AVAILABLE: bool = _LIB is not None


def get_native_lll_error() -> Optional[str]:
    return _COMPILE_ERROR


def _marshal_and_run_lll(
    basis: list[list[int]],
    fn_name: str,
    extra_args: tuple,
    delta: float,
    prec_bits: int | None,
) -> list[list[int]]:
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"Native GMP LLL/BKZ unavailable: {_COMPILE_ERROR}")
    n_rows = len(basis)
    if n_rows <= 1:
        return [row[:] for row in basis]
    n_cols = len(basis[0])
    total = n_rows * n_cols

    hex_bytes = [format(int(x), "x").encode("ascii") for row in basis for x in row]
    in_arr = (ctypes.c_char_p * total)(*hex_bytes)
    out_arr = (ctypes.c_void_p * total)()
    prec = int(prec_bits) if prec_bits is not None else 0

    fn = getattr(lib, fn_name)
    rc = int(
        fn(
            ctypes.c_int(n_rows),
            ctypes.c_int(n_cols),
            in_arr,
            out_arr,
            *extra_args,
            ctypes.c_double(delta),
            ctypes.c_int(prec),
        )
    )
    if rc != 0:
        raise RuntimeError(f"{fn_name} failed with code {rc}")

    try:
        flat: list[int] = []
        for idx in range(total):
            ptr = out_arr[idx]
            s = ctypes.cast(ptr, ctypes.c_char_p).value.decode("ascii")
            flat.append(int(s, 16))
    finally:
        lib.gmp_lll_free_strings(ctypes.c_int(total), out_arr)

    return [flat[r * n_cols : (r + 1) * n_cols] for r in range(n_rows)]


def lll_gmp_c(
    basis: list[list[int]],
    delta: float = 0.99,
    prec_bits: int | None = None,
) -> list[list[int]]:
    """Run arbitrary-precision LLL in compiled C99 + GMP and return exact Python ints."""
    return _marshal_and_run_lll(basis, "gmp_lll_reduce", (), delta, prec_bits)


def bkz_gmp_c(
    basis: list[list[int]],
    beta: int = 12,
    max_tours: int = 4,
    delta: float = 0.99,
    prec_bits: int | None = None,
) -> list[list[int]]:
    """Run arbitrary-precision BKZ-beta with Schnorr-Euchner enumeration in C99 + GMP."""
    return _marshal_and_run_lll(
        basis,
        "gmp_bkz_reduce",
        (ctypes.c_int(int(beta)), ctypes.c_int(int(max_tours))),
        delta,
        prec_bits,
    )
