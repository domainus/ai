"""Python bindings and scaling benchmark for C99 + OpenMP Sparse SGE + Montgomery Block Lanczos GF(2)."""

from __future__ import annotations

import ctypes
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

_DIR = Path(__file__).resolve().parent
_HDR = _DIR / "c_gf2_lanczos.h"
_SRC = _DIR / "c_gf2_lanczos_lib.c"
_LIB_PATH = _DIR / "_c_gf2_lanczos.so"

_LIB: ctypes.CDLL | None = None
_COMPILE_ERROR: str | None = None


def _ensure_compiled() -> ctypes.CDLL | None:
    global _LIB, _COMPILE_ERROR
    if _LIB is not None:
        return _LIB
    if not _SRC.exists() or not _HDR.exists():
        _COMPILE_ERROR = f"Missing {_SRC} or {_HDR}"
        return None
    src_mtime = max(_SRC.stat().st_mtime, _HDR.stat().st_mtime)
    needs_compile = (not _LIB_PATH.exists()) or (src_mtime > _LIB_PATH.stat().st_mtime)
    if needs_compile:
        cmd = [
            "gcc",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-std=gnu99",
            "-Wall",
            "-Werror",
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
        f_solve = lib.gf2_solve_csc_c
        f_solve.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_double),
        ]
        f_solve.restype = ctypes.c_int

        f_dense = lib.gf2_bench_dense_gauss_c
        f_dense.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        f_dense.restype = ctypes.c_double
        _LIB = lib
    except Exception as exc:
        _COMPILE_ERROR = str(exc)
        return None
    return _LIB


_ensure_compiled()
GF2_LANCZOS_AVAILABLE: bool = _LIB is not None


def get_gf2_lanczos_error() -> str | None:
    return _COMPILE_ERROR


def solve_gf2_sparse_csc(
    n_rows: int,
    col_ptr: np.ndarray,
    col_rows: np.ndarray,
    n_threads: int = 0,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Solve sparse B * x == 0 (GF(2)) via C99 SGE + OpenMP Montgomery Block Lanczos."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GF2 Lanczos unavailable: {_COMPILE_ERROR}")
    cp = np.ascontiguousarray(col_ptr, dtype=np.int32)
    cr = np.ascontiguousarray(col_rows, dtype=np.int32)
    n_cols = int(len(cp) - 1)
    if n_cols <= 0 or n_rows <= 0:
        return [], {"n_vecs": 0}
    out_vecs = np.zeros(n_cols, dtype=np.uint64)
    stats_arr = np.zeros(8, dtype=np.float64)

    nv = int(
        lib.gf2_solve_csc_c(
            ctypes.c_int(int(n_rows)),
            ctypes.c_int(n_cols),
            cp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(int(n_threads)),
            out_vecs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            stats_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    if nv < 0:
        raise RuntimeError(f"gf2_solve_csc_c failed with {nv}")

    deps: list[list[int]] = []
    for k in range(nv):
        mask = np.uint64(1 << k)
        idxs = np.flatnonzero((out_vecs & mask) != 0).tolist()
        if idxs:
            deps.append(idxs)

    stats = {
        "m_act": int(stats_arr[0]),
        "n_act": int(stats_arr[1]),
        "n_merges": int(stats_arr[2]),
        "n_vecs": int(stats_arr[3]),
        "used_lanczos": bool(int(stats_arr[4])),
        "lanczos_iters": int(stats_arr[5]),
        "t_sge_ms": round(float(stats_arr[6]), 3),
        "t_solve_ms": round(float(stats_arr[7]), 3),
    }
    return deps, stats


def solve_gf2_sparse_cols(
    n_rows: int,
    cols: list[list[int]],
    n_threads: int = 0,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Convenience wrapper accepting list-of-row-lists columns."""
    n_cols = len(cols)
    col_ptr = np.zeros(n_cols + 1, dtype=np.int32)
    lengths = np.fromiter((len(c) for c in cols), dtype=np.int32, count=n_cols)
    np.cumsum(lengths, out=col_ptr[1:])
    total_nnz = int(col_ptr[-1])
    flat = [r for c in cols for r in c] if total_nnz > 0 else [0]
    col_rows = np.array(flat, dtype=np.int32)
    return solve_gf2_sparse_csc(n_rows, col_ptr, col_rows, n_threads=n_threads)


def benchmark_gf2_lanczos_vs_dense(
    sizes: tuple[int, ...] = (1_000, 2_500, 5_000, 10_000, 20_000, 35_000),
    seed: int = 7101,
) -> dict[str, Any]:
    """Benchmark C99 Sparse SGE + Montgomery Block Lanczos vs C99 Dense Gauss on factor-base-like matrices."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GF2 Lanczos unavailable: {_COMPILE_ERROR}")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for m_rows in sizes:
        n_cols = m_rows + 64
        # Realistic sieve weight ~16..24 with power-law concentration on first 15% rows (small primes)
        wt = 18
        small_cut = max(20, m_rows // 10)
        n_small = 7
        n_large = wt - n_small

        small_idx = rng.integers(0, small_cut, size=(n_cols, n_small), dtype=np.int32)
        large_idx = rng.integers(small_cut, m_rows, size=(n_cols, n_large), dtype=np.int32)
        mat_idx = np.concatenate([small_idx, large_idx], axis=1)
        col_ptr = np.arange(0, (n_cols + 1) * wt, wt, dtype=np.int32)
        col_rows = np.ascontiguousarray(mat_idx.ravel(), dtype=np.int32)

        t0 = time.perf_counter()
        deps, st = solve_gf2_sparse_csc(m_rows, col_ptr, col_rows, n_threads=8)
        lanczos_total_ms = (time.perf_counter() - t0) * 1000.0
        assert len(deps) >= 16

        # Run dense Gauss directly up to m=10_000; project/cap above to avoid OOM/multi-second stall
        dense_ms: float | None = None
        if m_rows <= 10_000:
            dense_ms = float(
                lib.gf2_bench_dense_gauss_c(
                    ctypes.c_int(m_rows),
                    ctypes.c_int(n_cols),
                    col_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    col_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
            )
            dense_ms = round(dense_ms, 2)

        rows.append({
            "n_rows": m_rows,
            "n_cols": n_cols,
            "m_act": st["m_act"],
            "n_act": st["n_act"],
            "n_merges": st["n_merges"],
            "n_vecs": len(deps),
            "lanczos_iters": st["lanczos_iters"],
            "t_sge_ms": st["t_sge_ms"],
            "t_lanczos_total_ms": round(lanczos_total_ms, 2),
            "dense_gauss_ms": dense_ms,
            "speedup_vs_dense": round(dense_ms / max(0.05, lanczos_total_ms), 2) if dense_ms is not None else None,
        })
    return {"rows": rows}
