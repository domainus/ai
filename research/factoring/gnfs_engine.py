"""Option 3B: End-to-End Native C99+GMP+OpenMP GNFS & Improvements (Montgomery (2,2), Special-Q+2LP, MNFS)."""

from __future__ import annotations

import ctypes
import importlib.util
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from research.factoring.classical_titans_lab import (
    _make_primitive,
    compute_murphy_alpha,
    compute_skewed_log_norm,
    eval_poly,
    exact_poly_resultant,
    falsify_scaling_claim,
    gnfs_base_m_poly,
    optimize_skewness,
    poly_roots_mod_prime,
    sieve_poly_pair_smoothness,
)
from research.factoring.math_utils import (
    FactorResult,
    factor_complete,
    generate_balanced_semiprime,
    is_probable_prime,
    legendre_symbol,
    tonelli_shanks,
    verify_factorization,
)
from research.factoring.moonshot_nonsmooth_lab import (
    _balanced_base_m_coeffs,
    _integer_kth_root,
    _score_rotations_root_sieve,
    gnfs_root_sieve_evolved_poly,
)

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "c_gnfs_engine.c"
_HDR = _DIR / "c_gf2_lanczos.h"
_CUDA_HDR = _DIR / "c_gnfs_cuda.h"
_CUDA_LA_HDR = _DIR / "c_gnfs_cuda_la.h"
_LIB_PATH = _DIR / "_c_gnfs_engine.so"

_LIB: ctypes.CDLL | None = None
_COMPILE_ERROR: str | None = None

_POLY_SRC = _DIR / "c_gnfs_polyselect.c"
_POLY_LIB_PATH = _DIR / "_c_gnfs_polyselect.so"
_POLY_LIB: ctypes.CDLL | None = None
_POLY_COMPILE_ERROR: str | None = None


def _ensure_polyselect_compiled() -> ctypes.CDLL | None:
    global _POLY_LIB, _POLY_COMPILE_ERROR
    if _POLY_LIB is not None:
        return _POLY_LIB
    if not _POLY_SRC.exists():
        _POLY_COMPILE_ERROR = f"Missing {_POLY_SRC}"
        return None
    needs_compile = (not _POLY_LIB_PATH.exists()) or (_POLY_SRC.stat().st_mtime > _POLY_LIB_PATH.stat().st_mtime)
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
            "-I/home/linuxbrew/.linuxbrew/include",
            "-L/home/linuxbrew/.linuxbrew/lib",
            "-Wl,-rpath,/home/linuxbrew/.linuxbrew/lib",
            str(_POLY_SRC),
            "-lgmp",
            "-lm",
            "-o",
            str(_POLY_LIB_PATH),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
        except Exception as exc:
            _POLY_COMPILE_ERROR = str(exc)
            return None
        if proc.returncode != 0:
            _POLY_COMPILE_ERROR = proc.stderr.strip() or f"gcc exited with {proc.returncode}"
            return None
    try:
        plib = ctypes.CDLL(str(_POLY_LIB_PATH))
        fn = plib.gnfs_polyselect_c
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_int
        _POLY_LIB = plib
    except Exception as exc:
        _POLY_COMPILE_ERROR = str(exc)
        return None
    return _POLY_LIB


def _find_nvrtc_lib_path() -> str | None:
    try:
        spec = importlib.util.find_spec("nvidia.cu13")
        if spec and spec.submodule_search_locations:
            for base in spec.submodule_search_locations:
                p = Path(base) / "lib" / "libnvrtc.so.13"
                if p.exists():
                    return str(p)
    except Exception:
        pass
    for root in (Path(sys.prefix), Path(sys.base_prefix)):
        cands = list(root.glob("lib/python*/site-packages/nvidia/cu13/lib/libnvrtc.so.13"))
        if cands:
            return str(cands[0])
    return None


def _ensure_compiled() -> ctypes.CDLL | None:
    global _LIB, _COMPILE_ERROR
    if _LIB is not None:
        return _LIB
    if not _SRC.exists() or not _HDR.exists() or not _CUDA_HDR.exists() or not _CUDA_LA_HDR.exists():
        _COMPILE_ERROR = f"Missing {_SRC}, {_HDR}, {_CUDA_HDR}, or {_CUDA_LA_HDR}"
        return None
    src_mtime = max(_SRC.stat().st_mtime, _HDR.stat().st_mtime, _CUDA_HDR.stat().st_mtime, _CUDA_LA_HDR.stat().st_mtime)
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
            "-I/home/linuxbrew/.linuxbrew/include",
            "-L/home/linuxbrew/.linuxbrew/lib",
            "-Wl,-rpath,/home/linuxbrew/.linuxbrew/lib",
            str(_SRC),
            "-lgmp",
            "-lm",
            "-ldl",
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

        f_sqrt = lib.gnfs_alg_sqrt_test_c
        f_sqrt.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        f_sqrt.restype = ctypes.c_int

        f_gnfs = lib.gnfs_factor_c
        f_gnfs.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        f_gnfs.restype = ctypes.c_int

        f_mnfs = lib.mnfs_factor_c
        f_mnfs.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        f_mnfs.restype = ctypes.c_int

        f_sqrt_b = lib.gnfs_sqrt_bench_c
        f_sqrt_b.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        f_sqrt_b.restype = ctypes.c_int

        f_gnfs_v2 = lib.gnfs_factor_v2_c
        f_gnfs_v2.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        f_gnfs_v2.restype = ctypes.c_int

        f_fk = lib.gnfs_test_fk_enum_c
        f_fk.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
        ]
        f_fk.restype = ctypes.c_int

        f_mr = lib.gnfs_test_mr64_c
        f_mr.argtypes = [ctypes.c_uint64]
        f_mr.restype = ctypes.c_int

        f_flt = lib.gnfs_test_filter_c
        f_flt.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        f_flt.restype = ctypes.c_int

        f_sgcd = lib.gnfs_test_safegcd_rh_c
        f_sgcd.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        f_sgcd.restype = ctypes.c_int

        f_fkv = lib.gnfs_test_fk_avx2_c
        f_fkv.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        f_fkv.restype = ctypes.c_int

        f_set_nvrtc = lib.gnfs_cuda_set_nvrtc_path_c
        f_set_nvrtc.argtypes = [ctypes.c_char_p]
        f_set_nvrtc.restype = None

        f_gpu_avail = lib.gnfs_gpu_available_c
        f_gpu_avail.argtypes = []
        f_gpu_avail.restype = ctypes.c_int

        f_gnfs_v3 = lib.gnfs_factor_v3_c
        f_gnfs_v3.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        f_gnfs_v3.restype = ctypes.c_int

        f_gpu_par = lib.gnfs_test_gpu_sieve_parity_c
        f_gpu_par.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        f_gpu_par.restype = ctypes.c_int

        f_gpu_la_par = lib.gnfs_test_gpu_lanczos_parity_c
        f_gpu_la_par.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
        ]
        f_gpu_la_par.restype = ctypes.c_int

        nvrtc_cand = _find_nvrtc_lib_path()
        if nvrtc_cand:
            f_set_nvrtc(nvrtc_cand.encode("utf-8"))

        _LIB = lib
    except Exception as exc:
        _COMPILE_ERROR = str(exc)
        return None
    return _LIB


_ensure_compiled()
GNFS_ENGINE_AVAILABLE: bool = _LIB is not None


def get_gnfs_engine_error() -> str | None:
    return _COMPILE_ERROR


def _poly_hex_array(coeffs: list[int]):
    hex_b = [format(int(c), "x").encode("ascii") for c in coeffs]
    return (ctypes.c_char_p * len(hex_b))(*hex_b), hex_b


def _is_irreducible_over_q_small(coeffs: list[int]) -> bool:
    """Exact irreducibility test over Z[x] for low-degree GNFS polynomials (up to deg 5)."""
    d = len(coeffs) - 1
    if d <= 1:
        return True
    if coeffs[0] == 0 or coeffs[-1] == 0:
        return False
    if d == 2:
        disc = coeffs[1] * coeffs[1] - 4 * coeffs[2] * coeffs[0]
        if disc < 0:
            return True
        s = math.isqrt(disc)
        return s * s != disc
    from sympy import Poly, Symbol, ZZ
    return bool(Poly([int(c) for c in reversed(coeffs)], Symbol("x"), domain=ZZ).is_irreducible)


def test_fk_enum_c(p: int, rh: int, i_q: int, j_q: int, max_out: int = 16384) -> list[tuple[int, int]]:
    """Invoke C99 Franke-Kleinjung 2D lattice enumerator for parity testing against brute force."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    ox = (ctypes.c_int32 * max_out)()
    oj = (ctypes.c_int32 * max_out)()
    cnt = int(lib.gnfs_test_fk_enum_c(int(p), int(rh), int(i_q), int(j_q), ox, oj, int(max_out)))
    if cnt < 0:
        raise RuntimeError(f"gnfs_test_fk_enum_c returned {cnt} for p={p}, rh={rh}, I_q={i_q}, J_q={j_q}")
    return [(int(ox[k]), int(oj[k])) for k in range(cnt)]


def test_mr64_c(n: int) -> bool:
    """Invoke C99 CIOS Montgomery Miller-Rabin 64-bit primality test."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    return bool(int(lib.gnfs_test_mr64_c(ctypes.c_uint64(int(n)))))


def test_safegcd_rh_c(ps: list[int], aps: list[int], negbs: list[int]) -> list[int]:
    """Invoke C99 AVX2 Bernstein-Yang 8-wide safegcd computing rh = (negB * inv(Ap)) mod p."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    n = len(ps)
    if len(aps) != n or len(negbs) != n:
        raise ValueError("ps, aps, negbs must have equal length")
    if n == 0:
        return []
    c_p = (ctypes.c_uint32 * n)(*(int(x) for x in ps))
    c_ap = (ctypes.c_uint32 * n)(*(int(x) for x in aps))
    c_nb = (ctypes.c_uint32 * n)(*(int(x) for x in negbs))
    c_out = (ctypes.c_uint32 * n)()
    rc = int(lib.gnfs_test_safegcd_rh_c(ctypes.c_int(n), c_p, c_ap, c_nb, c_out))
    if rc != 0:
        raise RuntimeError(f"gnfs_test_safegcd_rh_c failed with {rc}")
    return [int(c_out[i]) for i in range(n)]


def test_fk_avx2_c(ps: list[int], rhs: list[int], w: int) -> list[tuple[int, int, int, int]]:
    """Invoke C99 AVX2 8-wide Franke-Kleinjung 2D lattice basis reduction."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    n = len(ps)
    if len(rhs) != n:
        raise ValueError("ps and rhs must have equal length")
    if n == 0:
        return []
    c_p = (ctypes.c_uint32 * n)(*(int(x) for x in ps))
    c_rh = (ctypes.c_uint32 * n)(*(int(x) for x in rhs))
    c_a0 = (ctypes.c_int32 * n)()
    c_b0 = (ctypes.c_int32 * n)()
    c_a1 = (ctypes.c_int32 * n)()
    c_b1 = (ctypes.c_int32 * n)()
    rc = int(lib.gnfs_test_fk_avx2_c(ctypes.c_int(n), c_p, c_rh, ctypes.c_int32(int(w)), c_a0, c_b0, c_a1, c_b1))
    if rc != 0:
        raise RuntimeError(f"gnfs_test_fk_avx2_c failed with {rc}")
    return [(int(c_a0[i]), int(c_b0[i]), int(c_a1[i]), int(c_b1[i])) for i in range(n)]


def test_filter_c(n_rows: int, cols: list[list[int]]) -> dict[str, int]:
    """Invoke C99 Cavallar 2/3/4-way filter + Block Lanczos solver and verify GF(2) nullspace vectors."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    n_cols = len(cols)
    flat: list[int] = []
    ptr = [0]
    for col in cols:
        flat.extend(int(r) for r in col)
        ptr.append(len(flat))
    c_ptr = (ctypes.c_int32 * (n_cols + 1))(*ptr)
    c_rows = (ctypes.c_int32 * (len(flat) if flat else 1))(*(flat if flat else [0]))
    m_out = ctypes.c_int(0)
    n_out = ctypes.c_int(0)
    merges_out = ctypes.c_int(0)
    vecs_out = ctypes.c_int(0)
    ver_out = ctypes.c_int(0)
    rc = int(
        lib.gnfs_test_filter_c(
            ctypes.c_int(int(n_rows)),
            ctypes.c_int(int(n_cols)),
            c_ptr,
            c_rows,
            ctypes.byref(m_out),
            ctypes.byref(n_out),
            ctypes.byref(merges_out),
            ctypes.byref(vecs_out),
            ctypes.byref(ver_out),
        )
    )
    if rc != 0:
        raise RuntimeError(f"gnfs_test_filter_c failed with {rc}")
    return {
        "m_act": int(m_out.value),
        "n_act": int(n_out.value),
        "n_merges": int(merges_out.value),
        "n_vecs": int(vecs_out.value),
        "verified_vecs": int(ver_out.value),
    }


def test_alg_sqrt_standalone_c(
    n: int,
    f_coeffs: list[int],
    m_root: int,
    pairs: list[tuple[int, int]],
    b_alg_hint: int = 1000,
) -> int | None:
    """Invoke C99 Hensel p-adic algebraic square root directly for verification."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    deg = len(f_coeffs) - 1
    arr, _keep = _poly_hex_array(f_coeffs)
    npairs = len(pairs)
    a_arr = (ctypes.c_int64 * npairs)(*(int(a) for a, _ in pairs))
    b_arr = (ctypes.c_int64 * npairs)(*(int(b) for _, b in pairs))
    out_buf = ctypes.create_string_buffer(4096)

    rc = int(
        lib.gnfs_alg_sqrt_test_c(
            format(int(n), "x").encode("ascii"),
            ctypes.c_int(deg),
            arr,
            format(int(m_root), "x").encode("ascii"),
            ctypes.c_int(npairs),
            a_arr,
            b_arr,
            ctypes.c_int(int(b_alg_hint)),
            out_buf,
            ctypes.c_size_t(len(out_buf)),
        )
    )
    if rc == 1:
        return int(out_buf.value.decode("ascii"), 16)
    return None


def bench_alg_sqrt_ablation_c(
    n: int,
    f_coeffs: list[int],
    m_root: int,
    pairs: list[tuple[int, int]],
    b_alg_hint: int = 2000,
) -> dict[str, Any]:
    """Compare Fast Signed-Tree Hensel vs Montgomery Ideal-Reduction Sqrt in C99."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    deg = len(f_coeffs) - 1
    arr, _keep = _poly_hex_array(f_coeffs)
    npairs = len(pairs)
    a_arr = (ctypes.c_int64 * npairs)(*(int(a) for a, _ in pairs))
    b_arr = (ctypes.c_int64 * npairs)(*(int(b) for _, b in pairs))
    out_stats = (ctypes.c_double * 5)()
    rc = int(
        lib.gnfs_sqrt_bench_c(
            format(int(n), "x").encode("ascii"),
            ctypes.c_int(deg),
            arr,
            format(int(m_root), "x").encode("ascii"),
            ctypes.c_int(npairs),
            a_arr,
            b_arr,
            ctypes.c_int(int(b_alg_hint)),
            out_stats,
        )
    )
    return {
        "ok": rc == 1,
        "deg": deg,
        "n_pairs": npairs,
        "hensel_ms": round(float(out_stats[0]), 3),
        "mont_ms": round(float(out_stats[1]), 3),
        "hensel_peak_bits": int(out_stats[2]),
        "mont_peak_bits": int(out_stats[3]),
        "match_ok": bool(int(round(float(out_stats[4])))),
    }


# ---------------------------------------------------------------------------
# GNFS Improvements #1 & #2: Montgomery (2, 2) Dual Quadratic & MNFS Polys
# ---------------------------------------------------------------------------


def montgomery_two_quadratics_evolved(
    n: int,
    n_primes: int = 80,
    b_alpha: int = 150,
) -> dict[str, Any]:
    """Construct balanced O(N^{1/4})-norm Montgomery (2, 2) dual-quadratic pair with |Res(f1, f2)| == N."""
    sqrt_n = math.isqrt(n)
    if sqrt_n < 16:
        raise ValueError("n too small for Montgomery two-quadratics")

    best: dict[str, Any] | None = None
    cands_checked = 0
    for scale_num, scale_den in ((1, 1), (3, 4), (4, 3), (3, 5), (5, 3)):
        p_start = (sqrt_n * scale_num) // scale_den
        if p_start < 17:
            p_start = 17
        if (p_start & 1) == 0:
            p_start += 1
        p = p_start
        hits = 0
        per_scale = max(6, n_primes // 5)
        while hits < per_scale:
            if is_probable_prime(p) and n % p != 0 and legendre_symbol(n, p) == 1:
                hits += 1
                cands_checked += 1
                b0 = tonelli_shanks(n, p)
                if b0 > (p >> 1):
                    b0 = p - b0
                if b0 == 0:
                    p += 2
                    continue
                A = p
                B = b0
                C = (B * B - n) // A
                inv_B = pow(B, -1, A)
                r = (C * inv_B) % A

                v1 = [1, r, (B * r - C) // A]
                v2 = [0, A, B]
                while True:
                    n1 = v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]
                    n2 = v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]
                    if n1 > n2:
                        v1, v2 = v2, v1
                        n1, n2 = n2, n1
                    d12 = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
                    q_mu = (2 * d12 + n1) // (2 * n1) if d12 >= 0 else -((-2 * d12 + n1) // (2 * n1))
                    if q_mu == 0:
                        break
                    v_next = [v2[i] - q_mu * v1[i] for i in range(3)]
                    n_next = v_next[0] * v_next[0] + v_next[1] * v_next[1] + v_next[2] * v_next[2]
                    if n_next >= n2:
                        break
                    v2 = v_next

                base_f1 = [v1[2], v1[1], v1[0]]
                base_f2 = [v2[2], v2[1], v2[0]]
                m = (-B * pow(A, -1, n)) % n

                # Local unimodular rotation search on (f1, f2) preserving exact |Res(f1, f2)| == N!
                for u1 in (-1, 0, 1):
                    cand_a = [base_f1[k] + u1 * base_f2[k] for k in range(3)]
                    cand_b = base_f2[:]
                    f1 = _make_primitive(cand_a)
                    f2 = _make_primitive(cand_b)
                    if len(f1) != 3 or len(f2) != 3:
                        continue
                    if not (_is_irreducible_over_q_small(f1) and _is_irreducible_over_q_small(f2)):
                        continue
                    if exact_poly_resultant(f1, f2) == 0:
                        continue
                    if (eval_poly(f1, m) % n) != 0 or (eval_poly(f2, m) % n) != 0:
                        continue
                    sk1, _ = optimize_skewness(f1)
                    sk2, _ = optimize_skewness(f2)
                    sk = math.sqrt(max(1e-3, sk1 * sk2))
                    ln = compute_skewed_log_norm(f1, sk) + compute_skewed_log_norm(f2, sk)
                    al1 = compute_murphy_alpha(f1, b_alpha=b_alpha)
                    al2 = compute_murphy_alpha(f2, b_alpha=b_alpha)
                    sc = ln + al1 + al2
                    if best is None or sc < best["score"]:
                        best = {
                            "method": "montgomery_2_2",
                            "degree_g": 2,
                            "degree_f": 2,
                            "m": m,
                            "g": f1,
                            "f": f2,
                            "skew": sk,
                            "alpha_g": al1,
                            "alpha_f": al2,
                            "alpha": al1 + al2,
                            "score": sc,
                            "max_coeff_bits": max(abs(c).bit_length() for c in f1 + f2),
                        }
            p += 2

    if best is None:
        raise RuntimeError(f"Montgomery (2,2) failed for {n.bit_length()}b N after {cands_checked} primes")
    res = exact_poly_resultant(best["g"], best["f"])
    assert abs(res) == n, (abs(res), n)
    return best


def mnfs_multi_field_polys(
    n: int,
    degree: int = 3,
    b_alpha: int = 150,
) -> dict[str, Any]:
    """Select one linear g(x)=x-m and TWO distinct low-Murphy irreducible cubics (f1, f2) for MNFS (V=2)."""
    base = gnfs_root_sieve_evolved_poly(n, degree=degree, b_alpha=b_alpha)
    m = int(base["m"])
    f1 = _make_primitive(base["f"])
    g = base["g"]

    # Generate distinct second cubic by scanning top 2D root-sieve peaks around base f1
    peaks = _score_rotations_root_sieve(f1, m, u_max=10, v_max=40, p_bound=53)
    best_f2: list[int] | None = None
    best_f2_score = 1e18
    cands_uv = [(u, v) for _, u, v in peaks[:24]] + [(0, dv) for dv in range(-6, 7) if dv != 0]
    seen_f2: set[tuple[int, ...]] = {tuple(f1)}

    for u, v in cands_uv:
        f_rot = f1[:]
        while len(f_rot) < 3:
            f_rot.append(0)
        f_rot[0] -= v * m
        f_rot[1] += v - u * m
        f_rot[2] += u
        f_rot = _make_primitive(f_rot)
        if tuple(f_rot) in seen_f2 or len(f_rot) - 1 != degree:
            continue
        seen_f2.add(tuple(f_rot))
        if not _is_irreducible_over_q_small(f_rot):
            continue
        if abs(exact_poly_resultant(g, f_rot)) != n:
            continue
        sk, lf = optimize_skewness(f_rot)
        if lf > best_f2_score + 4.0:
            continue
        al = compute_murphy_alpha(f_rot, b_alpha=b_alpha)
        sc = lf + compute_skewed_log_norm(g, sk) + al
        if sc < best_f2_score:
            best_f2_score = sc
            best_f2 = f_rot

    if best_f2 is None:
        # Fallback: minimal non-zero rotation (0, 1)
        for v in (1, -1, 2, -2, 3, -3):
            f_rot = f1[:]
            f_rot[0] -= v * m
            f_rot[1] += v
            f_rot = _make_primitive(f_rot)
            if tuple(f_rot) != tuple(f1) and _is_irreducible_over_q_small(f_rot):
                best_f2 = f_rot
                break
    assert best_f2 is not None
    return {
        "method": "mnfs_v2",
        "m": m,
        "g": g,
        "f1": f1,
        "f2": best_f2,
        "score_1": base["score"],
        "score_2": best_f2_score,
    }


def _gen_smooth_ads(limit: int, base_mult: int = 60) -> list[int]:
    """Generate 23-smooth multiples of base_mult up to limit for Kleinjung a_d search."""
    if limit < base_mult:
        return []
    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23)
    vals = {1}
    for p in primes:
        nxt = set(vals)
        for v in vals:
            x = v * p
            while x * base_mult <= limit:
                nxt.add(x)
                x *= p
        vals = nxt
    return sorted(v * base_mult for v in vals if v * base_mult <= limit)


def _build_dickman_rho_table(max_u: float = 14.0, step: float = 0.01) -> list[float]:
    """Precompute Dickman's rho(u) on [0, max_u] via positive trapezoid integral u*rho(u) = int_{u-1}^{u} rho(t) dt."""
    n_steps = int(round(max_u / step))
    tab = [1.0] * (n_steps + 1)
    i1 = int(round(1.0 / step))
    i2 = int(round(2.0 / step))
    for i in range(i1 + 1, min(i2, n_steps) + 1):
        tab[i] = 1.0 - math.log(i * step)
    for i in range(i2 + 1, n_steps + 1):
        u = i * step
        s = 0.5 * tab[i - i1] + sum(tab[i - i1 + 1 : i])
        tab[i] = (s * step) / (u - 0.5 * step)
    return tab


_DICKMAN_STEP = 0.01
_DICKMAN_MAX_U = 14.0
_DICKMAN_RHO_TAB = _build_dickman_rho_table(_DICKMAN_MAX_U, _DICKMAN_STEP)


def dickman_rho(u: float) -> float:
    """Return Dickman's smoothness density rho(u) via linearly interpolated ODE table."""
    if u <= 1.0:
        return 1.0
    if u <= 2.0:
        return 1.0 - math.log(u)
    pos = u / _DICKMAN_STEP
    idx = int(pos)
    if idx >= len(_DICKMAN_RHO_TAB) - 1:
        return _DICKMAN_RHO_TAB[-1]
    frac = pos - idx
    return _DICKMAN_RHO_TAB[idx] * (1.0 - frac) + _DICKMAN_RHO_TAB[idx + 1] * frac


def _scale_poly_for_eval(coeffs: list[int]) -> tuple[float, list[float]]:
    max_abs = max((abs(ci) for ci in coeffs), default=1)
    if max_abs <= 1:
        return 0.0, [float(ci) for ci in coeffs]
    nb = max_abs.bit_length()
    if nb <= 900:
        return math.log(float(max_abs)), [ci / float(max_abs) for ci in coeffs]
    shift = nb - 400
    shifted = [float(ci >> shift) for ci in coeffs]
    m2 = max((abs(v) for v in shifted), default=1.0)
    if m2 <= 0.0:
        m2 = 1.0
    return math.log(m2) + shift * math.log(2.0), [v / m2 for v in shifted]


def compute_murphy_e(
    g: list[int],
    f: list[int],
    skew: float,
    b0: float,
    b1: float,
    area: float,
    q_avg: float,
    alpha_f: float,
    alpha_g: float = 0.0,
    n_samples: int = 128,
) -> float:
    """Estimate Murphy's E(F, g, s) by quadrature over the Special-Q sieve ellipse."""
    if skew <= 0.0 or b0 <= 2.0 or b1 <= 2.0 or area <= 0.0 or q_avg <= 1.0:
        return 0.0
    R = math.sqrt(area * q_avg)
    ln_b0 = math.log(b0)
    ln_b1 = math.log(b1)
    ln_q = math.log(q_avg)
    df = len(f) - 1
    if df <= 0 or len(g) < 2:
        return 0.0
    lf_sc, sf = _scale_poly_for_eval(f)
    lg_sc, sg = _scale_poly_for_eval(g)
    sx = math.sqrt(skew)
    sy = 1.0 / sx
    k_pts = max(8, int(n_samples))
    c_bin = math.pi / (2.0 * math.e * k_pts)
    tot = 0.0
    for k in range(k_pts):
        th = (k + 0.5) * math.pi / k_pts
        ct = math.cos(th)
        st = math.sin(th)
        x = R * sx * ct
        y = R * sy * st
        dx = -R * sx * st
        dy = R * sy * ct
        vf = 0.0
        dfx = 0.0
        dfy = 0.0
        for i, ci in enumerate(sf):
            if ci != 0.0:
                vf += ci * (x ** i) * (y ** (df - i))
                if i > 0:
                    dfx += i * ci * (x ** (i - 1)) * (y ** (df - i))
                if i < df:
                    dfy += (df - i) * ci * (x ** i) * (y ** (df - 1 - i))
        dvf = dfx * dx + dfy * dy
        vf_eff = math.hypot(vf, c_bin * dvf)
        vg = sg[1] * x + sg[0] * y
        dvg = sg[1] * dx + sg[0] * dy
        vg_eff = math.hypot(vg, c_bin * dvg)
        ln_f = lf_sc + math.log(max(1e-300, vf_eff)) - ln_q + alpha_f
        ln_g = lg_sc + math.log(max(1e-300, vg_eff)) + alpha_g
        ug = max(1.0, ln_g / ln_b0)
        uf = max(1.0, ln_f / ln_b1)
        tot += dickman_rho(ug) * dickman_rho(uf)
    return tot / k_pts


def _optimize_joint_murphy_skew(
    g: list[int],
    f: list[int],
    b0: float,
    b1: float,
    area: float,
    q_avg: float,
    alpha_f: float,
    sk_seed: float,
) -> tuple[float, float]:
    """16-step golden-section search maximizing compute_murphy_e(g, f, s) over [sk_seed/16, 5e5]."""
    lo_s = max(1.0, sk_seed / 16.0)
    hi_s = min(500000.0, max(sk_seed * 16.0, 4096.0))
    if hi_s <= lo_s * 1.05:
        return sk_seed, compute_murphy_e(g, f, sk_seed, b0, b1, area, q_avg, alpha_f)
    lo = math.log(lo_s)
    hi = math.log(hi_s)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    e1 = compute_murphy_e(g, f, math.exp(x1), b0, b1, area, q_avg, alpha_f)
    e2 = compute_murphy_e(g, f, math.exp(x2), b0, b1, area, q_avg, alpha_f)
    for _ in range(16):
        if e1 > e2:
            hi, x2, e2 = x2, x1, e1
            x1 = hi - phi * (hi - lo)
            e1 = compute_murphy_e(g, f, math.exp(x1), b0, b1, area, q_avg, alpha_f)
        else:
            lo, x1, e1 = x1, x2, e2
            x2 = lo + phi * (hi - lo)
            e2 = compute_murphy_e(g, f, math.exp(x2), b0, b1, area, q_avg, alpha_f)
    best_s = math.exp(0.5 * (lo + hi))
    best_e = compute_murphy_e(g, f, best_s, b0, b1, area, q_avg, alpha_f)
    if e1 > best_e:
        best_e, best_s = e1, math.exp(x1)
    if e2 > best_e:
        best_e, best_s = e2, math.exp(x2)
    return best_s, best_e


def _kleinjung_deg_evolved_core(n: int, degree: int, b_alpha: int = 400) -> dict[str, Any]:
    """Select an irreducible deg-4 or deg-5 Kleinjung (1, d) GNFS polynomial optimizing exact Murphy-E."""
    bits = n.bit_length()
    if bits <= 150:
        ad_max_small = min(12000, max(1200, int(2.0 ** (bits / 10.5))))
        ad_max_ext = ad_max_small
    elif degree == 4:
        ad_max_small = min(1 << 24, max(60000, int(2.0 ** (bits / 10.5))))
        ad_max_ext = min(1 << 26, max(ad_max_small, int(2.0 ** (bits / 9.5))))
    else:
        ad_max_small = min(1 << 20, max(24000, int(2.0 ** (bits / 12.5))))
        ad_max_ext = min(1 << 22, max(ad_max_small, int(2.0 ** (bits / 11.5))))

    b0_p, b1_p, a_lim_p, b_lim_p = _select_gnfs_params(bits, f"kleinjung_1{degree}_sq")
    b0_f = float(max(500, b0_p))
    b1_f = float(max(700, b1_p))
    area_f = float(max(200000, 2 * a_lim_p * b_lim_p))
    q_avg_f = float(max(b1_p * 3.0, 20000.0))

    ads = _gen_smooth_ads(ad_max_ext, base_mult=60)
    ads_set = set(ads)
    for fallback_ad in (1, 12, 24, 30, 36, 48, 60):
        if fallback_ad not in ads_set:
            ads.append(fallback_ad)
    ads = [ad for ad in sorted(set(ads)) if pow(ad, degree + 2) < n]

    pre_small: list[tuple[float, int, list[int]]] = []
    pre_ext: list[tuple[float, int, list[int]]] = []
    for ad in ads:
        m_est = _integer_kth_root(n // ad, degree)
        best_m = m_est
        best_err = abs(n - ad * pow(m_est, degree))
        for dm in (-1, 1, 2):
            mc = m_est + dm
            if mc >= 4:
                err = abs(n - ad * pow(mc, degree))
                if err < best_err:
                    best_m, best_err = mc, err
        if ad * (degree + 1) >= max(8, best_m // 2):
            continue
        f = _balanced_base_m_coeffs(n, best_m, degree, target_ad=ad)
        if len(f) != degree + 1 or f[degree] == 0:
            continue
        c0 = max(1, abs(f[0]))
        c_mid = max(1, abs(f[degree - 2]))
        cd = max(1, abs(f[degree]))
        s1 = (c0 / cd) ** (1.0 / degree)
        s2 = math.sqrt(c_mid / cd)
        sk = max(1.0, min(5e5, max(s1, s2)))
        ln_f = max(math.log(max(1, abs(f[i]))) + (i - 0.5 * degree) * math.log(sk) for i in range(degree + 1))
        ln_g = math.log(max(math.sqrt(sk), best_m / math.sqrt(sk)))
        rec = (ln_f + ln_g, best_m, f)
        pre_ext.append(rec)
        if ad <= ad_max_small:
            pre_small.append(rec)

    if not pre_ext:
        base = gnfs_root_sieve_evolved_poly(n, degree=degree, ad_pool=(1, 12, 24, 30, 60), u_max=16, v_max=64, b_alpha=min(b_alpha, 150))
        m = int(base["m"])
        f = _make_primitive(base["f"])
        g = _make_primitive(base["g"])
        best_skew, best_me = optimize_skewness(f)[0], 0.0
        al = compute_murphy_alpha(f, b_alpha=min(b_alpha, 400))
        best_skew, best_me = _optimize_joint_murphy_skew(g, f, b0_f, b1_f, area_f, q_avg_f, al, best_skew)
    else:
        pre_small.sort(key=lambda x: x[0])
        pre_ext.sort(key=lambda x: x[0])
        n_s2_half = 24 if bits <= 180 else 60
        seen_s1: set[tuple[int, int]] = set()
        stage1_list: list[tuple[float, int, list[int]]] = []
        for rec in pre_small[:n_s2_half] + pre_ext[:n_s2_half]:
            key = (rec[2][degree], rec[1])
            if key not in seen_s1:
                seen_s1.add(key)
                stage1_list.append(rec)

        stage2: list[tuple[float, int, list[int], list[int], float]] = []
        for _, m_c, f_c in stage1_list:
            g_c = [-m_c, 1]
            sk_c, _ = optimize_skewness(f_c)
            al_q = compute_murphy_alpha(f_c, b_alpha=80)
            best_s2_sk = sk_c
            best_s2_me = compute_murphy_e(g_c, f_c, sk_c, b0_f, b1_f, area_f, q_avg_f, al_q)
            for sk_try in (max(1.0, sk_c * 0.45), min(500000.0, sk_c * 2.5)):
                me_try = compute_murphy_e(g_c, f_c, sk_try, b0_f, b1_f, area_f, q_avg_f, al_q)
                if me_try > best_s2_me:
                    best_s2_me, best_s2_sk = me_try, sk_try
            stage2.append((best_s2_me, m_c, f_c, g_c, best_s2_sk))
        stage2.sort(key=lambda x: x[0], reverse=True)

        n_s3 = 5 if bits <= 180 else 10
        u_max = 12 if bits <= 180 else 20
        v_max = 40 if bits <= 180 else 96
        p_bnd = 53 if bits <= 180 else 73
        n_peaks = 12 if bits <= 180 else 20
        b_alpha_full = min(b_alpha, 400)

        pre_s3: list[tuple[float, int, list[int], list[int], float, float]] = []
        for _, m_c, f0, g_c, sk0 in stage2[:n_s3]:
            cands = [(0, 0)]
            peaks = _score_rotations_root_sieve(f0, m_c, u_max=u_max, v_max=v_max, p_bound=p_bnd)
            cands.extend((u, v) for _, u, v in peaks[:n_peaks])
            for idx_r, (u, v) in enumerate(cands):
                if u == 0 and v == 0:
                    f_rot = f0[:]
                else:
                    f_rot = f0[:]
                    while len(f_rot) < degree + 1:
                        f_rot.append(0)
                    f_rot[0] -= v * m_c
                    f_rot[1] += v - u * m_c
                    f_rot[2] += u
                f_rot_p = _make_primitive(f_rot)
                if len(f_rot_p) != degree + 1 or f_rot_p[degree] == 0:
                    continue
                if not _is_irreducible_over_q_small(f_rot_p):
                    continue
                if abs(exact_poly_resultant(g_c, f_rot_p)) != n:
                    continue
                sk_r, _ = optimize_skewness(f_rot_p) if (u != 0 or idx_r == 0) else (sk0, 0.0)
                al_r = compute_murphy_alpha(f_rot_p, b_alpha=b_alpha_full)
                me_r = compute_murphy_e(g_c, f_rot_p, sk_r, b0_f, b1_f, area_f, q_avg_f, al_r)
                pre_s3.append((me_r, m_c, f_rot_p, g_c, sk_r, al_r))

        if not pre_s3:
            fb_poly = gnfs_base_m_poly(n, degree=degree, b_alpha=b_alpha_full)
            m = int(fb_poly["m"])
            g = _make_primitive(fb_poly["g"])
            f = _make_primitive(fb_poly["f"])
            sk_seed, _ = optimize_skewness(f)
            al = compute_murphy_alpha(f, b_alpha=b_alpha_full)
            best_skew, best_me = _optimize_joint_murphy_skew(g, f, b0_f, b1_f, area_f, q_avg_f, al, sk_seed)
        else:
            pre_s3.sort(key=lambda x: x[0], reverse=True)
            n_refine = 10 if bits <= 180 else 24
            best_refined: tuple[float, int, list[int], list[int], float, float] | None = None
            for _, m_c, f_cand, g_cand, sk_cand, al_cand in pre_s3[:n_refine]:
                opt_sk, opt_me = _optimize_joint_murphy_skew(g_cand, f_cand, b0_f, b1_f, area_f, q_avg_f, al_cand, sk_cand)
                if best_refined is None or opt_me > best_refined[0]:
                    best_refined = (opt_me, m_c, f_cand, g_cand, opt_sk, al_cand)
            assert best_refined is not None
            best_me, m, f, g, best_skew, al = best_refined

    lf_out = compute_skewed_log_norm(f, best_skew)
    lg_out = compute_skewed_log_norm(g, best_skew)
    sc = lf_out + lg_out + al

    return {
        "method": f"kleinjung_1_{degree}",
        "degree_g": 1,
        "degree_f": degree,
        "m": m,
        "g": g,
        "f": f,
        "skew": float(best_skew),
        "log_norm_f": float(lf_out),
        "log_norm_g": float(lg_out),
        "alpha": float(al),
        "murphy_e": float(best_me),
        "score": float(sc),
        "max_coeff_bits": max(abs(c).bit_length() for c in f + g),
    }


def kleinjung_polyselect_c(
    n: int,
    degree: int = 4,
    b_alpha: int = 400,
    n_threads: int = 0,
) -> dict[str, Any] | None:
    """Native C99+OpenMP Kleinjung polynomial selection (Pool A non-monic l1=p1*p2 + Pool B wide monic)."""
    plib = _ensure_polyselect_compiled()
    if plib is None or degree not in (4, 5):
        return None
    bits = n.bit_length()
    b0_p, b1_p, a_lim_p, b_lim_p = _select_gnfs_params(bits, f"kleinjung_1{degree}_sq")
    b0_f = float(max(500, b0_p))
    b1_f = float(max(700, b1_p))
    area_f = float(max(200000, 2 * a_lim_p * b_lim_p))
    q_avg_f = float(max(b1_p * 3.0, 20000.0))

    out_buf = ctypes.create_string_buffer(65536)
    cnt = int(
        plib.gnfs_polyselect_c(
            format(int(n), "x").encode("ascii"),
            ctypes.c_int(int(degree)),
            ctypes.c_double(b0_f),
            ctypes.c_double(b1_f),
            ctypes.c_double(area_f),
            ctypes.c_double(q_avg_f),
            ctypes.c_int(int(b_alpha)),
            ctypes.c_int(8),
            ctypes.c_int(int(n_threads)),
            out_buf,
            ctypes.c_size_t(len(out_buf)),
        )
    )
    if cnt <= 0:
        return None

    for line in out_buf.value.decode("ascii").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) != 7:
            continue
        f_s, g_s, _l0_s, l1_s, sk_s, al_s, me_s = parts
        f = [int(x, 16) for x in f_s.split(",")]
        g = [int(x, 16) for x in g_s.split(",")]
        l1 = int(l1_s, 16)
        if len(f) != degree + 1 or len(g) != 2 or g[1] <= 0:
            continue
        if math.gcd(l1, n) != 1:
            continue
        if not _is_irreducible_over_q_small(f):
            continue
        if abs(exact_poly_resultant(g, f)) != n:
            continue
        m = (-g[0] * pow(g[1], -1, n)) % n
        sk = float(sk_s)
        al = float(al_s)
        me = float(me_s)
        lf_out = compute_skewed_log_norm(f, sk)
        lg_out = compute_skewed_log_norm(g, sk)
        return {
            "method": f"kleinjung_1_{degree}",
            "degree_g": 1,
            "degree_f": degree,
            "m": m,
            "l1": int(g[1]),
            "g": g,
            "f": f,
            "skew": sk,
            "log_norm_f": float(lf_out),
            "log_norm_g": float(lg_out),
            "alpha": al,
            "murphy_e": me,
            "score": float(lf_out + lg_out + al),
            "max_coeff_bits": max(abs(c).bit_length() for c in f + g),
        }
    return None


def kleinjung_deg4_evolved(n: int, b_alpha: int = 400) -> dict[str, Any]:
    """Select an irreducible degree-4 Kleinjung (1, 4) GNFS polynomial maximizing joint Murphy-E."""
    res = kleinjung_polyselect_c(n, degree=4, b_alpha=b_alpha)
    if res is not None:
        return res
    return _kleinjung_deg_evolved_core(n, degree=4, b_alpha=b_alpha)


def kleinjung_deg5_evolved(n: int, b_alpha: int = 400) -> dict[str, Any]:
    """Select an irreducible degree-5 Kleinjung (1, 5) GNFS polynomial maximizing joint Murphy-E."""
    res = kleinjung_polyselect_c(n, degree=5, b_alpha=b_alpha)
    if res is not None:
        return res
    return _kleinjung_deg_evolved_core(n, degree=5, b_alpha=b_alpha)


def kleinjung_auto_evolved(n: int, b_alpha: int = 400) -> dict[str, Any]:
    """Automatically choose degree-4 or degree-5 Kleinjung polynomial maximizing joint Murphy-E."""
    p4 = kleinjung_deg4_evolved(n, b_alpha=b_alpha)
    if n.bit_length() < 280:
        return {
            **p4,
            "chosen_degree": 4,
            "murphy_e_deg4": float(p4["murphy_e"]),
            "murphy_e_deg5": None,
        }
    p5 = kleinjung_deg5_evolved(n, b_alpha=b_alpha)
    e4 = float(p4["murphy_e"])
    e5 = float(p5["murphy_e"])
    best = p5 if e5 > e4 else p4
    return {
        **best,
        "chosen_degree": int(best["degree_f"]),
        "murphy_e_deg4": e4,
        "murphy_e_deg5": e5,
    }


def _select_gnfs_params(bits: int, mode: str) -> tuple[int, int, int, int]:
    """Return calibrated (B0, B1, A_lim, B_lim) for a given modulus bit-length and GNFS mode."""
    if mode == "montgomery_22_sq":
        table = {
            80: (750, 750, 1536, 256),
            96: (1050, 1050, 2048, 256),
            112: (1600, 1600, 2048, 320),
            128: (2500, 2500, 2048, 320),
            144: (3800, 3800, 2048, 384),
            160: (5800, 5800, 2048, 384),
            176: (11000, 11000, 2048, 512),
            192: (24000, 24000, 2048, 1024),
            208: (34000, 34000, 2048, 1024),
            224: (48000, 48000, 2048, 1024),
            240: (68000, 68000, 2048, 1024),
            256: (95000, 95000, 2048, 1024),
            264: (115000, 115000, 2048, 1024),
            280: (145000, 145000, 2048, 1024),
            288: (175000, 175000, 2048, 1024),
            300: (210000, 210000, 2048, 1024),
        }
    elif mode in ("kleinjung_14_sq", "kleinjung_15_sq", "kleinjung_auto_sq"):
        if mode == "kleinjung_15_sq" and bits <= 192:
            table = {
                80: (3200, 5000, 1536, 256),
                96: (4000, 6000, 2048, 256),
                112: (4500, 7500, 2048, 320),
                128: (5000, 8500, 2048, 320),
                160: (8000, 14000, 2048, 384),
                192: (16000, 28000, 2048, 384),
            }
        else:
            table = {
                80: (650, 950, 1536, 256),
                96: (900, 1400, 2048, 256),
                112: (1400, 2200, 2048, 320),
                128: (2100, 3400, 2048, 320),
                144: (3100, 5200, 2048, 384),
                160: (4500, 7500, 2048, 384),
                176: (7500, 12500, 2048, 384),
                192: (12000, 20000, 2048, 384),
                208: (45000, 72000, 2048, 384),
                224: (75000, 120000, 2048, 384),
                240: (110000, 180000, 2048, 384),
                256: (150000, 240000, 2048, 384),
                264: (175000, 285000, 2048, 384),
                272: (210000, 340000, 2048, 384),
                280: (230000, 370000, 2048, 512),
                288: (230000, 360000, 2048, 512),
                300: (260000, 420000, 2048, 512),
                312: (285000, 460000, 2048, 512),
                320: (300000, 480000, 2048, 512),
                332: (360000, 580000, 2048, 512),
                344: (480000, 720000, 2048, 768),
                352: (520000, 780000, 2048, 768),
                368: (620000, 980000, 2048, 1024),
                384: (1150000, 1800000, 2048, 1024),
                400: (2000000, 3200000, 2048, 1024),
                416: (2800000, 4400000, 2048, 1024),
                432: (3600000, 5600000, 4096, 1024),
                448: (4600000, 7200000, 4096, 2048),
            }
    elif mode in ("evolved_13_sq_1lp", "evolved_13_sq_2lp", "mnfs_v2"):
        table = {
            80: (650, 900, 1536, 320),
            96: (950, 1300, 2048, 384),
            112: (1450, 2000, 2048, 448),
            128: (2400, 3300, 2048, 448),
            144: (3600, 5000, 2048, 512),
            160: (5400, 7400, 2048, 512),
            176: (7800, 10600, 2048, 640),
            192: (11000, 15000, 2048, 768),
            224: (21000, 29000, 2048, 768),
            256: (40000, 55000, 2048, 896),
        }
    else:  # base_m_line: optimal cubic norm balance |a| ~ b * sqrt(m) => large A_lim, focused B_lim
        table = {
            80: (650, 900, 65536, 4000),
            96: (1150, 1650, 163840, 72000),
            112: (1800, 2600, 229376, 160000),
            128: (2600, 4000, 262144, 240000),
            144: (3800, 5800, 262144, 320000),
            160: (5600, 8400, 262144, 400000),
            176: (8000, 11500, 262144, 500000),
        }
    keys = sorted(table)
    for k in keys:
        if bits <= k:
            return table[k]
    return table[keys[-1]]


def gnfs_gpu_available() -> bool:
    """Return True if libcuda.so.1 + libnvrtc + CUDA device initialize cleanly."""
    lib = _ensure_compiled()
    if lib is None:
        return False
    return bool(lib.gnfs_gpu_available_c())


def test_gpu_sieve_parity_c(
    n: int,
    poly: dict[str, Any],
    b0: int,
    b1: int,
    a_lim: int,
    b_lim: int,
    n_sq_test: int = 8,
) -> dict[str, int]:
    """Compare RTX 5080 GPU Special-Q sieve output against CPU reference."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    f0 = _make_primitive(poly["g"])
    f1 = _make_primitive(poly["f"])
    f0_arr, _k0 = _poly_hex_array(f0)
    f1_arr, _k1 = _poly_hex_array(f1)
    c_cpu = ctypes.c_int(0)
    c_gpu = ctypes.c_int(0)
    c_ovl = ctypes.c_int(0)
    c_bad = ctypes.c_int(0)
    rc = int(
        lib.gnfs_test_gpu_sieve_parity_c(
            format(int(n), "x").encode("ascii"),
            ctypes.c_int(len(f0) - 1),
            f0_arr,
            ctypes.c_int(len(f1) - 1),
            f1_arr,
            format(int(poly["m"]), "x").encode("ascii"),
            ctypes.c_int(int(b0)),
            ctypes.c_int(int(b1)),
            ctypes.c_int(int(a_lim)),
            ctypes.c_int(int(b_lim)),
            ctypes.c_double(float(poly.get("skew", 1.0))),
            ctypes.c_int(int(n_sq_test)),
            ctypes.byref(c_cpu),
            ctypes.byref(c_gpu),
            ctypes.byref(c_ovl),
            ctypes.byref(c_bad),
        )
    )
    if rc != 0:
        raise RuntimeError(f"gnfs_test_gpu_sieve_parity_c failed with {rc}")
    return {
        "cpu_surv": int(c_cpu.value),
        "gpu_surv": int(c_gpu.value),
        "overlap": int(c_ovl.value),
        "invalid_gpu_hits": int(c_bad.value),
    }


def test_gpu_lanczos_parity_c(
    m_rows: int = 10000,
    n_cols: int = 10200,
    seed: int = 9488,
) -> dict[str, Any]:
    """Compare RTX 5080 GPU GF(2) Block Lanczos nullspace against exact B*x == 0 and VRAM hygiene."""
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    c_nv = ctypes.c_int(0)
    c_bad = ctypes.c_int(0)
    c_leak = ctypes.c_double(0.0)
    rc = int(
        lib.gnfs_test_gpu_lanczos_parity_c(
            ctypes.c_int(int(m_rows)),
            ctypes.c_int(int(n_cols)),
            ctypes.c_uint64(int(seed)),
            ctypes.byref(c_nv),
            ctypes.byref(c_bad),
            ctypes.byref(c_leak),
        )
    )
    if rc != 0:
        raise RuntimeError(f"gnfs_test_gpu_lanczos_parity_c failed with {rc}")
    return {
        "n_vecs": int(c_nv.value),
        "bad_rows": int(c_bad.value),
        "vram_leak_kb": float(c_leak.value),
    }


def _split_gnfs(
    n: int,
    mode: str = "montgomery_22_sq",
    timeout_s: float = 30.0,
    n_threads: int = 0,
    use_mont_sqrt: bool = False,
    use_gpu: bool = False,
) -> tuple[int | None, dict[str, Any], bool]:
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"GNFS engine unavailable: {_COMPILE_ERROR}")
    bits = n.bit_length()
    B0, B1, A_lim, B_lim = _select_gnfs_params(bits, mode)
    out_buf = ctypes.create_string_buffer(2048)
    stats_arr = (ctypes.c_double * 12)()
    t0 = time.perf_counter()

    if mode == "mnfs_v2":
        poly = mnfs_multi_field_polys(n, degree=3)
        f1 = poly["f1"]
        f2 = poly["f2"]
        f1_arr, _k1 = _poly_hex_array(f1)
        f2_arr, _k2 = _poly_hex_array(f2)
        rc = int(
            lib.mnfs_factor_c(
                format(int(n), "x").encode("ascii"),
                format(int(poly["m"]), "x").encode("ascii"),
                ctypes.c_int(len(f1) - 1),
                f1_arr,
                ctypes.c_int(len(f2) - 1),
                f2_arr,
                ctypes.c_int(B0),
                ctypes.c_int(B1),
                ctypes.c_int(1),
                ctypes.c_int(1),
                ctypes.c_int(A_lim),
                ctypes.c_int(B_lim),
                ctypes.c_int(n_threads),
                ctypes.c_double(float(timeout_s)),
                out_buf,
                ctypes.c_size_t(len(out_buf)),
                stats_arr,
            )
        )
    else:
        if mode == "base_m_line":
            poly = gnfs_base_m_poly(n, degree=3)
            use_sq, use_2lp, skew_hint = 0, 0, 1.0
        elif mode == "evolved_13_sq_1lp":
            poly = gnfs_root_sieve_evolved_poly(n, degree=3)
            use_sq, use_2lp, skew_hint = 1, 0, float(poly.get("skew", 1.0))
        elif mode == "evolved_13_sq_2lp":
            poly = gnfs_root_sieve_evolved_poly(n, degree=3)
            use_sq, use_2lp, skew_hint = 1, 1, float(poly.get("skew", 1.0))
        elif mode == "montgomery_22_sq":
            poly = montgomery_two_quadratics_evolved(n, n_primes=60)
            use_sq, use_2lp, skew_hint = 1, 1, float(poly.get("skew", 1.0))
        elif mode == "kleinjung_14_sq":
            poly = kleinjung_deg4_evolved(n)
            use_sq, use_2lp, skew_hint = 1, 1, float(poly.get("skew", 1.0))
        elif mode == "kleinjung_15_sq":
            poly = kleinjung_deg5_evolved(n)
            use_sq, use_2lp, skew_hint = 1, 1, float(poly.get("skew", 1.0))
        elif mode == "kleinjung_auto_sq":
            poly = kleinjung_auto_evolved(n)
            use_sq, use_2lp, skew_hint = 1, 1, float(poly.get("skew", 1.0))
        else:
            raise ValueError(f"Unknown GNFS mode: {mode}")

        f0 = _make_primitive(poly["g"])
        f1 = _make_primitive(poly["f"])
        f0_arr, _k0 = _poly_hex_array(f0)
        f1_arr, _k1 = _poly_hex_array(f1)
        rc = int(
            lib.gnfs_factor_v3_c(
                format(int(n), "x").encode("ascii"),
                ctypes.c_int(len(f0) - 1),
                f0_arr,
                ctypes.c_int(len(f1) - 1),
                f1_arr,
                format(int(poly["m"]), "x").encode("ascii"),
                ctypes.c_int(B0),
                ctypes.c_int(B1),
                ctypes.c_int(use_sq),
                ctypes.c_int(use_2lp),
                ctypes.c_int(A_lim),
                ctypes.c_int(B_lim),
                ctypes.c_double(skew_hint),
                ctypes.c_int(1 if use_mont_sqrt else 0),
                ctypes.c_int(1 if use_gpu else 0),
                ctypes.c_int(n_threads),
                ctypes.c_double(float(timeout_s)),
                out_buf,
                ctypes.c_size_t(len(out_buf)),
                stats_arr,
            )
        )

    elapsed = time.perf_counter() - t0
    stats = {
        "mode": mode,
        "fb0_ideals": int(stats_arr[0]),
        "fb1_ideals": int(stats_arr[1]),
        "n_rels": int(stats_arr[2]),
        "n_full": int(stats_arr[3]),
        "n_1lp": int(stats_arr[4]),
        "n_2lp": int(stats_arr[5]),
        "t_setup_ms": round(float(stats_arr[6]), 2),
        "t_sieve_ms": round(float(stats_arr[7]), 2),
        "t_linalg_ms": round(float(stats_arr[8]), 2),
        "t_sqrt_ms": round(float(stats_arr[9]), 2),
        "m_act": int(stats_arr[10]),
        "n_act": int(stats_arr[11]),
    }
    if mode != "mnfs_v2":
        stats["poly_degree"] = int(poly.get("degree_f", len(poly.get("f", [])) - 1))
        stats["poly_l1"] = int(poly.get("l1", 1))
    if rc == 1:
        fs = out_buf.value.decode("ascii").strip()
        if fs:
            fac = int(fs, 16)
            if 1 < fac < n and n % fac == 0:
                return fac, stats, False
    if rc < 0:
        raise RuntimeError(f"gnfs_factor_v2_c ({mode}) failed with {rc}")
    return None, stats, (elapsed >= timeout_s * 0.85)


def gnfs_factor(
    n: int,
    mode: str = "montgomery_22_sq",
    timeout_s: float = 30.0,
    n_threads: int = 0,
    use_mont_sqrt: bool = False,
    use_gpu: bool = False,
) -> FactorResult:
    """Factor balanced composite n end-to-end using native C99+GMP+OpenMP GNFS."""
    return factor_complete(
        n,
        lambda m, rem_t: _split_gnfs(
            m, mode=mode, timeout_s=rem_t, n_threads=n_threads,
            use_mont_sqrt=use_mont_sqrt, use_gpu=use_gpu,
        ),
        timeout_s=timeout_s,
        algorithm=f"gnfs_{mode}{'_gpu' if use_gpu else ''}",
    )


def run_gnfs_improvements_showdown(
    bits_list: tuple[int, ...] = (96, 112, 128, 144, 160),
    modes: tuple[str, ...] = ("base_m_line", "evolved_13_sq_1lp", "evolved_13_sq_2lp", "montgomery_22_sq", "mnfs_v2"),
    n_seeds: int = 2,
    seed_base: int = 9201,
    timeout_s: float = 25.0,
) -> dict[str, Any]:
    """Benchmark all GNFS improvements end-to-end (real verified factorizations) + Scaling Falsifiers."""
    per_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    falsifiers: dict[str, Any] = {}

    for mode in modes:
        b_vals: list[int] = []
        w_vals: list[float] = []
        sr_vals: list[float] = []
        for bits in bits_list:
            ok = 0
            ts: list[float] = []
            last_st: dict[str, Any] = {}
            for s_off in range(n_seeds):
                n, _, _ = generate_balanced_semiprime(bits, random.Random(seed_base + bits * 100 + s_off))
                res = gnfs_factor(n, mode=mode, timeout_s=timeout_s)
                last_st = res.stats
                if res.solved and verify_factorization(n, res.factors):
                    ok += 1
                    ts.append(res.elapsed_s * 1000.0)
                else:
                    ts.append(timeout_s * 1000.0)
            med = statistics.median(ts)
            sr = ok / float(n_seeds)
            per_mode[mode].append({
                "bits": bits,
                "solved": ok,
                "n_seeds": n_seeds,
                "solve_rate": round(sr, 3),
                "median_ms": round(med, 2),
                "n_rels": int(last_st.get("n_rels", 0)),
                "t_sieve_ms": float(last_st.get("t_sieve_ms", 0.0)),
                "t_linalg_ms": float(last_st.get("t_linalg_ms", 0.0)),
                "t_sqrt_ms": float(last_st.get("t_sqrt_ms", 0.0)),
            })
            b_vals.append(bits)
            w_vals.append(med)
            sr_vals.append(sr)
        falsifiers[mode] = falsify_scaling_claim(b_vals, w_vals, solve_rates=sr_vals, name=mode, work_unit="ms")

    return {"n_seeds": n_seeds, "modes": per_mode, "falsifiers": falsifiers}


def run_montgomery_vs_cubic_poly_comparison(
    bits_list: tuple[int, ...] = (128, 160, 192, 224, 256),
    n_seeds: int = 3,
    seed_base: int = 9251,
) -> dict[str, Any]:
    """Compare norm size & joint smoothness yield of Base-m (1,3), RootSieve (1,3), and Montgomery (2,2)."""
    rows: list[dict[str, Any]] = []
    for bits in bits_list:
        b_m_bits, e_m_bits, m_m_bits = [], [], []
        b_js, e_js, m_js = [], [], []
        for i in range(n_seeds):
            n, _, _ = generate_balanced_semiprime(bits, random.Random(seed_base + bits * 10 + i))
            pb = gnfs_base_m_poly(n, degree=3)
            pe = gnfs_root_sieve_evolved_poly(n, degree=3)
            pm = montgomery_two_quadratics_evolved(n, n_primes=60)
            b_m_bits.append(max(abs(c).bit_length() for c in pb["f"] + pb["g"]))
            e_m_bits.append(max(abs(c).bit_length() for c in pe["f"] + pe["g"]))
            m_m_bits.append(pm["max_coeff_bits"])
            if bits <= 192:
                sb = sieve_poly_pair_smoothness(pb["g"], pb["f"], skew=1.0, area_target=50_000, b_smooth=6_000)
                se = sieve_poly_pair_smoothness(pe["g"], pe["f"], skew=min(64.0, pe["skew"]), area_target=50_000, b_smooth=6_000)
                sm = sieve_poly_pair_smoothness(pm["g"], pm["f"], skew=min(64.0, pm["skew"]), area_target=50_000, b_smooth=6_000)
                b_js.append(sb["joint_smooth"])
                e_js.append(se["joint_smooth"])
                m_js.append(sm["joint_smooth"])
        rows.append({
            "bits": bits,
            "base_m_max_coeff_bits": round(statistics.median(b_m_bits), 1),
            "root_sieve_max_coeff_bits": round(statistics.median(e_m_bits), 1),
            "montgomery_22_max_coeff_bits": round(statistics.median(m_m_bits), 1),
            "base_m_joint_smooth": round(statistics.median(b_js), 1) if b_js else None,
            "root_sieve_joint_smooth": round(statistics.median(e_js), 1) if e_js else None,
            "montgomery_22_joint_smooth": round(statistics.median(m_js), 1) if m_js else None,
        })
    return {"n_seeds": n_seeds, "rows": rows}
