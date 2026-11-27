"""Option B: Multi-threaded C99 + GMP + OpenMP APEX-SIQS Turbo engine and scaling benchmarks."""

from __future__ import annotations

import ctypes
import math
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import sympy

from research.factoring.apex_siqs import apex_siqs_native
from research.factoring.classical_titans_lab import falsify_scaling_claim
from research.factoring.math_utils import FactorResult, factor_complete, generate_balanced_semiprime, verify_factorization

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "c_siqs_turbo.c"
_LIB_PATH = _DIR / "_c_siqs_turbo.so"

_LIB: ctypes.CDLL | None = None
_COMPILE_ERROR: str | None = None


def _ensure_compiled() -> ctypes.CDLL | None:
    global _LIB, _COMPILE_ERROR
    if _LIB is not None:
        return _LIB
    if not _SRC.exists():
        _COMPILE_ERROR = f"Missing {_SRC}"
        return None
    src_mtime = _SRC.stat().st_mtime
    hdr = _DIR / "c_gf2_lanczos.h"
    if hdr.exists():
        src_mtime = max(src_mtime, hdr.stat().st_mtime)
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
        fn = lib.siqs_turbo_factor_c
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int
        _LIB = lib
    except Exception as exc:
        _COMPILE_ERROR = str(exc)
        return None
    return _LIB


_ensure_compiled()
NATIVE_SIQS_TURBO_AVAILABLE: bool = _LIB is not None


def get_siqs_turbo_error() -> str | None:
    return _COMPILE_ERROR


def _split_siqs_turbo(
    m: int,
    timeout_s: float,
    n_threads: int = 0,
    fb_override: int = 0,
    m_override: int = 0,
) -> tuple[int | None, dict[str, Any], bool]:
    lib = _ensure_compiled()
    if lib is None:
        raise RuntimeError(f"SIQS Turbo unavailable: {_COMPILE_ERROR}")
    t0 = time.perf_counter()
    n_hex = format(int(m), "x").encode("ascii")
    out_buf = ctypes.create_string_buffer(2048)
    stats_arr = (ctypes.c_double * 11)()

    rc = int(
        lib.siqs_turbo_factor_c(
            n_hex,
            ctypes.c_int(int(n_threads)),
            ctypes.c_double(float(timeout_s)),
            ctypes.c_int(int(fb_override)),
            ctypes.c_int(int(m_override)),
            out_buf,
            ctypes.c_size_t(len(out_buf)),
            stats_arr,
        )
    )
    elapsed = time.perf_counter() - t0
    stats = {
        "backend": "c99_gmp_openmp",
        "k": int(stats_arr[0]),
        "fb_size": int(stats_arr[1]),
        "sieve_M": int(stats_arr[2]),
        "n_polys": int(stats_arr[3]),
        "n_full_direct": int(stats_arr[4]),
        "n_1lp_cycles": int(stats_arr[5]),
        "n_2lp_cycles": int(stats_arr[6]),
        "t_setup_ms": round(float(stats_arr[7]), 2),
        "t_sieve_td_ms": round(float(stats_arr[8]), 2),
        "t_linalg_ms": round(float(stats_arr[9]), 2),
        "n_threads": int(stats_arr[10]),
    }
    if rc == 1:
        fac_str = out_buf.value.decode("ascii").strip()
        if fac_str:
            fac = int(fac_str, 16)
            if 1 < fac < m and m % fac == 0:
                return fac, stats, False
    if rc < 0:
        raise RuntimeError(f"siqs_turbo_factor_c failed with code {rc}")
    return None, stats, (elapsed >= timeout_s * 0.85)


def apex_siqs_turbo(
    n: int,
    timeout_s: float = 60.0,
    n_threads: int = 0,
    fb_override: int = 0,
    m_override: int = 0,
) -> FactorResult:
    """Factor n completely using multi-threaded C99 + GMP + OpenMP APEX-SIQS Turbo."""
    return factor_complete(
        n,
        lambda m, rem_t: _split_siqs_turbo(
            m,
            timeout_s=rem_t,
            n_threads=n_threads,
            fb_override=fb_override,
            m_override=m_override,
        ),
        timeout_s=timeout_s,
        algorithm="apex_siqs_turbo",
    )


def run_siqs_turbo_head_to_head(
    bits_list: tuple[int, ...] = (96, 112, 120),
    n_seeds: int = 3,
    seed_base: int = 9801,
) -> dict[str, Any]:
    """Benchmark APEX-SIQS Turbo vs single-core APEX-SIQS Native vs SymPy factorint."""
    rows: list[dict[str, Any]] = []
    for bits in bits_list:
        t_turbo: list[float] = []
        t_v1: list[float] = []
        t_sym: list[float] = []
        for s_off in range(n_seeds):
            n, _, _ = generate_balanced_semiprime(bits, random.Random(seed_base + bits * 100 + s_off))
            res_t = apex_siqs_turbo(n, timeout_s=20.0)
            assert res_t.solved and verify_factorization(n, res_t.factors)
            t_turbo.append(res_t.elapsed_s * 1000.0)

            res_v1 = apex_siqs_native(n, timeout_s=20.0)
            assert res_v1.solved and verify_factorization(n, res_v1.factors)
            t_v1.append(res_v1.elapsed_s * 1000.0)

            ts0 = time.perf_counter()
            sf = sympy.factorint(n)
            sym_ms = (time.perf_counter() - ts0) * 1000.0
            assert verify_factorization(n, sf)
            t_sym.append(sym_ms)

        mt = statistics.median(t_turbo)
        mv = statistics.median(t_v1)
        msym = statistics.median(t_sym)
        rows.append({
            "bits": bits,
            "turbo_med_ms": round(mt, 2),
            "v1_native_med_ms": round(mv, 2),
            "sympy_med_ms": round(msym, 2),
            "speedup_vs_v1": round(mv / max(0.01, mt), 2),
            "speedup_vs_sympy": round(msym / max(0.01, mt), 2),
        })
    return {"n_seeds": n_seeds, "rows": rows}


def run_siqs_turbo_record_ladder(
    bits_specs: tuple[tuple[int, int, float], ...] = (
        (96, 3, 10.0),
        (112, 3, 15.0),
        (120, 3, 15.0),
        (136, 3, 20.0),
        (144, 3, 20.0),
        (160, 3, 25.0),
        (176, 3, 30.0),
        (192, 3, 45.0),
        (200, 2, 45.0),
        (216, 2, 60.0),
        (224, 1, 60.0),
    ),
    seed_base: int = 9851,
) -> dict[str, Any]:
    """Push balanced RSA factorization end-to-end across 96b..224b with Scaling Falsifier."""
    rows: list[dict[str, Any]] = []
    bits_for_fals: list[int] = []
    work_for_fals: list[float] = []
    sr_for_fals: list[float] = []
    highest_bits_cracked = 0

    for bits, n_seeds, to_s in bits_specs:
        solved_cnt = 0
        times_ms: list[float] = []
        last_stats: dict[str, Any] = {}
        for s_off in range(n_seeds):
            n, _, _ = generate_balanced_semiprime(bits, random.Random(seed_base + bits * 100 + s_off))
            res = apex_siqs_turbo(n, timeout_s=to_s)
            last_stats = res.stats
            if res.solved and verify_factorization(n, res.factors):
                solved_cnt += 1
                times_ms.append(res.elapsed_s * 1000.0)
            else:
                times_ms.append(to_s * 1000.0)
        sr = solved_cnt / float(n_seeds)
        med = statistics.median(times_ms)
        if solved_cnt > 0:
            highest_bits_cracked = max(highest_bits_cracked, bits)
        bits_for_fals.append(bits)
        work_for_fals.append(med)
        sr_for_fals.append(sr)
        rows.append({
            "bits": bits,
            "n_seeds": n_seeds,
            "solved": solved_cnt,
            "solve_rate": round(sr, 3),
            "median_ms": round(med, 2),
            "fb_size": int(last_stats.get("fb_size", 0)),
            "n_polys": int(last_stats.get("n_polys", 0)),
            "n_threads": int(last_stats.get("n_threads", 0)),
        })

    fals = falsify_scaling_claim(
        bits_for_fals, work_for_fals, solve_rates=sr_for_fals, name="APEX-SIQS Turbo (C99+OMP)", work_unit="ms"
    )
    return {
        "highest_bits_cracked": highest_bits_cracked,
        "rows": rows,
        "falsifier": fals,
    }


def run_siqs_turbo_thread_scaling(
    bits: int = 160,
    threads_list: tuple[int, ...] = (1, 2, 4, 8, 16),
    seed: int = 9801,
) -> dict[str, Any]:
    """Measure multicore speedup on identical balanced modulus from 1T -> 16T."""
    n, _, _ = generate_balanced_semiprime(bits, random.Random(seed))
    rows: list[dict[str, Any]] = []
    t1_ms: float | None = None
    for n_thr in threads_list:
        res = apex_siqs_turbo(n, timeout_s=60.0, n_threads=n_thr)
        assert res.solved and verify_factorization(n, res.factors)
        ms = res.elapsed_s * 1000.0
        if t1_ms is None:
            t1_ms = ms
        rows.append({
            "threads": n_thr,
            "elapsed_ms": round(ms, 2),
            "speedup": round(t1_ms / max(0.01, ms), 2),
            "n_polys": int(res.stats.get("n_polys", 0)),
            "t_linalg_ms": float(res.stats.get("t_linalg_ms", 0.0)),
        })
    return {
        "bits": bits,
        "seed": seed,
        "max_speedup": max(r["speedup"] for r in rows) if rows else 1.0,
        "rows": rows,
    }


def run_siqs_turbo_v2_record_ladder(
    bits_specs: tuple[tuple[int, int, float], ...] = (
        (120, 3, 10.0),
        (144, 3, 15.0),
        (176, 3, 25.0),
        (192, 3, 30.0),
        (208, 2, 40.0),
        (224, 2, 50.0),
        (240, 2, 65.0),
        (256, 2, 90.0),
        (264, 1, 95.0),
    ),
    seed_base: int = 9951,
) -> dict[str, Any]:
    """Push APEX-SIQS Turbo v2 (SGE + Block Lanczos + uint8 SWAR + 2LP) up to 256-264b."""
    rows: list[dict[str, Any]] = []
    bits_for_fals: list[int] = []
    work_for_fals: list[float] = []
    sr_for_fals: list[float] = []
    highest_bits_cracked = 0

    for bits, n_seeds, to_s in bits_specs:
        solved_cnt = 0
        times_ms: list[float] = []
        last_stats: dict[str, Any] = {}
        for s_off in range(n_seeds):
            n, _, _ = generate_balanced_semiprime(bits, random.Random(seed_base + bits * 100 + s_off))
            res = apex_siqs_turbo(n, timeout_s=to_s)
            last_stats = res.stats
            if res.solved and verify_factorization(n, res.factors):
                solved_cnt += 1
                times_ms.append(res.elapsed_s * 1000.0)
            else:
                times_ms.append(to_s * 1000.0)
        sr = solved_cnt / float(n_seeds)
        med = statistics.median(times_ms)
        if solved_cnt > 0:
            highest_bits_cracked = max(highest_bits_cracked, bits)
        bits_for_fals.append(bits)
        work_for_fals.append(med)
        sr_for_fals.append(sr)
        rows.append({
            "bits": bits,
            "n_seeds": n_seeds,
            "solved": solved_cnt,
            "solve_rate": round(sr, 3),
            "median_ms": round(med, 2),
            "fb_size": int(last_stats.get("fb_size", 0)),
            "n_polys": int(last_stats.get("n_polys", 0)),
            "n_1lp_cycles": int(last_stats.get("n_1lp_cycles", 0)),
            "n_2lp_cycles": int(last_stats.get("n_2lp_cycles", 0)),
            "t_linalg_ms": round(float(last_stats.get("t_linalg_ms", 0.0)), 2),
            "n_threads": int(last_stats.get("n_threads", 0)),
        })

    fals = falsify_scaling_claim(
        bits_for_fals,
        work_for_fals,
        solve_rates=sr_for_fals,
        name="APEX-SIQS Turbo v2 (Block Lanczos + 2LP)",
        work_unit="ms",
    )
    return {
        "highest_bits_cracked": highest_bits_cracked,
        "rows": rows,
        "falsifier": fals,
    }
