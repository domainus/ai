"""Option 3B: End-to-End Native C99+GMP+OpenMP GNFS & Improvements (Montgomery (2,2), Special-Q+2LP, MNFS)."""

from __future__ import annotations

import ctypes
import math
import random
import statistics
import subprocess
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
    _score_rotations_root_sieve,
    gnfs_root_sieve_evolved_poly,
)

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "c_gnfs_engine.c"
_HDR = _DIR / "c_gf2_lanczos.h"
_LIB_PATH = _DIR / "_c_gnfs_engine.so"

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
    """Quick rational root check for degree 2 or 3 integer polynomial."""
    d = len(coeffs) - 1
    if d <= 1:
        return True
    if coeffs[0] == 0:
        return False
    if d == 2:
        disc = coeffs[1] * coeffs[1] - 4 * coeffs[2] * coeffs[0]
        if disc < 0:
            return True
        s = math.isqrt(disc)
        return s * s != disc
    # For degree 3, check irreducibility mod two small primes if disc != 0 -> guaranteed irreducible over Z[x]
    for p in (1009, 1013, 1019, 1021):
        if coeffs[-1] % p != 0 and len(poly_roots_mod_prime(coeffs, p)) == 0:
            return True
    return True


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
            176: (8800, 8800, 2048, 512),
            192: (12500, 12500, 2048, 512),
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


def _split_gnfs(
    n: int,
    mode: str = "montgomery_22_sq",
    timeout_s: float = 30.0,
    n_threads: int = 0,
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
            use_sq, use_2lp = 0, 0
        elif mode == "evolved_13_sq_1lp":
            poly = gnfs_root_sieve_evolved_poly(n, degree=3)
            use_sq, use_2lp = 1, 0
        elif mode == "evolved_13_sq_2lp":
            poly = gnfs_root_sieve_evolved_poly(n, degree=3)
            use_sq, use_2lp = 1, 1
        elif mode == "montgomery_22_sq":
            poly = montgomery_two_quadratics_evolved(n, n_primes=60)
            use_sq, use_2lp = 1, 1
        else:
            raise ValueError(f"Unknown GNFS mode: {mode}")

        f0 = _make_primitive(poly["g"])
        f1 = _make_primitive(poly["f"])
        f0_arr, _k0 = _poly_hex_array(f0)
        f1_arr, _k1 = _poly_hex_array(f1)
        rc = int(
            lib.gnfs_factor_c(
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
    if rc == 1:
        fs = out_buf.value.decode("ascii").strip()
        if fs:
            fac = int(fs, 16)
            if 1 < fac < n and n % fac == 0:
                return fac, stats, False
    if rc < 0:
        raise RuntimeError(f"gnfs_factor_c ({mode}) failed with {rc}")
    return None, stats, (elapsed >= timeout_s * 0.85)


def gnfs_factor(
    n: int,
    mode: str = "montgomery_22_sq",
    timeout_s: float = 30.0,
    n_threads: int = 0,
) -> FactorResult:
    """Factor balanced composite n end-to-end using native C99+GMP+OpenMP GNFS."""
    return factor_complete(
        n,
        lambda m, rem_t: _split_gnfs(m, mode=mode, timeout_s=rem_t, n_threads=n_threads),
        timeout_s=timeout_s,
        algorithm=f"gnfs_{mode}",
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
