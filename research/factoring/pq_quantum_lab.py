"""Option C: Quantum Factoring Resources, Regev BKZ Frontier & Post-Quantum LWE/ML-KEM Auditor."""

from __future__ import annotations

import math
import random
import statistics
import time
from typing import Any

import numpy as np

from research.factoring.native_lll import bkz_gmp_c, lll_gmp_c
from research.factoring.regev_2023 import regev_oracle_dual_samples
from research.factoring.regev_classical_lab import (
    _gen_semiprime_honest,
    _select_coprime_primes,
    regev_postprocess_v2,
)

KYBER_Q = 3329


# ---------------------------------------------------------------------------
# 1. Quantum Factoring Resource Estimator (Shor-Gidney 2021 vs Regev 2023 vs RV24)
# ---------------------------------------------------------------------------


def quantum_factoring_resource_comparison(
    bits_list: tuple[int, ...] = (512, 1024, 2048, 4096),
) -> dict[str, Any]:
    """Compare asymptotic/literature resource estimates for Shor-Gidney (2021), Regev (2023), and RV (2024)."""
    rows: list[dict[str, Any]] = []
    for n in bits_list:
        ln_n = math.log(max(n, 2))
        log2_n = math.log2(max(n, 2))

        # Gidney-Ekera (2021): ~2n + 0.002 n log2(n) logical qubits, ~0.3 * n^3 Toffolis, ~1-2 shots
        shor_qubits = round(2 * n + 0.002 * n * log2_n + 40)
        shor_toff_per_run = int(round(0.32 * (n ** 3)))
        shor_runs = 2
        shor_total_gates = shor_toff_per_run * shor_runs

        # Regev (2023): d ≈ sqrt(n), gates per run O(n^{3/2} log n), ~d+4 runs, space O(n^{3/2}) for Fibonacci mult
        d_regev = max(4, round(math.sqrt(n)))
        regev_qubits = round(2.5 * (n ** 1.5))
        regev_runs = d_regev + 4
        regev_toff_per_run = int(round(2.4 * (n ** 1.5) * log2_n))
        regev_total_gates = regev_toff_per_run * regev_runs

        # Ragavan-Vaikuntanathan (2024): keeps O(n^{3/2} log n) gate reduction while compressing qubits to O(n log n)
        rv_qubits = round(2.0 * n * log2_n)
        rv_runs = d_regev + 6
        rv_toff_per_run = int(round(3.1 * (n ** 1.5) * log2_n))
        rv_total_gates = rv_toff_per_run * rv_runs

        rows.append({
            "rsa_bits": n,
            "model_type": "analytic_literature_estimate",
            "regev_d": d_regev,
            "shor_gidney_2021": {
                "logical_qubits": shor_qubits,
                "runs": shor_runs,
                "gates_per_run": shor_toff_per_run,
                "total_gates": shor_total_gates,
                "classical_post_dim": 2,
            },
            "regev_2023": {
                "logical_qubits": regev_qubits,
                "runs": regev_runs,
                "gates_per_run": regev_toff_per_run,
                "total_gates": regev_total_gates,
                "classical_post_dim": d_regev + regev_runs,
            },
            "ragavan_vaikuntanathan_2024": {
                "logical_qubits": rv_qubits,
                "runs": rv_runs,
                "gates_per_run": rv_toff_per_run,
                "total_gates": rv_total_gates,
                "classical_post_dim": d_regev + rv_runs,
            },
            "gate_advantage_regev_vs_shor": round(shor_total_gates / max(1, regev_total_gates), 2),
            "gate_advantage_rv24_vs_shor": round(shor_total_gates / max(1, rv_total_gates), 2),
        })
    return {
        "model_type": "analytic_literature_estimate",
        "note": "Order-of-magnitude circuit resource models anchored to Gidney-Ekera 2021 / Regev 2023 / RV 2024.",
        "rows": rows,
    }


def regev_sample_vs_bkz_audit(seed: int = 8201) -> dict[str, Any]:
    """Live experiment: tight sample count (m=d+2) vs oversampled (m=2d) and LLL vs BKZ on Regev decoding."""
    configs = [
        (64, 8, (10, 16), (-22.0, -21.0, -20.0, -19.0, -18.0)),
        (96, 12, (14, 24), (-23.0, -22.0, -21.0, -20.0, -19.0)),
        (128, 16, (18, 32), (-23.0, -22.0, -21.0, -20.0, -19.0)),
    ]
    rows: list[dict[str, Any]] = []
    for bits, d, m_pair, lg_vals in configs:
        n, p, q, unc = _gen_semiprime_honest(bits, seed + bits)
        primes = _select_coprime_primes(n, d, limit=300)
        for m_samp in m_pair:
            max_lg_lll: float | None = None
            max_lg_bkz: float | None = None
            t_lll_list: list[float] = []
            t_bkz_list: list[float] = []
            for lg in sorted(lg_vals):
                sig = 2.0 ** lg
                scale_s = max(1 << 24, int(round(1.0 / sig)))
                W = regev_oracle_dual_samples(
                    p, q, primes, m_samp, sigma=sig, scale_S=scale_s, rng=random.Random(seed + m_samp)
                )
                rl = regev_postprocess_v2(n, primes, W, scale_S=scale_s, use_bkz=False)
                t_lll_list.append(float(rl["elapsed_ms"]))
                if rl["solved"]:
                    max_lg_lll = lg
                    max_lg_bkz = lg
                else:
                    rb = regev_postprocess_v2(n, primes, W, scale_S=scale_s, use_bkz=True, beta=20, max_tours=2)
                    t_bkz_list.append(float(rb["elapsed_ms"]))
                    if rb["solved"]:
                        max_lg_bkz = lg
            rows.append({
                "bits": bits,
                "d": d,
                "m_samp": m_samp,
                "regime": "tight" if m_samp == m_pair[0] else "oversampled_2x",
                "dim": d + m_samp,
                "lll_max_log2_sigma": max_lg_lll,
                "bkz20_max_log2_sigma": max_lg_bkz,
                "lll_med_ms": round(statistics.median(t_lll_list), 2),
                "bkz20_med_ms": round(statistics.median(t_bkz_list), 2) if t_bkz_list else None,
            })
    return {"seed": seed, "rows": rows}


# ---------------------------------------------------------------------------
# 2. Post-Quantum Core-SVP Security Estimator (FIPS 203 ML-KEM vs RSA)
# ---------------------------------------------------------------------------


def core_svp_primal_usvp(
    n: int,
    q: int,
    sigma: float,
    m_max: int | None = None,
) -> dict[str, Any]:
    """Compute ADPS Core-SVP primal uSVP security estimate (beta, opt_m, classical/quantum bits)."""
    log_q = math.log(q)
    upper_m = m_max if m_max is not None else n
    m_candidates = list(range(max(32, n // 2), upper_m + 1, max(1, n // 128)))
    if upper_m not in m_candidates:
        m_candidates.append(upper_m)

    for beta in range(50, n + 100):
        # BKZ root Hermite factor log(delta_beta) = (ln(pi*beta)/beta + ln(beta/(2*pi*e))) / (2*(beta - 1))
        log_delta = (math.log(math.pi * beta) / beta + math.log(beta / (2.0 * math.pi * math.e))) / (
            2.0 * (beta - 1.0)
        )
        lhs_log = math.log(sigma * math.sqrt(beta))
        best_m = None
        best_margin = -1e18
        for m in m_candidates:
            d = m + n + 1
            rhs_log = (2 * beta - d - 1) * log_delta + (m / float(d)) * log_q
            margin = rhs_log - lhs_log
            if margin >= 0.0 and margin > best_margin:
                best_margin = margin
                best_m = m
        if best_m is not None:
            return {
                "beta": beta,
                "opt_m": best_m,
                "classical_bits": round(0.292 * beta, 1),
                "quantum_bits": round(0.265 * beta, 1),
            }
    return {"beta": n, "opt_m": n, "classical_bits": round(0.292 * n, 1), "quantum_bits": round(0.265 * n, 1)}


def ml_kem_vs_rsa_security_table() -> dict[str, Any]:
    """Side-by-side NIST FIPS 203 ML-KEM Core-SVP security vs RSA-2048/4096 (classical & post-quantum)."""
    rows: list[dict[str, Any]] = [
        {
            "scheme": "RSA-2048",
            "family": "Classical Factoring",
            "param_summary": "N = 2048b (2 primes)",
            "bkz_beta": None,
            "classical_bits": 112.0,
            "quantum_bits": 0.0,
            "note": "Broken in polynomial time by Shor / Regev",
        },
        {
            "scheme": "RSA-4096",
            "family": "Classical Factoring",
            "param_summary": "N = 4096b (2 primes)",
            "bkz_beta": None,
            "classical_bits": 140.0,
            "quantum_bits": 0.0,
            "note": "Broken in polynomial time by Shor / Regev",
        },
    ]
    for name, n, eta in (("ML-KEM-512 (Kyber)", 512, 3), ("ML-KEM-768 (Kyber)", 768, 2), ("ML-KEM-1024 (Kyber)", 1024, 2)):
        sigma = math.sqrt(eta / 2.0)
        est = core_svp_primal_usvp(n=n, q=KYBER_Q, sigma=sigma, m_max=n)
        rows.append({
            "scheme": name,
            "family": "Post-Quantum Module-LWE",
            "param_summary": f"n={n}, q={KYBER_Q}, eta={eta}",
            "bkz_beta": est["beta"],
            "opt_m": est["opt_m"],
            "classical_bits": est["classical_bits"],
            "quantum_bits": est["quantum_bits"],
            "note": f"Primal uSVP BKZ-{est['beta']} Core-SVP",
        })
    return {"rows": rows}


# ---------------------------------------------------------------------------
# 3. C99 LLL / BKZ LWE Primal uSVP Attack & Side-Channel/Nonce-Reuse Auditors
# ---------------------------------------------------------------------------


def _sample_cbd(eta: int, rng: random.Random) -> int:
    return sum(rng.randint(0, 1) - rng.randint(0, 1) for _ in range(eta))


def _sample_lwe_instance(
    n: int,
    m: int,
    q: int = KYBER_Q,
    mode: str = "cbd",
    eta: int = 3,
    sigma: float = 1.0,
    seed: int = 42,
) -> tuple[list[list[int]], list[int], list[int], list[int]]:
    rng = random.Random(seed)
    A = [[rng.randrange(q) for _ in range(n)] for _ in range(m)]
    if mode == "cbd":
        s = [_sample_cbd(eta, rng) for _ in range(n)]
        e = [_sample_cbd(eta, rng) for _ in range(m)]
    elif mode == "weak":
        s = [rng.randint(0, 1) for _ in range(n)]
        e = [rng.choice((-1, 0, 0, 1)) for _ in range(m)]
    elif mode == "gauss":
        s = [int(round(rng.gauss(0.0, sigma))) for _ in range(n)]
        e = [int(round(rng.gauss(0.0, sigma))) for _ in range(m)]
    else:
        raise ValueError(f"Unsupported LWE mode: {mode}")
    b = [(sum(A[i][j] * s[j] for j in range(n)) + e[i]) % q for i in range(m)]
    return A, s, e, b


def _center_mod_q(x: int, q: int) -> int:
    r = x % q
    return r - q if r > (q >> 1) else r


def _verify_lwe_secret(
    A: list[list[int]],
    b: list[int],
    s_cand: list[int],
    q: int,
    max_coeff: int,
) -> bool:
    if max((abs(v) for v in s_cand), default=0) > max_coeff:
        return False
    for row_a, bi in zip(A, b):
        dot = sum(aij * sj for aij, sj in zip(row_a, s_cand))
        res = _center_mod_q(bi - dot, q)
        if abs(res) > max_coeff:
            return False
    return True


def lwe_primal_usvp_attack(
    A: list[list[int]],
    b: list[int],
    q: int,
    sigma: float = 1.25,
    beta: int = 0,
    max_tours: int = 3,
) -> dict[str, Any]:
    """Recover small LWE secret s from public (A, b, q) via Kannan embedding + C99 GMP LLL/BKZ."""
    t0 = time.perf_counter()
    m = len(A)
    n = len(A[0]) if m else 0
    if n == 0:
        return {"solved": True, "s": [], "dim": m + 1, "elapsed_ms": 0.0}

    dim = m + n + 1
    w = max(1, int(round(sigma)))
    rows = [[0] * dim for _ in range(dim)]
    for i in range(m):
        rows[i][i] = q
    for j in range(n):
        row = rows[m + j]
        for i in range(m):
            row[i] = int(A[i][j]) % q
        row[m + j] = 1
    row_b = rows[m + n]
    for i in range(m):
        row_b[i] = int(b[i]) % q
    row_b[m + n] = w

    red = bkz_gmp_c(rows, beta=beta, max_tours=max_tours, delta=0.99) if beta >= 4 else lll_gmp_c(rows, delta=0.99)
    bound = max(10, int(round(6.0 * max(1.0, sigma))))

    for row in red[: min(8, dim)]:
        last = row[m + n]
        if abs(last) != w:
            continue
        sgn = -1 if last > 0 else 1
        s_cand = [int(row[m + j]) * sgn for j in range(n)]
        if _verify_lwe_secret(A, b, s_cand, q, bound):
            return {
                "solved": True,
                "s": s_cand,
                "dim": dim,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }

    return {"solved": False, "s": None, "dim": dim, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def _solve_linear_mod_p(A: list[list[int]] | np.ndarray, b: list[int] | np.ndarray, p: int) -> list[int] | None:
    """Solve A @ x ≡ b (mod prime p) using vectorized NumPy Gaussian elimination."""
    A_arr = np.asarray(A, dtype=np.int64) % p
    b_arr = (np.asarray(b, dtype=np.int64) % p).reshape(-1, 1)
    m, n = A_arr.shape
    mat = np.concatenate([A_arr, b_arr], axis=1)
    piv_row = 0
    piv_cols: list[int] = []

    for col in range(n):
        nz = np.flatnonzero(mat[piv_row:, col])
        if nz.size == 0:
            continue
        found = piv_row + int(nz[0])
        if found != piv_row:
            mat[[piv_row, found], :] = mat[[found, piv_row], :]
        inv = pow(int(mat[piv_row, col]), -1, p)
        mat[piv_row, col:] = (mat[piv_row, col:] * inv) % p
        pr = mat[piv_row, col:]
        # Vectorized eliminate across all other non-zero rows in column `col`
        all_nz = np.flatnonzero(mat[:, col])
        others = all_nz[all_nz != piv_row]
        if others.size > 0:
            factors = mat[others, col : col + 1]
            mat[others, col:] = (mat[others, col:] - factors * pr[None, :]) % p
        piv_cols.append(col)
        piv_row += 1
        if piv_row == m:
            break

    if len(piv_cols) < n:
        return None
    x = [0] * n
    for r, col in enumerate(piv_cols):
        x[col] = _center_mod_q(int(mat[r, n]), p)
    return x


def lwe_side_channel_linear_hints_attack(
    A: list[list[int]],
    b: list[int],
    H: list[list[int]],
    ell: list[int],
    q: int = KYBER_Q,
    sigma: float = 1.25,
) -> dict[str, Any]:
    """Crack LWE via exact mod-q RREF elimination of linear side-channel hints H*s=ell + C99 LLL on residual."""
    t0 = time.perf_counter()
    k = len(H)
    n = len(H[0])
    m = len(A)

    # 1. RREF of [H | ell] mod prime q
    aug = [[H[i][j] % q for j in range(n)] + [ell[i] % q] for i in range(k)]
    piv_row = 0
    piv_cols: list[int] = []
    for col in range(n):
        found = -1
        for r in range(piv_row, k):
            if aug[r][col] != 0:
                found = r
                break
        if found < 0:
            continue
        if found != piv_row:
            aug[piv_row], aug[found] = aug[found], aug[piv_row]
        inv = pow(aug[piv_row][col], -1, q)
        pr = aug[piv_row]
        for c in range(col, n + 1):
            pr[c] = (pr[c] * inv) % q
        for r in range(k):
            if r != piv_row and aug[r][col] != 0:
                f = aug[r][col]
                ar = aug[r]
                for c in range(col, n + 1):
                    ar[c] = (ar[c] - f * pr[c]) % q
        piv_cols.append(col)
        piv_row += 1
        if piv_row == k:
            break

    piv_set = set(piv_cols)
    free_cols = [c for c in range(n) if c not in piv_set]
    n_free = len(free_cols)

    # s_P[r] = c_P[r] - sum_{fi} R[r][fi] * s_F[fi] mod q
    c_P = [aug[r][n] for r in range(len(piv_cols))]
    R = [[aug[r][fc] for fc in free_cols] for r in range(len(piv_cols))]

    # 2. Substitute into (A_P s_P + A_F s_F) + e = b -> A_red s_F + e = b_red (skipping degenerate zero rows)
    target_m = min(m, n_free + 16)
    A_red: list[list[int]] = []
    b_red: list[int] = []
    for i in range(m):
        if len(A_red) >= target_m:
            break
        ai = A[i]
        row_red: list[int] = []
        for fi_idx, fc in enumerate(free_cols):
            val = ai[fc] - sum(ai[pc] * R[r][fi_idx] for r, pc in enumerate(piv_cols))
            row_red.append(val % q)
        if not any(row_red):
            continue
        shift_b = sum(ai[pc] * c_P[r] for r, pc in enumerate(piv_cols))
        b_red.append((b[i] - shift_b) % q)
        A_red.append(row_red)

    atk = lwe_primal_usvp_attack(A_red, b_red, q=q, sigma=sigma, beta=0)
    if not atk["solved"]:
        return {"solved": False, "s": None, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}

    s_free = atk["s"]
    s_rec = [0] * n
    for fc, sval in zip(free_cols, s_free):
        s_rec[fc] = sval
    for r, pc in enumerate(piv_cols):
        val = (c_P[r] - sum(R[r][fi] * s_free[fi] for fi in range(n_free))) % q
        s_rec[pc] = _center_mod_q(val, q)

    ok = _verify_lwe_secret(A, b, s_rec, q, max_coeff=12)
    return {
        "solved": ok,
        "s": s_rec if ok else None,
        "reduced_n": n_free,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def lwe_lll_vs_bkz_scaling_ladder(
    n_seeds: int = 3,
    seed_base: int = 9901,
) -> dict[str, Any]:
    """Measure LWE dimension cliff (Kyber q=3329, eta=3) and LLL vs BKZ-20 separation on borderline noise."""
    dim_rows: list[dict[str, Any]] = []
    for n in (32, 40, 48, 56, 64, 72, 80):
        m = n + 12
        solved = 0
        ts: list[float] = []
        for i in range(n_seeds):
            A, s_true, _, b = _sample_lwe_instance(n, m, q=KYBER_Q, mode="cbd", eta=3, seed=seed_base + n * 10 + i)
            res = lwe_primal_usvp_attack(A, b, q=KYBER_Q, sigma=math.sqrt(1.5), beta=0)
            if res["solved"] and res["s"] == s_true:
                solved += 1
            ts.append(float(res["elapsed_ms"]))
        dim_rows.append({
            "n": n,
            "m": m,
            "dim": n + m + 1,
            "solved": solved,
            "n_seeds": n_seeds,
            "median_ms": round(statistics.median(ts), 1),
        })

    bkz_sep_rows: list[dict[str, Any]] = []
    for sig in (6.0, 7.0, 8.0, 9.0, 10.0):
        l_ok = 0
        b_ok = 0
        l_ts: list[float] = []
        b_ts: list[float] = []
        for i in range(n_seeds):
            A, s_true, _, b = _sample_lwe_instance(32, 42, q=KYBER_Q, mode="gauss", sigma=sig, seed=seed_base + round(sig * 100) + i)
            rl = lwe_primal_usvp_attack(A, b, q=KYBER_Q, sigma=sig, beta=0)
            l_ts.append(float(rl["elapsed_ms"]))
            if rl["solved"] and rl["s"] == s_true:
                l_ok += 1
                b_ok += 1
                b_ts.append(0.0)
            else:
                rb = lwe_primal_usvp_attack(A, b, q=KYBER_Q, sigma=sig, beta=20, max_tours=3)
                b_ts.append(float(rb["elapsed_ms"]))
                if rb["solved"] and rb["s"] == s_true:
                    b_ok += 1
        bkz_sep_rows.append({
            "sigma": sig,
            "lll_solved": l_ok,
            "bkz20_solved": b_ok,
            "n_seeds": n_seeds,
            "lll_med_ms": round(statistics.median(l_ts), 1),
            "bkz20_med_ms": round(statistics.median(b_ts), 1),
        })

    return {"dimension_cliff": dim_rows, "lll_vs_bkz20_noise_cliff": bkz_sep_rows}


def run_pq_lwe_auditor_campaign(
    n_seeds: int = 3,
    seed_base: int = 9951,
) -> dict[str, Any]:
    """Run Unified Post-Quantum (Kyber/LWE q=3329) Security Auditor across 6 flaw classes + 1 clean control."""
    scenarios: list[dict[str, Any]] = []

    def _rec(key: str, label: str, flaw: str, trials: int, cracked: int, ts: list[float], control: bool = False) -> None:
        scenarios.append({
            "key": key,
            "label": label,
            "flaw": flaw,
            "trials": trials,
            "cracked": cracked,
            "median_ms": round(statistics.median(ts), 1),
            "status": "SECURE" if (control and cracked == 0) else ("CRACKED" if cracked == trials and not control else "PARTIAL"),
        })

    # 1. Undersized LWE (n=64, m=72, eta=3)
    ok, ts = 0, []
    for i in range(n_seeds):
        A, s_t, _, b = _sample_lwe_instance(64, 72, q=KYBER_Q, mode="cbd", eta=3, seed=seed_base + 100 + i)
        r = lwe_primal_usvp_attack(A, b, q=KYBER_Q, sigma=math.sqrt(1.5), beta=0)
        ts.append(float(r["elapsed_ms"]))
        if r["solved"] and r["s"] == s_t:
            ok += 1
    _rec("toy_lwe_n64", "Undersized LWE (n=64)", "Lattice dim 137 below security threshold", n_seeds, ok, ts)

    # 2. Weak binary/sparse noise (n=80, m=96)
    ok, ts = 0, []
    for i in range(n_seeds):
        A, s_t, _, b = _sample_lwe_instance(80, 96, q=KYBER_Q, mode="weak", seed=seed_base + 200 + i)
        r = lwe_primal_usvp_attack(A, b, q=KYBER_Q, sigma=0.8, beta=0)
        ts.append(float(r["elapsed_ms"]))
        if r["solved"] and r["s"] == s_t:
            ok += 1
    _rec("weak_noise_n80", "Weak Sparse Noise (n=80)", "Binary s & ternary sparse error e", n_seeds, ok, ts)

    # 3. Borderline noise defeating LLL, cracked by C99 BKZ-20 (n=32, m=42, sigma=9.0)
    ok, ts = 0, []
    for i in range(n_seeds):
        A, s_t, _, b = _sample_lwe_instance(32, 42, q=KYBER_Q, mode="gauss", sigma=9.0, seed=seed_base + 300 + i)
        rl = lwe_primal_usvp_attack(A, b, q=KYBER_Q, sigma=9.0, beta=0)
        if rl["solved"] and rl["s"] == s_t:
            ok += 1
            ts.append(float(rl["elapsed_ms"]))
        else:
            rb = lwe_primal_usvp_attack(A, b, q=KYBER_Q, sigma=9.0, beta=20, max_tours=3)
            ts.append(float(rb["elapsed_ms"]))
            if rb["solved"] and rb["s"] == s_t:
                ok += 1
    _rec("bkz_borderline_n32", "BKZ-20 Borderline Noise (n=32)", "sigma=9.0 defeats LLL (1/3); falls to BKZ-20", n_seeds, ok, ts)

    # 4. Side-channel coordinate leak on secure-against-LLL n=96 instance (43/96 = 45% leaked)
    ok, ts = 0, []
    for i in range(n_seeds):
        rng = random.Random(seed_base + 450 + i)
        A, s_t, _, b = _sample_lwe_instance(96, 108, q=KYBER_Q, mode="cbd", eta=3, seed=seed_base + 400 + i)
        leaked_idx = sorted(rng.sample(range(96), 43))
        known_set = set(leaked_idx)
        rem_idx = [j for j in range(96) if j not in known_set]
        t0 = time.perf_counter()
        A_rem = [[A[row_i][j] for j in rem_idx] for row_i in range(72)]
        b_rem = [
            (b[row_i] - sum(A[row_i][j] * s_t[j] for j in leaked_idx)) % KYBER_Q
            for row_i in range(72)
        ]
        r = lwe_primal_usvp_attack(A_rem, b_rem, q=KYBER_Q, sigma=math.sqrt(1.5), beta=0)
        ms = (time.perf_counter() - t0) * 1000.0
        ts.append(ms)
        if r["solved"]:
            s_full = [0] * 96
            for j in leaked_idx:
                s_full[j] = s_t[j]
            for j, val in zip(rem_idx, r["s"]):
                s_full[j] = val
            if s_full == s_t:
                ok += 1
    _rec("side_channel_coords_n96", "EM Coords Leak (n=96)", "45% (43/96) secret coords leaked", n_seeds, ok, ts)

    # 5. Side-channel linear hints (n=88, 32 modular equations H*s = ell mod 3329)
    ok, ts = 0, []
    for i in range(n_seeds):
        rng = random.Random(seed_base + 550 + i)
        A, s_t, _, b = _sample_lwe_instance(88, 100, q=KYBER_Q, mode="cbd", eta=3, seed=seed_base + 500 + i)
        H = [[rng.randrange(KYBER_Q) for _ in range(88)] for _ in range(32)]
        ell = [sum(hrow[j] * s_t[j] for j in range(88)) % KYBER_Q for hrow in H]
        r = lwe_side_channel_linear_hints_attack(A, b, H, ell, q=KYBER_Q, sigma=math.sqrt(1.5))
        ts.append(float(r["elapsed_ms"]))
        if r["solved"] and r["s"] == s_t:
            ok += 1
    _rec("side_channel_linear_hints_n88", "Cache-Timing Hints (n=88)", "32 modular hints H*s=ell + LLL", n_seeds, ok, ts)

    # 6. Full ML-KEM-512 dimension (n=512, q=3329) ephemeral nonce/error reuse
    ok, ts = 0, []
    n_mlkem = 512
    for i in range(n_seeds):
        np_rng = np.random.default_rng(seed_base + 600 + i)
        A1 = np_rng.integers(0, KYBER_Q, size=(540, n_mlkem), dtype=np.int64)
        A2 = np_rng.integers(0, KYBER_Q, size=(540, n_mlkem), dtype=np.int64)
        r_vec = (
            np_rng.integers(0, 2, size=(n_mlkem, 3)).sum(axis=1)
            - np_rng.integers(0, 2, size=(n_mlkem, 3)).sum(axis=1)
        ).astype(np.int64)
        e_vec = (
            np_rng.integers(0, 2, size=(540, 3)).sum(axis=1)
            - np_rng.integers(0, 2, size=(540, 3)).sum(axis=1)
        ).astype(np.int64)
        b1 = (A1 @ r_vec + e_vec) % KYBER_Q
        b2 = (A2 @ r_vec + e_vec) % KYBER_Q
        t0 = time.perf_counter()
        dA = (A1 - A2) % KYBER_Q
        db = (b1 - b2) % KYBER_Q
        r_rec = _solve_linear_mod_p(dA, db, KYBER_Q)
        ms = (time.perf_counter() - t0) * 1000.0
        ts.append(ms)
        if r_rec == r_vec.tolist():
            ok += 1
    _rec("nonce_reuse_mlkem512", "Nonce Reuse ML-KEM-512 (n=512)", "Same ephemeral noise across 2 ciphertexts", n_seeds, ok, ts)

    # 7. Clean LWE control (n=96, m=108, eta=3, 0 leaks)
    ok, ts = 0, []
    for i in range(n_seeds):
        A, s_t, _, b = _sample_lwe_instance(96, 108, q=KYBER_Q, mode="cbd", eta=3, seed=seed_base + 700 + i)
        r = lwe_primal_usvp_attack(A, b, q=KYBER_Q, sigma=math.sqrt(1.5), beta=0)
        ts.append(float(r["elapsed_ms"]))
        if r["solved"] and r["s"] == s_t:
            ok += 1
    _rec("clean_lwe_n96_control", "Clean LWE Control (n=96)", "Proper eta=3 CBD noise, 0 side-channel", n_seeds, ok, ts, control=True)

    return {"n_seeds": n_seeds, "scenarios": scenarios}
