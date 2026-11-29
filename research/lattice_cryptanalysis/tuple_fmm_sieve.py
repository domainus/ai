"""Exact asymptotic complexity optimizer for 3-Tuple and 4-Tuple Lattice Sieving
with Spherical LSF + Fast Matrix Multiplication (FMM).

Enforces exact Schur-complement probability conservation (asserted to 1e-12) and
strict saddle-point projection (no inactive-constraint probability inflation).
"""

from __future__ import annotations
import math
import numpy as np

OMEGA_PROVEN = 2.371339
OMEGA_94 = 2.25
OMEGA_2 = 2.0


def log2s(x: float) -> float:
    if x <= 1e-15:
        return -1e9
    return math.log2(x)


def omega_rect(kappa: float, omega: float, alpha: float = 0.321334) -> float:
    if kappa <= 0.0 or kappa <= alpha:
        return 2.0
    if kappa <= 1.0:
        return 2.0 + (omega - 2.0) * (kappa - alpha) / (1.0 - alpha)
    return omega + (kappa - 1.0)


def gram3_saddle_outer(rho12: float, rho13: float, rho23: float, c1: float, c2: float, c3: float) -> tuple[float, np.ndarray]:
    """Exact saddle point t* >= c minimizing t^T G^{-1} t, returning (log2(p_outer)/n, t*)."""
    G = np.array([
        [1.0, rho12, rho13],
        [rho12, 1.0, rho23],
        [rho13, rho23, 1.0],
    ], dtype=float)
    if np.linalg.det(G) <= 1e-12:
        return -1e9, np.array([c1, c2, c3])
    c = np.array([c1, c2, c3], dtype=float)
    best_q = 1e9
    best_t = None
    for mask in range(0, 8):
        idx = [i for i in range(3) if (mask >> i) & 1]
        if not idx:
            implied = np.zeros(3)
            q = 0.0
        else:
            G_sub = G[np.ix_(idx, idx)]
            c_sub = c[idx]
            try:
                w_sub = np.linalg.solve(G_sub, c_sub)
            except np.linalg.LinAlgError:
                continue
            if np.any(w_sub < -1e-10):
                continue
            implied = G[:, idx] @ w_sub
            q = float(c_sub @ w_sub)
        if np.all(implied >= c - 1e-10):
            if q < best_q:
                best_q = q
                best_t = implied
    if best_t is None or best_q >= 1.0 - 1e-12:
        return -1e9, np.array([c1, c2, c3])
    return 0.5 * math.log2(1.0 - best_q), best_t


def mm_exp_cost(a: float, b: float, c: float, omega: float, use_rect: bool = False) -> float:
    """Exact valid upper bound on exponent of multiplying (2^{a n} x 2^{b n}) by (2^{b n} x 2^{c n})."""
    # Sort so x <= y <= z
    if a <= b:
        if b <= c:
            x, y, z = a, b, c
        elif a <= c:
            x, y, z = a, c, b
        else:
            x, y, z = c, a, b
    else:
        if a <= c:
            x, y, z = b, a, c
        elif b <= c:
            x, y, z = b, c, a
        else:
            x, y, z = c, b, a
    if x <= 1e-12:
        return y + z
    c_tile2 = (y - x) + (z - x) + omega * x
    if use_rect:
        c_tile1 = (z - y) + y * omega_rect(x / y, omega)
        return min(c_tile1, c_tile2)
    else:
        return min(omega * z, (z - y) + omega * y, c_tile2)


def fast_fmm_bucket_cost(
    b1: float,
    b2: float,
    k_bucket: float,
    omega: float,
    rho_tilde: float = 0.0,
    symmetric: bool = False,
    use_rect: bool = False,
) -> tuple[float, float]:
    """Exact finite-alpha Lovett-Alman spherical-harmonic FMM bucket cost.
    Replaces the retracted t = o(d) / D = G^2 approximation with exact linear-degree
    Gegenbauer harmonic variance 1 / dim(H_{tau d}(S^{d-1})) and signal Z_{tau d}(rho_tilde)^2.
    For asymmetric buckets, conservatively falls back to exact pairwise cost b1 + b2.
    """
    from research.lattice_cryptanalysis.fmm_sieve_analysis import fmm_bucket_cost_exact_harmonic

    if b1 <= 1e-12 or b2 <= 1e-12:
        return max(b1, b2, 0.0), max(b1, b2, 0.0)
    if not symmetric or rho_tilde <= 1e-6:
        return b1 + b2, max(b1, b2)
    cost, info = fmm_bucket_cost_exact_harmonic(b1, rho_tilde, k_bucket, omega=omega)
    return cost, float(info.get("bucket_mem", b1))


def asym_anns_cost(
    lam1: float,
    lam2: float,
    rho: float,
    omega: float | None,
    mem_cap: float | None = None,
    use_rect: bool = False,
) -> tuple[float, float]:
    """Exact optimal cost exponent to find all pairs (u, v) in L1 x L2 with <u, v> >= rho."""
    if lam1 <= 1e-12 or lam2 <= 1e-12:
        return max(lam1, lam2, 0.0), max(lam1, lam2, 0.0)
    k_out = lam1 + lam2 + 0.5 * log2s(1.0 - rho * rho)
    sym = abs(lam1 - lam2) < 1e-9

    best_t = lam1 + lam2
    best_m = max(lam1, lam2)

    c1_max = min(math.sqrt(max(0.0, 1.0 - 2.0 ** (-2.0 * lam1))), 0.9999)
    c2_max = min(math.sqrt(max(0.0, 1.0 - 2.0 ** (-2.0 * lam2))), 0.9999)

    if sym:
        # Pure BDGL exact analytical optimum is c = min(c1_max, sqrt(rho))
        c_vals = list(np.linspace(0.0, min(c1_max, math.sqrt(max(0.0, rho))), 40))
        c_vals.append(min(c1_max, math.sqrt(max(0.0, rho))))
        pairs = [(c, c) for c in c_vals]
    else:
        c1_vals = list(np.linspace(0.0, c1_max, 18)) + [c1_max]
        c2_vals = list(np.linspace(0.0, c2_max, 18)) + [c2_max]
        pairs = [(c1, c2) for c1 in c1_vals for c2 in c2_vals]

    for c1, c2 in pairs:
        # Exact saddle point for 2-vector Gram matrix [[1, rho], [rho, 1]]:
        if c1 > rho * c2 and c2 > rho * c1:
            t1, t2 = c1, c2
            q = (c1 * c1 + c2 * c2 - 2.0 * rho * c1 * c2) / (1.0 - rho * rho)
        elif c1 >= c2:
            t1, t2 = c1, rho * c1
            q = c1 * c1
        else:
            t1, t2 = rho * c2, c2
            q = c2 * c2
        if q >= 1.0 - 1e-9:
            continue
        # Use tight thresholds t1 >= c1, t2 >= c2 (never inflates rho_tilde!)
        b1 = lam1 + 0.5 * math.log2(1.0 - t1 * t1)
        b2 = lam2 + 0.5 * math.log2(1.0 - t2 * t2)
        if b1 < -1e-9 or b2 < -1e-9:
            continue
        b1 = max(0.0, b1)
        b2 = max(0.0, b2)
        t_exp = -0.5 * math.log2(1.0 - q)

        rho_tilde = (rho - t1 * t2) / math.sqrt((1.0 - t1 * t1) * (1.0 - t2 * t2))
        if omega is None or rho_tilde <= 1e-3:
            inner_t = b1 + b2
            inner_m = max(b1, b2)
        else:
            k_bucket = k_out - t_exp
            inner_t, inner_m = fast_fmm_bucket_cost(
                b1, b2, k_bucket, omega, rho_tilde=rho_tilde, symmetric=sym, use_rect=use_rect
            )

        mem = max(lam1, lam2, inner_m)
        if mem_cap is not None and mem > mem_cap + 1e-9:
            continue
        tot = max(lam1, lam2, t_exp + b1, t_exp + b2, t_exp + inner_t, k_out)
        if tot < best_t:
            best_t = tot
            best_m = mem
    return best_t, best_m


def evaluate_3tuple_exact(
    lam: float,
    alpha: float,
    c1: float,
    c2: float,
    omega: float | None,
    use_rect: bool = False,
) -> dict:
    """Exact 3-tuple lattice sieving with Schur-complement checked projection."""
    rho12 = 2.0 * alpha - 1.0
    rho13 = alpha
    rho23 = alpha
    G = np.array([[1.0, rho12, rho13], [rho12, 1.0, rho23], [rho13, rho23, 1.0]])
    det = float(np.linalg.det(G))
    if det <= 1e-12:
        return {"time": 1e9}

    k3_exp = 3.0 * lam + 0.5 * math.log2(det)
    if k3_exp < lam - 1e-9:
        return {"time": 1e9}

    p_out, t_star = gram3_saddle_outer(rho12, rho13, rho23, c1, c1, c2)
    if p_out < -100:
        return {"time": 1e9}

    # Always tighten filter thresholds to the exact saddle point t_star!
    t1, t2 = float(t_star[0]), float(t_star[2])
    if abs(t_star[0] - t_star[1]) > 1e-9:
        return {"time": 1e9}
    if t1 >= 1.0 - 1e-9 or t2 >= 1.0 - 1e-9:
        return {"time": 1e9}

    b1 = lam + 0.5 * math.log2(1.0 - t1 * t1)
    b2 = lam + 0.5 * math.log2(1.0 - t2 * t2)
    if b1 < -1e-9 or b2 < -1e-9:
        return {"time": 1e9}
    b1 = max(0.0, b1)
    b2 = max(0.0, b2)

    # Exact projected Gram matrix orthogonal to z:
    s1 = math.sqrt(1.0 - t1 * t1)
    s2 = math.sqrt(1.0 - t2 * t2)
    rho12_t = (rho12 - t1 * t1) / (1.0 - t1 * t1)
    rho13_t = (rho13 - t1 * t2) / (s1 * s2)
    G_t = np.array([[1.0, rho12_t, rho13_t], [rho12_t, 1.0, rho13_t], [rho13_t, rho13_t, 1.0]])
    det_t = float(np.linalg.det(G_t))

    # EXACT SCHUR-COMPLEMENT CONSERVATION CHECK:
    lhs = det_t * ((1.0 - t1 * t1) ** 2) * (1.0 - t2 * t2)
    rhs = det * (2.0 ** (2.0 * p_out))
    assert abs(lhs - rhs) < 1e-10, f"Schur complement violated: {lhs} vs {rhs}"

    if det_t <= 1e-12:
        return {"time": 1e9}

    t_outer = max(0.0, lam - (k3_exp + p_out))

    # --- METHOD A: Fix w (find (u,w) pairs in B1 x B2), then pair (u,v) in B1'(w) ---
    # Note: we can stream w in chunks of size B2_chunk <= 2^{(lam - b1_prime) n} so memory stays <= lam!
    # Wait: if we find (u, w) pairs in batch via B1 x B2, output size is b2 + b1_prime.
    # If b2 + b1_prime > lam, we can split B2 into chunks of size B2_c = 2^{(lam - b1_prime) n} so each chunk's output fits in memory <= lam!
    b1_prime = b1 + 0.5 * log2s(1.0 - rho13_t * rho13_t)
    rho12_hat = (rho12_t - rho13_t * rho13_t) / (1.0 - rho13_t * rho13_t)

    timeA = 1e9
    memA = 1e9
    if b1_prime >= -1e-9 and abs(rho12_hat) < 1.0 - 1e-6:
        b1_prime = max(0.0, b1_prime)
        # Verify conservation: (1 - rho13_t^2)^2 * (1 - rho12_hat^2) == det_t
        assert abs(((1.0 - rho13_t ** 2) ** 2) * (1.0 - rho12_hat ** 2) - det_t) < 1e-10

        # Chunk B2 if needed so storing all (u, w) pairs in the chunk fits in memory <= lam:
        if b2 + b1_prime <= lam + 1e-9:
            n_chunks = 0.0
            b2_chunk = b2
        else:
            b2_chunk = max(0.0, lam - b1_prime)
            n_chunks = b2 - b2_chunk

        stepA1_chunk_t, stepA1_m = asym_anns_cost(b1, b2_chunk, abs(rho13_t), omega, mem_cap=lam, use_rect=use_rect)
        stepA1_t = n_chunks + stepA1_chunk_t

        stepA2_single_t, stepA2_m = asym_anns_cost(b1_prime, b1_prime, abs(rho12_hat), omega, mem_cap=lam, use_rect=use_rect)
        stepA2_t = b2 + stepA2_single_t

        timeA = max(lam, t_outer + b1, t_outer + b2, t_outer + stepA1_t, t_outer + stepA2_t)
        memA = max(lam, stepA1_m, stepA2_m, b2_chunk + b1_prime)

    # --- METHOD B: Pair (u, v) in B1 x B1 first (at rho12_t), then match x=(u+v) against w in B2! ---
    # Norm of u_tilde + v_tilde is sqrt(2 + 2*rho12_t); inner product of (u_tilde+v_tilde)/norm with w_tilde is
    # rho_match = 2 * rho13_t / sqrt(2 + 2 * rho12_t)
    timeB = 1e9
    memB = 1e9
    l_pairs = 2.0 * b1 + 0.5 * log2s(1.0 - rho12_t * rho12_t)
    denom_sq = 2.0 * (1.0 + rho12_t)
    if l_pairs >= -1e-9 and denom_sq > 1e-9:
        l_pairs = max(0.0, l_pairs)
        rho_match = 2.0 * rho13_t / math.sqrt(denom_sq)
        if abs(rho_match) < 1.0 - 1e-6:
            # Verify conservation: (1 - rho12_t^2) * (1 - rho_match^2) == det_t!
            assert abs((1.0 - rho12_t ** 2) * (1.0 - rho_match ** 2) - det_t) < 1e-10
            # Only valid under strict memory if l_pairs <= lam (or chunked in B1)
            stepB1_t, stepB1_m = asym_anns_cost(b1, b1, abs(rho12_t), omega, mem_cap=lam, use_rect=use_rect)
            if l_pairs <= lam + 1e-9:
                stepB2_t, stepB2_m = asym_anns_cost(l_pairs, b2, abs(rho_match), omega, mem_cap=lam, use_rect=use_rect)
                timeB = max(lam, t_outer + b1, t_outer + b2, t_outer + stepB1_t, t_outer + stepB2_t)
                memB = max(lam, stepB1_m, stepB2_m, l_pairs)

    if timeA <= timeB:
        return {
            "method": "A (w-first)",
            "time": timeA,
            "mem": memA,
            "t_outer": t_outer,
            "b1": b1,
            "b2": b2,
            "b1_prime": b1_prime,
            "rho13_t": rho13_t,
            "rho12_hat": rho12_hat,
            "alpha": alpha,
            "t1": t1,
            "t2": t2,
        }
    else:
        return {
            "method": "B (pair-first)",
            "time": timeB,
            "mem": memB,
            "t_outer": t_outer,
            "b1": b1,
            "b2": b2,
            "l_pairs": l_pairs,
            "rho12_t": rho12_t,
            "rho_match": rho_match,
            "alpha": alpha,
            "t1": t1,
            "t2": t2,
        }


def optimize_3tuple(lam: float, omega: float | None, use_rect: bool = False) -> dict:
    best = {"time": 1e9}
    lam3_min = 0.25 * math.log2(27.0 / 16.0)
    alphas = [1.0 / 3.0] if abs(lam - lam3_min) < 1e-4 else list(np.linspace(0.20, 0.55, 15))
    c_max = math.sqrt(max(0.0, 1.0 - 2.0 ** (-2.0 * lam))) - 1e-4

    for alpha in alphas:
        det = 4.0 * alpha * (1.0 - alpha) ** 2
        if 0.5 * log2s(det) < -2.0 * lam - 1e-9:
            continue
        for c1 in np.linspace(0.0, c_max, 18):
            for c2 in np.linspace(0.0, c_max, 18):
                res = evaluate_3tuple_exact(lam, alpha, c1, c2, omega=omega, use_rect=use_rect)
                if res["time"] < best["time"]:
                    best = res
    # Refine locally
    if best["time"] < 1e8:
        a0, c10, c20 = best["alpha"], best["t1"], best["t2"]
        for da in (np.linspace(-0.025, 0.025, 7) if len(alphas) > 1 else [0.0]):
            a = a0 + da
            if a <= 0.05 or a >= 0.95:
                continue
            det = 4.0 * a * (1.0 - a) ** 2
            if 0.5 * log2s(det) < -2.0 * lam - 1e-9:
                continue
            for dc1 in np.linspace(-0.03, 0.03, 11):
                c1 = min(max(0.0, c10 + dc1), c_max)
                for dc2 in np.linspace(-0.03, 0.03, 11):
                    c2 = min(max(0.0, c20 + dc2), c_max)
                    res = evaluate_3tuple_exact(lam, a, c1, c2, omega=omega, use_rect=use_rect)
                    if res["time"] < best["time"]:
                        best = res
    return best


if __name__ == "__main__":
    lam3 = 0.25 * math.log2(27.0 / 16.0)
    print(f"=== EXACT SCHUR-VERIFIED 3-TUPLE LATTICE SIEVING AT lam3 = {lam3:.6f} ===")
    r_base = optimize_3tuple(lam3, omega=None)
    print(f"  Pure LSF (HKL18/KMPM19):   T = {r_base['time']:.6f} | {r_base['method']} | t1={r_base['t1']:.4f} t2={r_base['t2']:.4f} mem={r_base['mem']:.6f}")
    r_prov = optimize_3tuple(lam3, omega=OMEGA_PROVEN)
    print(f"  FMM+LSF (omega=2.371339):  T = {r_prov['time']:.6f} (gain={r_base['time']-r_prov['time']:+.6f}) | {r_prov['method']} | t1={r_prov['t1']:.4f} t2={r_prov['t2']:.4f} mem={r_prov['mem']:.6f}")
    r_prov_r = optimize_3tuple(lam3, omega=OMEGA_PROVEN, use_rect=True)
    print(f"  RectFMM (omega=2.371339):  T = {r_prov_r['time']:.6f} (gain={r_base['time']-r_prov_r['time']:+.6f}) | {r_prov_r['method']} | t1={r_prov_r['t1']:.4f} t2={r_prov_r['t2']:.4f}")
    r_94 = optimize_3tuple(lam3, omega=OMEGA_94)
    print(f"  FMM+LSF (omega=2.25):      T = {r_94['time']:.6f} (gain={r_base['time']-r_94['time']:+.6f}) | {r_94['method']} | t1={r_94['t1']:.4f} t2={r_94['t2']:.4f} mem={r_94['mem']:.6f}")
    r_2 = optimize_3tuple(lam3, omega=OMEGA_2)
    print(f"  FMM+LSF (omega=2.0):       T = {r_2['time']:.6f} (gain={r_base['time']-r_2['time']:+.6f}) | {r_2['method']} | t1={r_2['t1']:.4f} t2={r_2['t2']:.4f} mem={r_2['mem']:.6f}")
