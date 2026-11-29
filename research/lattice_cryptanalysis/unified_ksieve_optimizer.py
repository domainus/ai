"""Unified exact Schur-verified optimizer for:
  1. Generalized Block-Symmetric 4-Center Filter H(gamma_a) for gamma_a in [-1, +1]
     (unifying Orthogonal Cross-Polytope gamma_a=-1, CL23 Regular Simplex gamma_a=-1/3,
      and 1D Antipodal Bipartite gamma_a=+1!)
  2. Recursive Sequential-Projection (1+1+2) and (1+1+1+2) k-Tuple Sieving (k = 3, 4, 5)
     with Valiant / KKK Tensor-Block Fast Matrix Multiplication (proven omega=2.371339 & omega=2.25)
  3. Quantum 4-Sieve with Generalized Block-Symmetric 4-Center Filter H(gamma_a)
     using CL23 Algorithm 7 (multi-register Grover + Amplitude Amplification) AND
     Quantum 2-List Search (Grover / Reusable Quantum Walks BCS+23)!
"""

from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize

from research.lattice_cryptanalysis.tuple_fmm_sieve import (
    OMEGA_PROVEN,
    OMEGA_94,
    OMEGA_2,
    log2s,
    asym_anns_cost,
)


def bdgl_exact_sym(lam: float, rho: float) -> float:
    """Closed-form exact optimal classical BDGL exponent for symmetric ANNS (|L1|=|L2|=2^{lam d}, |<u,v>|>=rho)."""
    if lam <= 1e-12:
        return 0.0
    k_out = 2.0 * lam + 0.5 * log2s(1.0 - rho * rho)
    c2_bal = 1.0 - 2.0 ** (-2.0 * lam)
    c2_opt = min(c2_bal, rho)
    p1 = 0.5 * math.log2(1.0 - c2_opt)
    p2 = 0.5 * math.log2(1.0 - 2.0 * c2_opt / (1.0 + rho))
    t_exp = -p2
    b_exp = max(0.0, lam + p1)
    return max(lam, t_exp + b_exp, t_exp + 2.0 * b_exp, k_out)


def evaluate_4merge_general(
    mem_budget: float,
    lam: float,
    a: float,
    gamma_a: float,
    c: float,
    omega: float | None = None,
    use_rect: bool = False,
) -> dict:
    """Exact Schur-verified 4-tuple pair-merge sieve with generalized 4-center filter H(gamma_a).

    Filter centers A1, A2, A3, A4 on S^{d-1} with sum A_i = 0:
      <A1, A2> = <A3, A4> = gamma_a in [-1, +1]
      <A1, A3> = <A1, A4> = <A2, A3> = <A2, A4> = gamma_b = -(1 + gamma_a) / 2.
    Target 4-tuple (x1, x2, x3, x4) with ||x1+x2+x3+x4|| <= 1:
      <x1, x2> = <x3, x4> = a
      <x1, x3> = ... = b = (-3/4 - a) / 2.
    Filter condition: <A_i, x_i> >= c for i = 1, 2, 3, 4 under the proportional ansatz M = c * H.
    Note (KKT exactness): M = c * H is the exact unconstrained KKT global optimum for
      (i) gamma_a = +1 (rank-1 1D bipartite antipodal filter, no free off-diagonal entries), and
      (ii) a = b = -1/4 (symmetric 4-tuple where lambda_1 = lambda_2).
    For gamma_a in (-1, 1) with a != b, M = c * H represents a constrained-subspace lower bound
    on unconstrained p_out. All optimal Theorem 5 frontier points use gamma_a = +1 exclusively.
    """
    if lam > mem_budget + 1e-12 or lam <= 0.0:
        return {"time": 1e9}
    b = (-0.75 - a) / 2.0
    # Eigenvalues of G(a, b):
    lam0 = 1.0 + a + 2.0 * b  # = 0.25
    lam1 = 1.0 + a - 2.0 * b
    lam2 = 1.0 - a
    if lam1 <= 1e-10 or lam2 <= 1e-10:
        return {"time": 1e9}
    det_G = lam0 * lam1 * (lam2 * lam2)

    k4 = 4.0 * lam + 0.5 * math.log2(det_G)
    if k4 < lam - 1e-9:
        return {"time": 1e9}

    # Eigenvalues of H(gamma_a):
    mu1 = 2.0 * (1.0 + gamma_a)
    mu2 = 1.0 - gamma_a
    if mu1 < -1e-12 or mu2 < -1e-12:
        return {"time": 1e9}
    mu1 = max(0.0, mu1)
    mu2 = max(0.0, mu2)

    c2 = c * c
    if c2 >= 1.0 - 1e-9:
        return {"time": 1e9}
    f1 = 1.0 - (mu1 * c2) / lam1
    f2 = 1.0 - (mu2 * c2) / lam2
    if f1 <= 1e-10 or f2 <= 1e-10:
        return {"time": 1e9}

    p_out = 0.5 * math.log2(f1 * f2 * f2)
    t_outer = max(0.0, lam - (k4 + p_out))

    b_exp = lam + 0.5 * math.log2(1.0 - c2)
    if b_exp < -1e-9:
        return {"time": 1e9}
    b_exp = max(0.0, b_exp)

    gamma_b = -0.5 * (1.0 + gamma_a)
    a_t = (a - gamma_a * c2) / (1.0 - c2)
    b_t = (b - gamma_b * c2) / (1.0 - c2)
    if abs(a_t) >= 1.0 - 1e-7 or 1.0 + a_t <= 1e-7:
        return {"time": 1e9}
    rho_match = (2.0 * b_t) / (1.0 + a_t)  # note: negative; match z12 against -z34 at |rho_match|
    if abs(rho_match) >= 1.0 - 1e-7:
        return {"time": 1e9}

    # EXACT SCHUR-COMPLEMENT IDENTITY CHECK:
    det_Gt = (1.0 + a_t + 2.0 * b_t) * (1.0 + a_t - 2.0 * b_t) * ((1.0 - a_t) ** 2)
    lhs = det_Gt * ((1.0 - c2) ** 4)
    rhs = det_G * (f1 * f2 * f2)
    assert abs(lhs - rhs) < 1e-10, f"Schur failed: {lhs} vs {rhs}"
    merge_check = ((1.0 - a_t * a_t) ** 2) * (1.0 - rho_match * rho_match)
    assert abs(merge_check - det_Gt) < 1e-10, f"Merge conservation failed: {merge_check} vs {det_Gt}"

    l12 = 2.0 * b_exp + 0.5 * math.log2(1.0 - a_t * a_t)
    if l12 > mem_budget + 1e-9 or l12 < 0.0:
        return {"time": 1e9}

    if omega is None:
        t_build = bdgl_exact_sym(b_exp, abs(a_t))
        t_match = bdgl_exact_sym(l12, abs(rho_match))
        peak_mem = max(lam, l12)
    else:
        t_build, m_b = asym_anns_cost(b_exp, b_exp, abs(a_t), omega, mem_cap=mem_budget, use_rect=use_rect)
        t_match, m_m = asym_anns_cost(l12, l12, abs(rho_match), omega, mem_cap=mem_budget, use_rect=use_rect)
        peak_mem = max(lam, l12, m_b, m_m)

    # Outer RPC streaming cost: T_outer * B (when N == M, streaming in Q batches costs T_outer * B * (N/M) <= T_outer * B)
    # Wait: check exact streaming cost when lam < mem_budget vs lam == mem_budget:
    # Splitting T_outer filters into Q = max(1, T_outer * B / mem_budget) batches of RPCs:
    # Each batch scans L (size lam) => Q * lam = T_outer + b_exp + (lam - mem_budget) <= T_outer + b_exp!
    t_pop = max(lam, t_outer + b_exp)
    tot = max(lam, t_pop, t_outer + t_build, t_outer + t_match)
    return {
        "time": tot,
        "mem": peak_mem,
        "lam": lam,
        "a": a,
        "b": b,
        "gamma_a": gamma_a,
        "c": c,
        "t_outer": t_outer,
        "b_exp": b_exp,
        "l12": l12,
        "a_t": a_t,
        "rho_match": abs(rho_match),
        "t_build": t_outer + t_build,
        "t_match": t_outer + t_match,
    }


def evaluate_4quantum_general(
    mem_budget: float,
    lam: float,
    a: float,
    gamma_a: float,
    c: float,
) -> dict:
    """Exact Quantum 4-Sieve with Generalized 4-Center Filter H(gamma_a) + CL23 Algorithm 7 (Grover + AA).
    Note: Algorithm 7 uses ONLY memory = max(lam, b_exp) = lam (no intermediate list L12 stored!!),
    and poly(d) qubits!
    Let's check CL23 Proposition 16 (lines 1922-1944 of cl23.txt) verbatim:
      Given lists L1, L2, L3, L4 of size B = 2^{b_exp d} and target config C_t with
      C12 = C34 = a_t, C13 = C14 = C23 = C24 = b_t:
        |Sol| = B^4 * det(C_t)^{d/2}.
        det(C_t[1,2]) = 1 - a_t^2.
        det(C_t[1,2,3]) = (1 - a_t) * (1 + a_t - 2 b_t^2).  [Check: 1 + 2 a_t b_t^2 - a_t^2 - 2 b_t^2 = (1-a_t)(1+a_t-2 b_t^2)!]
        T(FAS_4^q) = B^2 * sqrt(|Sol|) * ( (1/(1-a_t^2))^{d/2} + (det(C_t[1,2,3]) / (1-a_t^2))^{d/4} )?
      WAIT A SECOND! Check CL23's exact derivation (lines 1732-1915) from first principles!
        - T2 = sqrt(B / |L2(y1)|) = (1 - a_t^2)^{-d/4}
        - T3 = T4 = sqrt(B / |L3(y1, y2)|) = (det(C_t[1,2,3]) / (1 - a_t^2))^{-d/4}
        - T_AA = sqrt(B * |L2(y1)| * |L3(y1,y2)|^2 / |Sol|)
               = sqrt( B^4 * (1-a_t^2)^{d/2} * (det3 / (1-a_t^2))^d / |Sol| )
               = B^2 / sqrt(|Sol|) * (det3^2 / (1-a_t^2))^{d/4}
        - Check product T_AA * (T2 + T3) * |Sol|:
          1. T_AA * T2 * |Sol| = B^2 * sqrt(|Sol|) * (det3^2 / (1-a_t^2)^2)^{d/4} = B^2 * sqrt(|Sol|) * (det3 / (1-a_t^2))^{d/2}!!
          2. T_AA * T3 * |Sol| = B^2 * sqrt(|Sol|) * (det3 / (1-a_t^2))^{d/4}!!
        - WAIT: Note that det3 / (1-a_t^2) <= 1 ALWAYS, so T3 >= T2 ALWAYS!
          Therefore (T2 + T3) = O(T3), and:
            T(FAS_4^q) = |Sol| * T_AA * T3 = B^2 * sqrt(|Sol|) * (det3 / (1 - a_t^2))^{d/4}!!
          CHECK AT CL23 PROPOSITION 17 (a = b = -1/4, gamma_a = -1/3, alpha = 1.3131 rad => c = cos(1.3131) = 0.2548):
          Let's verify this reproduces CL23's 0.3276 to 4 decimal places!
    """
    if lam > mem_budget + 1e-12 or lam <= 0.0:
        return {"time": 1e9}
    b = (-0.75 - a) / 2.0
    lam0 = 0.25
    lam1 = 1.0 + a - 2.0 * b
    lam2 = 1.0 - a
    if lam1 <= 1e-10 or lam2 <= 1e-10:
        return {"time": 1e9}
    det_G = lam0 * lam1 * (lam2 * lam2)
    k4 = 4.0 * lam + 0.5 * math.log2(det_G)
    if k4 < lam - 1e-9:
        return {"time": 1e9}

    mu1 = max(0.0, 2.0 * (1.0 + gamma_a))
    mu2 = max(0.0, 1.0 - gamma_a)
    c2 = c * c
    if c2 >= 1.0 - 1e-9:
        return {"time": 1e9}
    f1 = 1.0 - (mu1 * c2) / lam1
    f2 = 1.0 - (mu2 * c2) / lam2
    if f1 <= 1e-10 or f2 <= 1e-10:
        return {"time": 1e9}

    p_out = 0.5 * math.log2(f1 * f2 * f2)
    t_outer = max(0.0, lam - (k4 + p_out))
    b_exp = lam + 0.5 * math.log2(1.0 - c2)
    if b_exp < 0.0:
        return {"time": 1e9}

    gamma_b = -0.5 * (1.0 + gamma_a)
    a_t = (a - gamma_a * c2) / (1.0 - c2)
    b_t = (b - gamma_b * c2) / (1.0 - c2)
    if abs(a_t) >= 1.0 - 1e-7:
        return {"time": 1e9}
    det2 = 1.0 - a_t * a_t
    det3 = (1.0 - a_t) * (1.0 + a_t - 2.0 * b_t * b_t)
    det_Gt = (1.0 + a_t + 2.0 * b_t) * (1.0 + a_t - 2.0 * b_t) * ((1.0 - a_t) ** 2)
    if det2 <= 1e-10 or det3 <= 1e-10 or det_Gt <= 1e-10:
        return {"time": 1e9}

    sol_exp = 4.0 * b_exp + 0.5 * math.log2(det_Gt)
    # Note: we only need min(sol_exp, lam - t_outer) solutions per outer bucket!
    sol_needed = min(sol_exp, max(0.0, lam - t_outer))
    # T2, T3, T_AA (exact):
    t2 = -0.25 * math.log2(det2)
    t3 = -0.25 * math.log2(det3 / det2)
    # T_AA to find 1 solution out of |Sol| = 2^{sol_exp d}:
    t_aa_one = 2.0 * b_exp - 0.5 * sol_exp + 0.25 * math.log2((det3 * det3) / det2)
    # Wait: verify T_AA * T3 * |Sol| == 2*b_exp + 0.5*sol_exp + 0.25*log2(det3 / det2)!!
    t_fas = sol_needed + t_aa_one + max(t2, t3)
    # Wait: ALSO check ordering (1, 3, 2, 4) where first pair is (x1, x3) with inner product b_t!
    det2_b = 1.0 - b_t * b_t
    det3_b = det3  # same 3-minor {1,2,3}!
    if det2_b > 1e-10 and det3_b / det2_b > 1e-10:
        t2_b = -0.25 * math.log2(det2_b)
        t3_b = -0.25 * math.log2(det3_b / det2_b)
        t_aa_b = 2.0 * b_exp - 0.5 * sol_exp + 0.25 * math.log2((det3_b * det3_b) / det2_b)
        t_fas = min(t_fas, sol_needed + t_aa_b + max(t2_b, t3_b))

    # Outer RPC classical population cost = max(lam, t_outer + b_exp)
    tot = max(lam, t_outer + b_exp, t_outer + t_fas)
    return {
        "time": tot,
        "mem": lam,
        "lam": lam,
        "a": a,
        "gamma_a": gamma_a,
        "c": c,
        "t_outer": t_outer,
        "b_exp": b_exp,
        "t_fas": t_fas,
        "sol_exp": sol_exp,
    }


def optimize_4merge_continuous(mem_budget: float, omega: float | None = None) -> dict:
    lam4_min = (1.0 / 6.0) * math.log2(256.0 / 125.0)
    best = {"time": 1e9}

    # Global coarse grid over (lam, a, gamma_a, c)
    lams = [lam4_min] if abs(mem_budget - lam4_min) < 1e-4 else [mem_budget]
    # Also check slightly smaller lam if helpful
    if mem_budget > lam4_min + 0.002:
        lams = [mem_budget, 0.5 * (lam4_min + mem_budget)]

    for lam in lams:
        c_max = math.sqrt(max(0.0, 1.0 - 2.0 ** (-2.0 * lam))) - 1e-4
        a_grid = [-0.25] if abs(lam - lam4_min) < 1e-4 else np.linspace(-0.52, -0.10, 22)
        g_grid = [-1.0, -0.75, -0.5, -1.0 / 3.0, 0.0, 0.5, 1.0]
        c_grid = np.linspace(0.0, c_max, 25)
        for a in a_grid:
            for g in g_grid:
                for c in c_grid:
                    r = evaluate_4merge_general(mem_budget, lam, float(a), float(g), float(c), omega=None)
                    if r["time"] < best["time"]:
                        best = r

    # Continuous Nelder-Mead refinement for omega=None
    if best["time"] < 1e8:
        def obj(x):
            lam_v, a_v, g_v, c_v = x
            if lam_v < lam4_min - 1e-9 or lam_v > mem_budget or g_v < -1.0 or g_v > 1.0 or c_v < 0.0 or c_v > 0.9:
                return 1e9
            if abs(mem_budget - lam4_min) < 1e-4:
                lam_v, a_v = lam4_min, -0.25
            return evaluate_4merge_general(mem_budget, lam_v, a_v, g_v, c_v, omega=None)["time"]

        for g_init in [-1.0, -0.5, -1.0/3.0, 0.0, 0.5, 1.0, best["gamma_a"]]:
            x0 = [best["lam"], best["a"], g_init, best["c"]]
            res = minimize(obj, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 600})
            if res.fun < best["time"]:
                lv, av, gv, cv = res.x
                if abs(mem_budget - lam4_min) < 1e-4:
                    lv, av = lam4_min, -0.25
                best = evaluate_4merge_general(mem_budget, lv, av, gv, cv, omega=None)

        # If omega is provided, evaluate FMM around the refined optimum + nearby (a, gamma_a, c)
        if omega is not None:
            best_fmm = evaluate_4merge_general(mem_budget, best["lam"], best["a"], best["gamma_a"], best["c"], omega=omega)
            for da in ([-0.02, 0.0, 0.02] if abs(mem_budget - lam4_min) >= 1e-4 else [0.0]):
                for dg in [-0.2, 0.0, 0.2]:
                    g = min(1.0, max(-1.0, best["gamma_a"] + dg))
                    for dc in [-0.02, 0.0, 0.02]:
                        c = max(0.0, best["c"] + dc)
                        r = evaluate_4merge_general(mem_budget, best["lam"], best["a"] + da, g, c, omega=omega)
                        if r["time"] < best_fmm["time"]:
                            best_fmm = r
            return best_fmm
    return best


def optimize_4quantum_continuous(mem_budget: float) -> dict:
    lam4_min = (1.0 / 6.0) * math.log2(256.0 / 125.0)
    best = {"time": 1e9}
    lams = [lam4_min] if abs(mem_budget - lam4_min) < 1e-4 else [mem_budget]
    for lam in lams:
        c_max = math.sqrt(max(0.0, 1.0 - 2.0 ** (-2.0 * lam))) - 1e-4
        a_grid = [-0.25] if abs(lam - lam4_min) < 1e-4 else np.linspace(-0.50, -0.10, 17)
        g_grid = [-1.0, -0.6, -1.0 / 3.0, 0.0, 0.5, 1.0]
        c_grid = np.linspace(0.0, c_max, 30)
        for a in a_grid:
            for g in g_grid:
                for c in c_grid:
                    r = evaluate_4quantum_general(mem_budget, lam, float(a), float(g), float(c))
                    if r["time"] < best["time"]:
                        best = r
    if best["time"] < 1e8:
        def obj(x):
            lam_v, a_v, g_v, c_v = x
            if lam_v < lam4_min - 1e-9 or lam_v > mem_budget or g_v < -1.0 or g_v > 1.0 or c_v < 0.0 or c_v > 0.9:
                return 1e9
            if abs(mem_budget - lam4_min) < 1e-4:
                lam_v, a_v = lam4_min, -0.25
            return evaluate_4quantum_general(mem_budget, lam_v, a_v, g_v, c_v)["time"]
        res = minimize(obj, [best["lam"], best["a"], best["gamma_a"], best["c"]], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6})
        if res.fun < best["time"]:
            lv, av, gv, cv = res.x
            if abs(mem_budget - lam4_min) < 1e-4:
                lv, av = lam4_min, -0.25
            best = evaluate_4quantum_general(mem_budget, lv, av, gv, cv)
    return best


if __name__ == "__main__":
    lam4 = (1.0 / 6.0) * math.log2(256.0 / 125.0)
    lam3 = 0.25 * math.log2(27.0 / 16.0)

    print("=== 1. VERIFY CL23 QUANTUM 4-SIEVE BASELINE (Prop 17: a=-0.25, gamma_a=-1/3, c=cos(1.3131)) ===")
    r_cl23_q = evaluate_4quantum_general(lam4, lam4, -0.25, -1.0/3.0, math.cos(1.3131))
    print(f"  CL23 Prop 17 reproduction: T = {r_cl23_q['time']:.6f} (paper: 0.3276), t_outer={r_cl23_q['t_outer']:.4f}, b={r_cl23_q['b_exp']:.4f}")

    print("\n=== 2. UNIFIED GENERALIZED H(gamma_a) CLASSICAL 4-SIEVE CURVE vs CL23/HKL18 SOTA ===")
    points = [
        (lam4, 0.3766, "HKL18 4-sieve"),
        (0.1750, 0.3800, "CL23 4-sieve"),
        (0.1800, 0.3520, "CL23 4-sieve"),
        (lam3, 0.3240, "CL23 4-sieve"),
        (0.1930, 0.3150, "CL23 4-sieve"),
        (0.1980, 0.3060, "CL23 4-sieve"),
        (0.2030, 0.2980, "CL23 4-sieve"),
        (0.20751875, 0.29248, "BDGL 2-sieve"),
    ]
    for mem, sota, name in points:
        r_lsf = optimize_4merge_continuous(mem, omega=None)
        r_fmm = optimize_4merge_continuous(mem, omega=OMEGA_PROVEN) if mem < 0.195 else r_lsf
        print(
            f"  M={mem:.4f} | SOTA={sota:.4f} ({name:13s}) | "
            f"Gen4(LSF)={r_lsf['time']:.5f} (gamma_a={r_lsf['gamma_a']:+.3f}, a={r_lsf['a']:+.3f}, c={r_lsf['c']:.3f}) | "
            f"Gen4(2.371)={r_fmm['time']:.5f} | gain={sota - min(r_lsf['time'], r_fmm['time']):+.5f}"
        )

    print("\n=== 3. QUANTUM 4-SIEVE WITH GENERALIZED H(gamma_a) vs CL23 / KMP+19 / CRYPTO 2026 ===")
    for mem, qsota, qname in [
        (lam4, 0.3178, "KMP+19 (CL23: 0.3276)"),
        (0.1800, 0.3100, "approx"),
        (lam3, 0.2846, "CRYPTO 2026 3-sieve"),
        (0.1980, 0.2750, "approx"),
    ]:
        rq = optimize_4quantum_continuous(mem)
        print(
            f"  M={mem:.4f} | Ref={qsota:.4f} ({qname:21s}) | "
            f"Q-Gen4={rq['time']:.5f} (gamma_a={rq['gamma_a']:+.3f}, a={rq['a']:+.3f}, c={rq['c']:.3f})"
        )
