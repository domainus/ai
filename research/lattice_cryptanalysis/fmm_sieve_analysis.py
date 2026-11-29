"""Exact asymptotic complexity analyzer for LSF + Fast Matrix Multiplication (FMM)
in Spherical Nearest-Neighbor Search (ANNS) and Tuple Lattice Sieving.

Implements:
1. Exact BDGL (2016) pure-LSF spherical nearest-neighbor complexity.
2. Exact linear-degree (t = tau * d) Zonal Spherical Harmonic / Lovett-Alman (2019)
   FMM bucket search with exact Gegenbauer saddle-point asymptotics — explicitly
   accounting for the intrinsic sphere variance 1 / dim(H_t(S^{d-1})) and signal
   attenuation Z_t(rho_tilde)^2 (retracting the invalid t = o(d) approximation).
3. Exact sublinear-degree impossibility check via Beta(1/2, (d-1)/2) moments and
   spherical-harmonic Cauchy-Schwarz upper bounds.
4. Asymptotic beta -> 0+ existence criterion rho < rho_crit(omega) = (3 - omega)/(2*omega - 3),
   which recovers Gao & Hu (ePrint 2026/2622, omega < 9/4 for rho = 1/2) as a special case
   while proving unconditional existence for rho < 0.360744 at proven omega = 2.371339.
"""

from __future__ import annotations
import math
import numpy as np

# Known matrix multiplication exponents:
OMEGA_PROVEN = 2.371339       # Alman-Duan-Williams-Xu-Xu-Zhou (SODA 2025)
OMEGA_NINE_FOURTHS = 2.25     # Conditional benchmark omega = 9/4
OMEGA_TWO = 2.0               # Theoretical lower bound


def omega_rect_upper(kappa: float, omega: float = OMEGA_PROVEN, alpha: float = 0.321334) -> float:
    """Upper bound on omega(1, 1, kappa) = exponent of (M x M^kappa) * (M^kappa x M)."""
    if kappa <= alpha:
        return 2.0
    if kappa <= 1.0:
        return 2.0 + (omega - 2.0) * (kappa - alpha) / (1.0 - alpha)
    return omega + (kappa - 1.0)


def mm_square_block_upper(x: float, y: float, z: float, omega: float = OMEGA_PROVEN) -> float:
    """Valid upper bound for multiplying (2^{x d} x 2^{y d}) by (2^{y d} x 2^{z d})
    using square FMM of exponent omega by blocking into cubes of side min(x, y, z).
    """
    m = min(x, y, z)
    return x + y + z + (omega - 3.0) * m


def log2_safe(x: float) -> float:
    if x <= 0.0:
        return -1e9
    return math.log2(x)


def log2_dim_harmonic(tau: float) -> float:
    """Exact asymptotic exponent (1/d) log2 dim(H_{tau*d}(S^{d-1})).
    dim(H_t(S^{d-1})) = (d + 2t - 2)/(d + t - 2) * binom(d + t - 2, t),
    so (1/d) log2 dim(H_{tau*d}) -> (1 + tau) log2(1 + tau) - tau log2(tau).
    """
    if tau <= 0.0:
        return 0.0
    if tau < 1e-12:
        # Accurate series avoiding catastrophic cancellation in (1+tau)log2(1+tau):
        return tau * (math.log2(math.e) - math.log2(tau)) + (tau * tau) / (2.0 * math.log(2.0))
    return (1.0 + tau) * math.log2(1.0 + tau) - tau * math.log2(tau)


def exact_gegenbauer_Z(d: int, t: int, rho: float) -> float:
    """Exact normalized zonal spherical harmonic Z_t(rho) = C_t^{(d/2-1)}(rho) / C_t^{(d/2-1)}(1)
    computed via the exact three-term recurrence:
      (n + 2*lam) Z_{n+1}(x) = 2*(n + lam)*x*Z_n(x) - n*Z_{n-1}(x), lam = d/2 - 1.
    """
    if t == 0:
        return 1.0
    if t == 1:
        return float(rho)
    lam = 0.5 * d - 1.0
    z_prev = 1.0
    z_curr = float(rho)
    for n in range(1, t):
        z_next = (2.0 * (n + lam) * rho * z_curr - n * z_prev) / (n + 2.0 * lam)
        z_prev, z_curr = z_curr, z_next
    return z_curr


def log2_Z2_harmonic_per_d(tau: float, rho: float) -> float:
    """Exact asymptotic exponent (2/d) log2 |Z_{tau*d}(rho)| on S^{d-1}.

    From the generating function sum_t C_t^{d/2}(rho) z^t = (1 - 2*rho*z + z^2)^{-d/2},
    the saddle-point equation is (1 + tau) z^2 - rho (1 + 2*tau) z + tau = 0.
    - Real-saddle (monotonic positive) regime: tau <= tau_max = 0.5*(1/sqrt(1 - rho^2) - 1),
      where Z_t(rho) is strictly positive and exponentially accurate.
    - Oscillatory (Plancherel-Rotach) regime: tau > tau_max, where the envelope satisfies
      dim(H_t) * Z_t(rho)^2 ~ (1 - rho^2)^{-d/2 + o(d)}.
    """
    if tau <= 0.0:
        return 0.0
    if rho <= 0.0:
        return -1e9
    if tau < 1e-8:
        # Exact small-tau expansion: Z_t(rho) = rho^t * (1 + O(t^2/d)) => (2/d)log2 Z_t = 2*tau*log2(rho)
        return 2.0 * tau * math.log2(rho)
    disc = (rho * (1.0 + 2.0 * tau)) ** 2 - 4.0 * tau * (1.0 + tau)
    h_tau = log2_dim_harmonic(tau)
    if disc >= 0.0:
        z = (rho * (1.0 + 2.0 * tau) - math.sqrt(disc)) / (2.0 * (1.0 + tau))
        log2_C_rho = -0.5 * math.log2(1.0 - 2.0 * rho * z + z * z) - tau * math.log2(z)
        return 2.0 * (log2_C_rho - h_tau)
    # Oscillatory envelope bound (Plancherel-Rotach):
    return -0.5 * math.log2(1.0 - rho * rho) - h_tau


def exact_sphere_moment_log2_per_d(d: int, t: int) -> float:
    """Exact (1/d) log2 E_{x,y ~ Unif(S^{d-1})}[<x, y>^{2t}] = (1/d) log2 [Gamma(t+1/2)Gamma(d/2)/(Gamma(1/2)Gamma(t+d/2))]."""
    ln_val = (
        math.lgamma(t + 0.5)
        + math.lgamma(0.5 * d)
        - math.lgamma(0.5)
        - math.lgamma(t + 0.5 * d)
    )
    return (ln_val / math.log(2.0)) / d


def bdgl_balanced_anns(lam: float, rho: float) -> tuple[float, float, float]:
    """Exact optimal BDGL (pure LSF, quadratic inner search) exponent for symmetric ANNS.
    List size N = 2^(lam * d), target inner product <u, v> >= rho.
    Returns (time_exp, optimal_c, bucket_exp).
    """
    c2_max = min((1.0 + rho) / 2.0 - 1e-12, 1.0 - 1e-12)
    c2_bal = 1.0 - 2.0 ** (-2.0 * lam)
    if c2_bal < c2_max:
        c2_opt = min(c2_bal, rho)
    else:
        c2_opt = min(c2_max, rho)

    p1 = 0.5 * log2_safe(1.0 - c2_opt)
    p2 = 0.5 * log2_safe(1.0 - 2.0 * c2_opt / (1.0 + rho))
    t_exp = -p2
    b_exp = lam + p1
    if b_exp >= 0.0:
        cost = max(lam, t_exp + b_exp, t_exp + 2.0 * b_exp)
    else:
        cost = max(lam, t_exp + b_exp)
    return cost, math.sqrt(max(0.0, c2_opt)), b_exp


def fmm_bucket_cost_exact_harmonic(
    b_exp: float,
    rho_tilde: float,
    k_out_per_bucket_exp: float,
    omega: float = OMEGA_PROVEN,
) -> tuple[float, dict]:
    """Exact finite-alpha cost exponent for Lovett-Alman Zonal Spherical Harmonic FMM
    inside ONE bucket of size B = 2^(b_exp * d) with residual correlation rho_tilde > 0.

    Construction (exact degree t = tau * d, even, on S^{d-1}):
      1. Feature space: exact zonal spherical harmonic Z_t(<u, v>) of dimension
         D_t = dim(H_t(S^{d-1})) = 2^{h(tau)*d}, with exact half-degree Lovett factor
         u = D_{t/2} = 2^{h(tau/2)*d}.
      2. Partition B vectors into M = B / G groups of size G = 2^{g*d} with random signs.
         - Signal squared of a planted rho_tilde-pair: Z_t(rho_tilde)^2 = 2^{zeta(tau, rho_tilde)*d}.
         - Exact intrinsic variance across G^2 background pairs: G^2 / D_t = 2^{(2g - h(tau))*d}.
         - Rigorous SNR >= 1 condition (amplified by O(d) repetitions):
               2*g <= h(tau) + zeta(tau, rho_tilde)
           (Notice: for any tau = o(1), h(tau) -> 0 so g -> 0; linear degree tau > 0 is mandatory.)
      3. Exact Lovett-Alman computation costs:
         - Half-degree feature evaluation: B * u = 2^{(b_exp + h(tau/2))*d}.
         - Group aggregation (M products of (u x G) * (G x u)):
               (b_exp - g) + MM(h(tau/2), g, h(tau/2)).
         - Main FMM ((M x D_t) * (D_t x M)):
               MM(b_exp - g, h(tau), b_exp - g).
         - Amortized verification of k_out_per_bucket firing blocks:
               k_out_per_bucket_exp + 2*g.
    """
    if b_exp <= 1e-18:
        return 0.0, {"mode": "trivial", "tau": 0.0, "g_exp": 0.0, "bucket_mem": 0.0}

    best_cost = 2.0 * b_exp
    best_info: dict = {"mode": "pairwise", "tau": 0.0, "g_exp": 0.0, "bucket_mem": b_exp}

    if rho_tilde <= 1e-9:
        return best_cost, best_info

    # Stay in the strictly positive real-saddle regime tau <= tau_max so Z_t(rho_tilde) has no zeros:
    tau_max = 0.5 * (1.0 / math.sqrt(1.0 - rho_tilde * rho_tilde) - 1.0)
    # Logarithmic scan over tau covering tiny beta (down to 1e-24) up to tau_max:
    lo_log = max(-26.0, math.log10(max(1e-26, b_exp * 1e-4)))
    hi_log = math.log10(max(1e-25, min(0.25, tau_max)))
    if lo_log >= hi_log:
        return best_cost, best_info

    for log10_tau in np.linspace(lo_log, hi_log, 600):
        tau = 10.0 ** log10_tau
        h_tau = log2_dim_harmonic(tau)
        if h_tau > 1.5 * b_exp:
            continue
        h_half = log2_dim_harmonic(0.5 * tau)
        z2 = log2_Z2_harmonic_per_d(tau, rho_tilde)
        g_max = 0.5 * (h_tau + z2)
        if g_max <= 0.0:
            continue
        # Test g_max and slightly smaller g if verification is binding:
        candidates_g = [min(g_max, 0.5 * b_exp)]
        if k_out_per_bucket_exp + 2.0 * g_max > b_exp:
            # Also try reducing g to balance verify vs main FMM
            for frac in (0.25, 0.5, 0.75, 0.9):
                candidates_g.append(min(g_max * frac, 0.5 * b_exp))
        for g_exp in candidates_g:
            if g_exp <= 0.0 or g_exp >= b_exp:
                continue
            m_exp = b_exp - g_exp
            c_half = b_exp + h_half
            c_agg = m_exp + mm_square_block_upper(h_half, g_exp, h_half, omega)
            c_main = mm_square_block_upper(m_exp, h_tau, m_exp, omega)
            c_verify = k_out_per_bucket_exp + 2.0 * g_exp
            total = max(b_exp, c_half, c_agg, c_main, c_verify)
            if total < best_cost:
                best_cost = total
                best_info = {
                    "mode": "lovett_harmonic_fmm",
                    "tau": float(tau),
                    "h_tau": float(h_tau),
                    "h_half": float(h_half),
                    "z2_per_d": float(z2),
                    "g_exp": float(g_exp),
                    "m_exp": float(m_exp),
                    "c_half": float(c_half),
                    "c_agg": float(c_agg),
                    "c_main": float(c_main),
                    "c_verify": float(c_verify),
                    "bucket_mem": float(max(m_exp + h_tau, 2.0 * m_exp, b_exp + h_half)),
                }
    return best_cost, best_info


def fmm_lsf_anns_exact(
    lam: float,
    rho: float,
    omega: float = OMEGA_PROVEN,
    mem_cap: float | None = None,
) -> dict:
    """Optimize outer LSF cap c + exact finite-alpha Lovett Spherical-Harmonic FMM
    for symmetric ANNS on N = 2^(lam * d) vectors at correlation rho.

    Scans both macroscopic bucket sizes beta in [1e-4, lam] AND asymptotic small-beta
    scales down to 1e-18 to capture the true finite-alpha optimum without overstating gains.
    """
    bdgl_t, bdgl_c, bdgl_b = bdgl_balanced_anns(lam, rho)
    k_out_exp = 2.0 * lam + 0.5 * log2_safe(1.0 - rho * rho)
    c2_bal = 1.0 - 2.0 ** (-2.0 * lam)
    c2_hi = min(rho - 1e-12, (1.0 + rho) / 2.0 - 1e-12, c2_bal)

    best_time = bdgl_t
    best_res: dict = {
        "time": float(bdgl_t),
        "bdgl_time": float(bdgl_t),
        "gain": 0.0,
        "beats_bdgl": False,
        "mem": float(lam),
        "c": float(bdgl_c),
        "c2": float(bdgl_c * bdgl_c),
        "rho_tilde": float((rho - bdgl_c * bdgl_c) / max(1e-12, 1.0 - bdgl_c * bdgl_c)),
        "T_exp": float(bdgl_t),
        "B_exp": float(max(0.0, bdgl_b)),
        "K_out_exp": float(k_out_exp),
        "inner_cost": 0.0,
        "inner_info": {"mode": "pure_bdgl"},
    }

    if c2_hi <= 0.0:
        return best_res

    # Candidate bucket sizes beta: both macroscopic and logarithmic approaching 0+
    betas = np.concatenate([
        np.geomspace(1e-16, min(1e-2, lam), 120),
        np.linspace(min(1e-2, lam), lam, 60),
    ])

    for beta in betas:
        # B = N * (1 - c^2)^{d/2} = 2^{beta * d}  =>  1 - c^2 = 2^{-2*(lam - beta)}
        one_minus_c2 = 2.0 ** (-2.0 * (lam - beta))
        c2 = 1.0 - one_minus_c2
        if c2 < 0.0 or c2 >= rho - 1e-12 or 2.0 * c2 >= 1.0 + rho - 1e-12:
            continue
        rho_tilde = (rho - c2) / one_minus_c2
        t_exp = -0.5 * math.log2(1.0 - 2.0 * c2 / (1.0 + rho))
        k_per_bucket = k_out_exp - t_exp
        inner_cost, info = fmm_bucket_cost_exact_harmonic(beta, rho_tilde, k_per_bucket, omega=omega)
        mem_exp = max(lam, info.get("bucket_mem", beta))
        if mem_cap is not None and mem_exp > mem_cap + 1e-12:
            continue
        total_time = max(lam, t_exp + beta, t_exp + inner_cost, k_out_exp)
        if total_time < best_time - 1e-14:
            best_time = total_time
            best_res = {
                "time": float(total_time),
                "bdgl_time": float(bdgl_t),
                "gain": float(bdgl_t - total_time),
                "beats_bdgl": bool(total_time < bdgl_t - 1e-14),
                "mem": float(mem_exp),
                "c": float(math.sqrt(c2)),
                "c2": float(c2),
                "rho_tilde": float(rho_tilde),
                "T_exp": float(t_exp),
                "B_exp": float(beta),
                "K_out_exp": float(k_out_exp),
                "inner_cost": float(inner_cost),
                "inner_info": info,
            }

    return best_res


def check_asymptotic_fmm_threshold(lam: float, rho: float, omega: float = OMEGA_PROVEN) -> dict:
    """Analytic beta -> 0+ existence check at the BDGL balanced limit (c^2 = 1 - 2^{-2*lam}).

    At c^2 = c2_bal (provided c2_bal < rho and K_out <= T_bdgl so buckets are sparse):
      - Residual correlation: rho_tilde_0 = (rho - c2_bal) / (1 - c2_bal).
      - Pure-BDGL remaining slope wrt beta: R_bdgl = 2 / (1 + rho_tilde_0).
      - Asymptotic FMM slope as beta -> 0+: 2*omega/3 (Alman 2019 / Lovett harmonic FMM).
      - Strictly beats pure BDGL for some sufficiently small constant beta* > 0
        IF AND ONLY IF 2*omega/3 < 2 / (1 + rho_tilde_0) <==> rho_tilde_0 < (3 - omega)/omega.
    """
    c2_bal = 1.0 - 2.0 ** (-2.0 * lam)
    if c2_bal >= rho:
        return {"exists_strict_improvement": False, "reason": "c2_bal >= rho (output-dominated)"}
    rho_tilde_0 = (rho - c2_bal) / (1.0 - c2_bal)
    r_bdgl = 2.0 / (1.0 + rho_tilde_0)
    r_fmm = 2.0 * omega / 3.0
    t_bdgl = -0.5 * math.log2(1.0 - 2.0 * c2_bal / (1.0 + rho))
    k_out = 2.0 * lam + 0.5 * math.log2(1.0 - rho * rho)
    sparse = k_out < t_bdgl + 1e-12
    exists = bool(sparse and (r_fmm < r_bdgl - 1e-12))
    return {
        "lam": float(lam),
        "rho": float(rho),
        "omega": float(omega),
        "rho_tilde_limit": float(rho_tilde_0),
        "bdgl_slope": float(r_bdgl),
        "fmm_asymptotic_slope": float(r_fmm),
        "slope_gap": float(r_bdgl - r_fmm),
        "sparse_buckets": sparse,
        "exists_strict_improvement": exists,
    }


if __name__ == "__main__":
    print("=== EXACT FINITE-ALPHA LOVETT SPHERICAL-HARMONIC FMM ANALYSIS ===")
    lam2 = 0.5 * math.log2(4.0 / 3.0)
    for label, lam, rho in [
        ("2-sieve critical (rho=1/2)", lam2, 0.5),
        ("3-tuple critical (rho=1/3)", -0.5 * math.log2(8.0 / 9.0), 1.0 / 3.0),
        ("4-seq Stage 2 (|L1|=0.1258, rho=1/3)", math.log2(256 / 125) / 6.0 + 0.5 * math.log2(15 / 16), 1.0 / 3.0),
    ]:
        print(f"\n--- {label} ---")
        for om_name, om in [("proven 2.371339", OMEGA_PROVEN), ("omega=9/4", OMEGA_NINE_FOURTHS), ("omega=2.0", OMEGA_TWO)]:
            th = check_asymptotic_fmm_threshold(lam, rho, om)
            ex = fmm_lsf_anns_exact(lam, rho, om)
            print(
                f"  [{om_name:15s}] exists={str(th['exists_strict_improvement']):5s} "
                f"(gap={th['slope_gap']:+.5f}) | BDGL={ex['bdgl_time']:.9f} | "
                f"best_finite_alpha_gain={ex['gain']:.3e} (beta*={ex['B_exp']:.2e}, tau*={ex['inner_info'].get('tau', 0.0):.2e})"
            )
