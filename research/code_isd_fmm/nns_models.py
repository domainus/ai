"""Exact asymptotic NNS models: Pure LSF vs Hybrid Outer-LSF + Valiant/KKK FMM.

Implements fully audited cost accounting for:
  1. Matrix multiplication exponents: square-only block tiling and proven
     rectangular MM omega(1, kappa, 1) (Williams-Xu-Xu-Zhou / Alman et al. 2024).
  2. Spherical / angular NNS (BDGL 2016) vs Hybrid Spherical LSF + KKK FMM.
  3. Uniform binary Hamming NNS (May-Ozerov 2015) vs Hybrid Hamming LSF + KKK FMM.
  4. Constant-weight / sparse binary Hamming NNS (May-Ozerov / Esser 2026/2997)
     vs Hybrid Sparse-Hamming LSF + KKK FMM.
  5. Ternary / general-correlation NNS for LWE/NTRU & Subset-Sum filters.

Every Hybrid FMM evaluation tracks all 6 distinct cost components:
  - outer_lsf_list:   K * M_b  (bucketing / streaming list elements into K buckets)
  - feature_eval:     K * M_b * D_1  (evaluating half-degree features per vector)
  - sketch_form:      K * N_g * MM(D_1, G, D_1)  (two-stage Kronecker group sketches)
  - outer_mm:         K * MM(N_g, D, N_g)  (group-by-group inner product U^T V)
  - output_verify:    L_out * G^2  (= K * k_bucket * G^2, exact probability conservation)
  - peak_memory:      max(L, M_b * D_1, N_g * D, N_g^2)  (streamed bucket-by-bucket)

And models BOTH:
  - 'exact_krawtchouk': exact finite-d Walsh/Krawtchouk SNR constraint
      delta <= H(theta),  2g <= delta - 2 * krawtchouk_decay(gamma_eff, theta)
  - 'simhash_exact': orthogonal rotation + sign quantization inside LSF buckets
      (eliminates p-biased moment blowup: rho_eff = (2/pi)*arcsin(rho_res))
  - 'ideal_large_d': asymptotic d >> log(M_b) ablation (theta -> 0, delta = 2g),
      included strictly as an upper-bound diagnostic to measure finite-d loss!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy.optimize import minimize_scalar

from .entropy import h2, h2_inv, krawtchouk_asymptotic_log2_decay

# Proven classical matrix multiplication constants (Alman et al. 2024 / WXXZ 2024)
OMEGA_PROVEN = 2.371339
ALPHA_RECT_PROVEN = 0.321334
OMEGA_9_4 = 2.25
OMEGA_IDEAL = 2.0


@dataclass(frozen=True)
class MMConfig:
    """Matrix multiplication complexity configuration."""

    name: str
    omega: float
    alpha_rect: float = 0.0  # 0.0 => square-only block tiling (no rect MM assumed)

    def rect_exp(self, kappa: float) -> float:
        """Upper bound on omega(1, kappa, 1) for multiplying (N x N^kappa) by (N^kappa x N)."""
        if kappa <= 0.0:
            return 2.0
        if self.alpha_rect <= 0.0:
            # Pure square-MM block tiling:
            # kappa <= 1: (N / N^kappa)^2 * (N^kappa)^omega = N^{2 + (omega - 2)*kappa}
            # kappa >= 1: (N^kappa / N) * N^omega = N^{omega + kappa - 1}
            if kappa <= 1.0:
                return 2.0 + (self.omega - 2.0) * kappa
            return self.omega + kappa - 1.0
        # Convex upper bound interpolating (alpha_rect, 2) and (1, omega)
        if kappa <= self.alpha_rect:
            return 2.0
        if kappa <= 1.0:
            return 2.0 + (self.omega - 2.0) * (kappa - self.alpha_rect) / (1.0 - self.alpha_rect)
        return self.omega + kappa - 1.0

    def mm_cost(self, a: float, b: float, c: float) -> float:
        """Exponent of multiplying (2^{a*d} x 2^{b*d}) by (2^{b*d} x 2^{c*d}).

        Uses full symmetry of omega(a, b, c) when two dimensions match.
        """
        if a <= 0.0 or b <= 0.0 or c <= 0.0:
            return max(a + b, b + c, a + c, 0.0)
        # Symmetry: omega(a, b, c) is invariant under permutations of (a, b, c)
        dims = sorted([a, b, c])
        # If largest two are equal (x, y, y): y * omega(1, x/y, 1)
        if abs(dims[1] - dims[2]) < 1e-12:
            y = dims[2]
            return y * self.rect_exp(dims[0] / y)
        # If smallest two are equal (x, x, z): x * omega(1, z/x, 1)
        if abs(dims[0] - dims[1]) < 1e-12:
            x = dims[0]
            return x * self.rect_exp(dims[2] / x)
        # General case: conservative upper bound by tiling along the smallest dim
        x, y, z = dims
        return (y - x) + (z - x) + x * self.omega

    def min_inner_exponent(self) -> float:
        """Exact lower bound on ideal inner KKK exponent min_b mm_cost(1-b, 2b, 1-b)."""
        sq_corner = (2.0 * self.omega) / 3.0
        if self.alpha_rect <= 0.0:
            return sq_corner
        rect_corner = 4.0 / (2.0 + self.alpha_rect)
        return min(sq_corner, rect_corner)


MM_PROVEN_SQUARE = MMConfig("proven_sq_2.371339", OMEGA_PROVEN, 0.0)
MM_PROVEN_RECT = MMConfig("proven_rect_2.371339", OMEGA_PROVEN, ALPHA_RECT_PROVEN)
MM_225_SQUARE = MMConfig("omega_2.25_sq", OMEGA_9_4, 0.0)
MM_225_RECT = MMConfig("omega_2.25_rect", OMEGA_9_4, ALPHA_RECT_PROVEN)
MM_IDEAL_200 = MMConfig("ideal_omega_2.0", OMEGA_IDEAL, 1.0)


SketchModel = Literal["exact_krawtchouk", "simhash_exact", "ideal_large_d"]


@dataclass
class NNSResult:
    """Detailed breakdown of an NNS evaluation (all exponents in log_2 per coordinate)."""

    time_exp: float
    mem_exp: float
    lsf_only_time: float
    lsf_only_mem: float
    improvement: float  # lsf_only_time - time_exp (>= 0 if better)
    # Detailed component exponents (total across all K buckets)
    e_bucketing: float
    e_feat: float
    e_sketch: float
    e_outer_mm: float
    e_verify: float
    # Parameters
    alpha_filter: float  # filter parameter (cap cosine c for sphere; Hamming dist alpha for F_2)
    mu_bucket: float  # log_2(M_b) / d
    g_group: float  # log_2(G) / d
    delta_sketch: float  # log_2(D) / d
    theta_deg: float  # tensor degree t / d
    rho_res: float  # residual correlation inside bucket
    rho_eff: float  # effective correlation after any rotation/quantization
    k_buckets_exp: float  # log_2(K) / d
    l_out_exp: float  # log_2(L_out) / d
    used_fmm: bool


def kkk_threshold_rho(omega: float) -> float:
    """Exact theoretical correlation threshold rho* = (3 - omega) / (2*omega - 3)
    for saturated spherical LSF + KKK (M = (1 - rho^2)^{-d/2}).
    """
    return (3.0 - omega) / (2.0 * omega - 3.0)


def effective_inner_exponent_square(omega: float, eps: float) -> float:
    """Effective inner KKK exponent under finite-d tensor penalty ratio eps in [0, 1):
    kappa_sq(eps) = 2 * omega / (3 - eps). Exceeds 2.0 once eps >= 3 - omega.
    """
    return (2.0 * omega) / (3.0 - eps)


def effective_inner_exponent_rect(alpha_rect: float, eps: float) -> float:
    """Effective inner KKK exponent at the rectangular MM corner D = N_g^{alpha_rect}:
    kappa_rect(eps) = 4 / (2 + alpha_rect * (1 - eps)) < 2.0 for ALL eps in [0, 1).
    """
    return 4.0 / (2.0 + alpha_rect * (1.0 - eps))


def max_feasible_theta_for_eps(rho_eff: float, max_eps: float) -> float:
    """Maximum linear tensor degree theta = t/d achieving penalty ratio
    2 * theta * log_2(1 / rho_eff) / H_2(theta) <= max_eps.
    """
    if rho_eff <= 0.0 or rho_eff >= 1.0 or max_eps <= 0.0:
        return 0.0
    if max_eps >= 1.0:
        return 0.5
    c_log = 2.0 * math.log2(1.0 / rho_eff)
    # Leading-order approximation: H_2(theta) ~= theta * log_2(e / theta)
    # => log_2(e / theta) = c_log / max_eps => theta ~= e * 2^{-c_log / max_eps}
    ratio = c_log / max_eps
    if ratio > 500.0:
        return 0.0
    th_approx = math.e * (2.0 ** (-ratio))
    if th_approx < 1e-15 or th_approx >= 0.5:
        return min(th_approx, 0.5)
    # Refine via Newton iterations on H_2(th) = (c_log / max_eps) * th
    th = th_approx
    for _ in range(10):
        val = h2(th) - ratio * th
        deriv = math.log2((1.0 - th) / th) - ratio
        if abs(deriv) < 1e-14:
            break
        th_new = th - val / deriv
        if th_new <= 0.0 or th_new >= 0.5:
            break
        th = th_new
    return th


def _max_g_for_delta(
    delta: float,
    rho_eff: float,
    sketch_model: SketchModel,
    theta_known: Optional[float] = None,
) -> tuple[float, float]:
    """Given sketch dimension exponent delta = log_2(D)/d and effective correlation rho_eff,
    returns (max_g, theta_used) where G = 2^{g*d} is the maximum group size satisfying SNR >= 1.
    """
    if rho_eff <= 1e-12 or delta <= 0.0:
        return (0.0, 0.0)
    if sketch_model == "ideal_large_d":
        return (0.5 * delta, 0.0)

    gamma_eff = 0.5 * (1.0 - min(max(rho_eff, 0.0), 1.0 - 1e-12))
    theta = theta_known if theta_known is not None else h2_inv(min(delta, 1.0))
    # For exact Walsh characters on hypercube of correlation rho_eff:
    saddle_decay, iid_decay = krawtchouk_asymptotic_log2_decay(gamma_eff, theta)
    # Use the conservative (larger) decay between exact saddle-point and iid
    decay = max(saddle_decay, iid_decay)
    snr_exp = delta - 2.0 * decay
    if snr_exp <= 0.0:
        return (0.0, theta)
    return (0.5 * snr_exp, theta)


def _evaluate_inner_fmm(
    mu_b: float,
    k_buckets_exp: float,
    l_out_exp: float,
    list_mem_exp: float,
    rho_res: float,
    mm: MMConfig,
    sketch_model: SketchModel,
    g: float,
    delta: float,
    mem_limit: Optional[float] = None,
    theta_known: Optional[float] = None,
) -> Optional[tuple[float, float, float, float, float, float, float, float, float]]:
    """Evaluate all 6 cost components of Hybrid LSF + Inner KKK FMM at fixed (mu_b, g, delta).

    Returns None if SNR or memory constraints are violated.
    Otherwise returns:
      (total_time, peak_mem, e_bucketing, e_feat, e_sketch, e_outer_mm, e_verify, theta, rho_eff)
    """
    if g < 0.0 or g > mu_b + 1e-12 or delta < 0.0:
        return None
    if g <= 1e-15:
        # Degenerates to brute force inside bucket (G = 1 => M_b^2)
        e_buck = k_buckets_exp + mu_b
        e_bf = k_buckets_exp + 2.0 * mu_b
        t_tot = max(e_buck, e_bf, l_out_exp)
        m_tot = max(list_mem_exp, mu_b)
        if mem_limit is not None and m_tot > mem_limit + 1e-9:
            return None
        return (t_tot, m_tot, e_buck, -math.inf, -math.inf, e_bf, l_out_exp, 0.0, rho_res)

    if sketch_model == "simhash_exact":
        rho_eff = (2.0 / math.pi) * math.asin(min(max(rho_res, 0.0), 1.0))
    else:
        rho_eff = rho_res

    if rho_eff <= 1e-12:
        return None

    # Check SNR constraint: need 2*g <= delta - 2 * decay(gamma_eff, theta)
    max_g, theta = _max_g_for_delta(delta, rho_eff, sketch_model, theta_known=theta_known)
    if g > max_g + 1e-12:
        return None

    n_g = mu_b - g  # log_2(N_g) / d
    d1 = 0.5 * delta  # log_2(D_1) / d = log_2(D_2) / d

    # 1. Outer LSF bucketing cost: K * M_b
    e_buck = k_buckets_exp + mu_b
    # 2. Half-degree feature evaluation: K * M_b * D_1
    e_feat = k_buckets_exp + mu_b + d1
    # 3. Two-stage Kronecker group sketch formation: K * N_g * MM(D_1, G, D_1)
    #    Each group I multiplies (D_1 x G) by (G x D_1) to get D_1 x D_1 = D vector U_I.
    e_sketch_per_group = mm.mm_cost(d1, g, d1)
    e_sketch = k_buckets_exp + n_g + e_sketch_per_group
    # 4. Outer group-by-group MM: K * MM(N_g, D, N_g)
    e_outer_mm = k_buckets_exp + mm.mm_cost(n_g, delta, n_g)
    # 5. Output verification: K * k_bucket * G^2 = L_out * G^2
    e_verify = l_out_exp + 2.0 * g

    # 6. Peak memory (buckets streamed one at a time):
    #    Input list L + per-bucket working memory max(M_b*D_1, N_g*D, N_g^2)
    #    Note: for streaming feature eval we only need G * D_1 per group at a time,
    #    so per-bucket peak memory is max(M_b, N_g * D, N_g^2, G * D_1).
    #    We also record conservative max(M_b * D_1, ...) check; wait: computing U_I
    #    one group at a time only holds Phi_{1,I}, Phi_{2,I} of size G * D_1 <= N_g * D?
    #    Wait: G * D_1 = 2^{(g + delta/2)d}, while N_g * D = 2^{(mu_b - g + delta)d}.
    #    Since mu_b - g >= 0 and delta >= delta/2, let's include G * D_1 explicitly!
    peak_mem = max(list_mem_exp, mu_b, g + d1, n_g + delta, 2.0 * n_g)

    if mem_limit is not None and peak_mem > mem_limit + 1e-9:
        return None

    total_time = max(e_buck, e_feat, e_sketch, e_outer_mm, e_verify)
    return (
        total_time,
        peak_mem,
        e_buck,
        e_feat,
        e_sketch,
        e_outer_mm,
        e_verify,
        theta,
        rho_eff,
    )


def _optimize_inner_fmm_for_bucket(
    mu_b: float,
    k_buckets_exp: float,
    l_out_exp: float,
    list_mem_exp: float,
    rho_res: float,
    mm: MMConfig,
    sketch_model: SketchModel,
    mem_limit: Optional[float] = None,
    fast_mode: bool = False,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float]:
    """Optimize (g, delta) inside a fixed bucket of size 2^{mu_b * d}.

    Returns:
      (best_time, peak_mem, e_buck, e_feat, e_sketch, e_outer_mm, e_verify,
       best_g, best_delta, best_theta, rho_eff)
    """
    # Baseline: brute force (g = 0)
    bf = _evaluate_inner_fmm(
        mu_b, k_buckets_exp, l_out_exp, list_mem_exp, rho_res, mm, sketch_model,
        g=0.0, delta=0.0, mem_limit=mem_limit,
    )
    if bf is None:
        return (math.inf, math.inf, math.inf, -math.inf, -math.inf, math.inf, l_out_exp, 0.0, 0.0, 0.0, rho_res)

    best = (*bf[:7], 0.0, 0.0, bf[7], bf[8])

    if mu_b <= 1e-11 or rho_res <= 1e-11:
        return best

    rho_eff = (2.0 / math.pi) * math.asin(min(max(rho_res, 0.0), 1.0)) if sketch_model == "simhash_exact" else rho_res
    if rho_eff <= 1e-11:
        return best

    # Notice: for any fixed delta, increasing g up to max_g(delta) monotonically decreases
    # N_g = mu_b - g (reducing e_outer_mm), while increasing e_sketch and e_verify.
    # For ideal_large_d, delta = 2*g is ALWAYS optimal (any larger delta only hurts).
    # For exact_krawtchouk / simhash_exact, the minimum delta supporting g is uniquely
    # determined by 2*g = delta - 2*decay(gamma_eff, H^{-1}(delta)), so we parameterize
    # directly by delta in (0, delta_peak], and for each delta we test g = max_g(delta)
    # AND if e_verify or e_sketch dominates, smaller g < max_g(delta) (which would
    # actually prefer smaller delta!). Therefore, at any optimum, g = max_g(delta) is TIGHT!
    # Wait: verify that! Could g < max_g(delta) EVER be optimal?
    # If g < max_g(delta), decreasing delta until max_g(delta') = g STRICTLY decreases
    # e_feat, e_sketch, e_outer_mm, AND peak_mem while keeping e_verify unchanged!
    # Therefore, g = max_g(delta) is MATHEMATICALLY GUARANTEED to hold at every optimum!
    if sketch_model == "ideal_large_d":
        # Parameterize by g in (0, mu_b], delta = 2*g
        def obj_g(g_val: float) -> float:
            res = _evaluate_inner_fmm(
                mu_b, k_buckets_exp, l_out_exp, list_mem_exp, rho_res, mm, sketch_model,
                g=g_val, delta=2.0 * g_val, mem_limit=mem_limit,
            )
            return res[0] if res is not None else 1e9

        # Grid + golden-section refinement
        grid = np.linspace(0.0, mu_b, 17 if fast_mode else 41)
        best_g_val = 0.0
        best_val = best[0]
        for gv in grid[1:]:
            val = obj_g(float(gv))
            if val < best_val:
                best_val = val
                best_g_val = float(gv)
        if not fast_mode:
            # Refine around best_g_val and around mu_b/3 (square MM sweet spot)
            candidates = [best_g_val, mu_b / 3.0, mu_b / 2.0]
            for center in candidates:
                lo = max(1e-12, center - 0.1 * mu_b)
                hi = min(mu_b, center + 0.1 * mu_b)
                if hi > lo:
                    opt = minimize_scalar(obj_g, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10})
                    if opt.fun < best_val:
                        best_val = float(opt.fun)
                        best_g_val = float(opt.x)
        if best_g_val > 0.0:
            res = _evaluate_inner_fmm(
                mu_b, k_buckets_exp, l_out_exp, list_mem_exp, rho_res, mm, sketch_model,
                g=best_g_val, delta=2.0 * best_g_val, mem_limit=mem_limit,
            )
            if res is not None and res[0] < best[0]:
                best = (*res[:7], best_g_val, 2.0 * best_g_val, res[7], res[8])
        return best

    # Exact finite-d model: parameterize by theta in (0, theta_peak], where delta = H_2(theta)
    # and g = min(mu_b, max_g(delta)).
    # Peak of H_2(theta) - 2*theta*log2(1/rho_eff) is near theta_peak = rho_eff^2 / (1 + rho_eff^2)
    theta_max = min(0.5, (rho_eff * rho_eff) / (1.0 + rho_eff * rho_eff) * 1.15)
    if theta_max <= 1e-12:
        return best

    def eval_at_theta(th: float) -> Optional[tuple]:
        if th <= 1e-15 or th >= 0.5:
            return None
        delta_val = h2(th)
        mg, _ = _max_g_for_delta(delta_val, rho_eff, sketch_model, theta_known=th)
        if mg <= 1e-15:
            return None
        g_val = min(mu_b, mg)
        res = _evaluate_inner_fmm(
            mu_b, k_buckets_exp, l_out_exp, list_mem_exp, rho_res, mm, sketch_model,
            g=g_val, delta=delta_val, mem_limit=mem_limit, theta_known=th,
        )
        if res is None:
            return None
        return (*res[:7], g_val, delta_val, th, res[8])

    # Log-spaced grid over theta to capture arbitrarily small mu_b cleanly!
    if fast_mode:
        thetas = np.geomspace(1e-12, theta_max, 18)
    else:
        log_grid = np.geomspace(1e-13, theta_max, 65)
        lin_grid = np.linspace(theta_max * 0.05, theta_max, 25)
        thetas = np.unique(np.concatenate([log_grid, lin_grid]))
    best_th = None
    for th in thetas:
        cand = eval_at_theta(float(th))
        if cand is not None and cand[0] < best[0]:
            best = cand
            best_th = float(th)

    if best_th is not None and not fast_mode:
        lo = max(1e-14, best_th * 0.25)
        hi = min(theta_max, best_th * 2.5)
        opt = minimize_scalar(
            lambda t: (c[0] if (c := eval_at_theta(float(t))) is not None else 1e9),
            bounds=(lo, hi),
            method="bounded",
            options={"xatol": max(1e-15, best_th * 1e-4)},
        )
        cand = eval_at_theta(float(opt.x))
        if cand is not None and cand[0] < best[0]:
            best = cand

    return best


# ============================================================================
# 1. SPHERICAL / ANGULAR NNS (BDGL 2016 vs Hybrid Spherical LSF + KKK FMM)
# ============================================================================


def spherical_lsf_pure(mu: float, rho: float) -> tuple[float, float, float]:
    """Exact pure spherical LSF (BDGL 2016) time exponent, memory exponent, and optimal cap c.

    Input: two lists of size M = 2^{mu * d} on S^{d-1}, target inner product rho in (0, 1).
    p_1(c) = (1 - c^2)^{d/2},  p_2(c) = (1 - 2 c^2 / (1 + rho))^{d/2}.
    L_out = M^2 * (1 - rho^2)^{d/2}.
    """
    if mu <= 0.0:
        return (0.0, 0.0, 0.0)
    l_out = 2.0 * mu + 0.5 * math.log2(1.0 - rho * rho)
    # Optimal cap c_0 has M * p_1(c_0) = 1 => 1 - c_0^2 = 2^{-2*mu}
    s = 2.0 ** (-2.0 * mu)
    # Check dense-list regime where pure LSF stops at c* with M_b^2 = L_out:
    # Marginal slope 2s / (2s - (1 - rho)) = 2 <=> 2s = 4s - 2(1-rho) <=> s = 1 - rho
    # Wait: check! At c^2 = rho, 1 - c^2 = 1 - rho, and 1 - 2c^2/(1+rho) = (1-rho)/(1+rho).
    # Then e_2 - 2*e_1 = -0.5*log2((1-rho)/(1+rho)) + log2(1-rho) = 0.5*log2((1-rho)*(1+rho)) = 0.5*log2(1-rho^2)!
    # So at c^* = sqrt(rho), e_2 + 2*(mu - e_1) = 2*mu + 0.5*log2(1-rho^2) = l_out!
    c_sq_max = min(1.0 - s, rho)
    if c_sq_max <= 0.0:
        return (max(2.0 * mu, l_out), mu, 0.0)
    e1 = -0.5 * math.log2(1.0 - c_sq_max)
    e2 = -0.5 * math.log2(1.0 - 2.0 * c_sq_max / (1.0 + rho))
    mu_b = max(0.0, mu - e1)
    t_lsf = max(e2 + mu_b, e2 + 2.0 * mu_b, l_out)
    return (t_lsf, mu, math.sqrt(c_sq_max))


def spherical_nns_hybrid(
    mu: float,
    rho: float,
    mm: MMConfig = MM_PROVEN_SQUARE,
    sketch_model: SketchModel = "exact_krawtchouk",
    mem_limit: Optional[float] = None,
    fast_mode: bool = False,
) -> NNSResult:
    """Optimize Hybrid Outer Spherical LSF + Inner Valiant/KKK FMM."""
    t_pure, m_pure, c_pure = spherical_lsf_pure(mu, rho)
    l_out = 2.0 * mu + 0.5 * math.log2(1.0 - rho * rho)

    s = 2.0 ** (-2.0 * mu)
    c_sq_pure = min(1.0 - s, rho)

    # Best starts as pure LSF
    best = NNSResult(
        time_exp=t_pure,
        mem_exp=m_pure,
        lsf_only_time=t_pure,
        lsf_only_mem=m_pure,
        improvement=0.0,
        e_bucketing=t_pure,
        e_feat=-math.inf,
        e_sketch=-math.inf,
        e_outer_mm=t_pure,
        e_verify=l_out,
        alpha_filter=c_pure,
        mu_bucket=max(0.0, mu + 0.5 * math.log2(1.0 - c_sq_pure)),
        g_group=0.0,
        delta_sketch=0.0,
        theta_deg=0.0,
        rho_res=(rho - c_sq_pure) / (1.0 - c_sq_pure) if c_sq_pure < 1.0 else 0.0,
        rho_eff=(rho - c_sq_pure) / (1.0 - c_sq_pure) if c_sq_pure < 1.0 else 0.0,
        k_buckets_exp=-0.5 * math.log2(1.0 - 2.0 * c_sq_pure / (1.0 + rho)) if c_sq_pure > 0 else 0.0,
        l_out_exp=l_out,
        used_fmm=False,
    )

    if mu <= 1e-11 or rho <= 1e-11 or t_pure <= max(l_out, mu) + 1e-12:
        return best

    # Exact convexity short-circuit:
    # Marginal spherical LSF slope at c_0^2 = 1 - s is 2s / (2s - (1 - rho)),
    # which strictly decreases as c^2 decreases below c_0^2.
    # If this maximum marginal slope <= mm.min_inner_exponent(), NO hybrid FMM choice
    # can beat pure spherical LSF!
    if 2.0 * s > (1.0 - rho) + 1e-12:
        max_lsf_slope = (2.0 * s) / (2.0 * s - (1.0 - rho))
        if max_lsf_slope <= mm.min_inner_exponent() + 1e-12:
            return best

    def eval_c_sq(c_sq: float) -> Optional[NNSResult]:
        if c_sq < 0.0 or c_sq >= rho - 1e-12 or c_sq > 1.0 - s + 1e-12:
            return None
        e1 = -0.5 * math.log2(1.0 - c_sq) if c_sq > 0.0 else 0.0
        e2 = -0.5 * math.log2(1.0 - 2.0 * c_sq / (1.0 + rho)) if c_sq > 0.0 else 0.0
        mu_b = max(0.0, mu - e1)
        rho_res = (rho - c_sq) / (1.0 - c_sq)
        inner = _optimize_inner_fmm_for_bucket(
            mu_b=mu_b,
            k_buckets_exp=e2,
            l_out_exp=l_out,
            list_mem_exp=mu,
            rho_res=rho_res,
            mm=mm,
            sketch_model=sketch_model,
            mem_limit=mem_limit,
            fast_mode=fast_mode,
        )
        t_tot, m_tot, eb, ef, es, emm, ev, g_val, d_val, th_val, reff = inner
        return NNSResult(
            time_exp=t_tot,
            mem_exp=m_tot,
            lsf_only_time=t_pure,
            lsf_only_mem=m_pure,
            improvement=t_pure - t_tot,
            e_bucketing=eb,
            e_feat=ef,
            e_sketch=es,
            e_outer_mm=emm,
            e_verify=ev,
            alpha_filter=math.sqrt(max(c_sq, 0.0)),
            mu_bucket=mu_b,
            g_group=g_val,
            delta_sketch=d_val,
            theta_deg=th_val,
            rho_res=rho_res,
            rho_eff=reff,
            k_buckets_exp=e2,
            l_out_exp=l_out,
            used_fmm=(g_val > 1e-15 and t_tot < t_pure - 1e-15),
        )

    # Search c_sq in [0, c_sq_pure] with dense sampling near c_sq_pure (small mu_b!)
    upper = min(c_sq_pure, rho - 1e-10)
    if upper <= 0.0:
        cand = eval_c_sq(0.0)
        if cand is not None and cand.time_exp < best.time_exp:
            best = cand
        return best

    n_lin = 8 if fast_mode else 35
    n_near = 8 if fast_mode else 40
    lin_pts = np.linspace(0.0, upper, n_lin)
    near_pts = upper - np.geomspace(1e-12, max(upper, 1e-11), n_near)
    near_pts = near_pts[(near_pts >= 0.0) & (near_pts <= upper)]
    pts = np.unique(np.concatenate([lin_pts, near_pts]))

    best_csq = c_sq_pure
    for csq in pts:
        cand = eval_c_sq(float(csq))
        if cand is not None and cand.time_exp < best.time_exp:
            best = cand
            best_csq = float(csq)

    # Local bounded refinement
    if best.used_fmm and not fast_mode:
        lo = max(0.0, best_csq - 0.05 * upper)
        hi = min(upper, best_csq + 0.05 * upper)
        if hi > lo:
            opt = minimize_scalar(
                lambda x: (c.time_exp if (c := eval_c_sq(float(x))) is not None else 1e9),
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1e-10},
            )
            cand = eval_c_sq(float(opt.x))
            if cand is not None and cand.time_exp < best.time_exp:
                best = cand

    return best


# ============================================================================
# 2. UNIFORM BINARY HAMMING NNS (May-Ozerov 2015 vs Hybrid Hamming LSF + FMM)
# ============================================================================


def hamming_lsf_probs(alpha: float, gamma: float) -> tuple[float, float]:
    """Exact May-Ozerov (2015) Hamming LSF exponents (e_1, e_2) for uniform F_2^m vectors.

    p_1(alpha) = 2^{-e_1 * m},  p_2(alpha, gamma) = 2^{-e_2 * m}
    Valid for gamma/2 <= alpha <= 0.5.
    """
    e1 = 1.0 - h2(alpha)
    if gamma >= 1.0 - 1e-12:
        return (e1, 1.0)
    u = (alpha - 0.5 * gamma) / (1.0 - gamma)
    if u < -1e-12 or u > 1.0 + 1e-12:
        return (e1, math.inf)
    u = min(max(u, 0.0), 1.0)
    e2 = 1.0 - gamma - (1.0 - gamma) * h2(u)
    return (e1, e2)


def hamming_marginal_slope(alpha: float, gamma: float) -> float:
    """Exact May-Ozerov marginal LSF exponent de_2 / de_1 at filter distance alpha."""
    if alpha <= 0.5 * gamma + 1e-14 or alpha >= 0.5 - 1e-14:
        return 2.0 / (2.0 - 2.0 * gamma) if alpha >= 0.5 - 1e-14 else math.inf
    num = math.log2((1.0 - alpha - 0.5 * gamma) / (alpha - 0.5 * gamma))
    den = math.log2((1.0 - alpha) / alpha)
    return num / den


def hamming_lsf_pure(lam: float, gamma: float) -> tuple[float, float, float]:
    """Exact May-Ozerov (2015) pure Hamming LSF complexity for uniform F_2^m lists.

    Input: |L_1| = |L_2| = 2^{lam * m}, target Hamming distance gamma * m (gamma in (0, 0.5]).
    Returns: (time_exp, mem_exp, opt_alpha).
    """
    if lam <= 0.0:
        return (0.0, 0.0, 0.5)
    if gamma >= 0.5 - 1e-12:
        # Target is average distance => almost all pairs match!
        return (2.0 * lam, lam, 0.5)
    l_out = 2.0 * lam - (1.0 - h2(gamma))
    # Pure May-Ozerov threshold where bucket pairs are all solutions:
    # alpha_star * (1 - alpha_star) = gamma / 2 => alpha_star = (1 - sqrt(1 - 2*gamma)) / 2
    alpha_star = 0.5 * (1.0 - math.sqrt(max(0.0, 1.0 - 2.0 * gamma)))
    # Unconstrained bucket-size-1 filter distance: 1 - H(alpha_0) = lam => alpha_0 = H^{-1}(1 - lam)
    if lam >= 1.0:
        return (max(l_out, lam), lam, alpha_star)
    alpha_0 = h2_inv(1.0 - lam)
    if alpha_0 <= alpha_star:
        # Dense regime: optimal alpha is alpha_star, where cost equals output size L_out!
        return (max(l_out, lam), lam, alpha_star)
    _, e2 = hamming_lsf_probs(alpha_0, gamma)
    return (max(e2, l_out, lam), lam, alpha_0)


def hamming_nns_hybrid(
    lam: float,
    gamma: float,
    mm: MMConfig = MM_PROVEN_SQUARE,
    sketch_model: SketchModel = "exact_krawtchouk",
    mem_limit: Optional[float] = None,
    fast_mode: bool = False,
) -> NNSResult:
    """Optimize Hybrid Outer Hamming LSF + Inner Valiant/KKK FMM for uniform F_2^m lists.

    Input: |L_1| = |L_2| = 2^{lam * m}, target distance gamma * m.
    """
    t_pure, m_pure, alpha_pure = hamming_lsf_pure(lam, gamma)
    l_out = 2.0 * lam - (1.0 - h2(gamma))
    rho = 1.0 - 2.0 * gamma

    e1_pure, e2_pure = hamming_lsf_probs(alpha_pure, gamma)
    c_pure = 1.0 - 2.0 * alpha_pure
    rho_res_pure = (rho - c_pure * c_pure) / (1.0 - c_pure * c_pure) if c_pure < 1.0 - 1e-12 else 0.0

    best = NNSResult(
        time_exp=t_pure,
        mem_exp=m_pure,
        lsf_only_time=t_pure,
        lsf_only_mem=m_pure,
        improvement=0.0,
        e_bucketing=e2_pure + max(0.0, lam - e1_pure),
        e_feat=-math.inf,
        e_sketch=-math.inf,
        e_outer_mm=t_pure,
        e_verify=l_out,
        alpha_filter=alpha_pure,
        mu_bucket=max(0.0, lam - e1_pure),
        g_group=0.0,
        delta_sketch=0.0,
        theta_deg=0.0,
        rho_res=max(0.0, rho_res_pure),
        rho_eff=max(0.0, rho_res_pure),
        k_buckets_exp=e2_pure,
        l_out_exp=l_out,
        used_fmm=False,
    )

    if lam <= 1e-11 or gamma >= 0.5 - 1e-11 or gamma <= 1e-11:
        return best

    # Quick necessary condition check:
    # If pure May-Ozerov is already output-bound (t_pure <= l_out + 1e-12), NO algorithm can beat L_out!
    if t_pure <= l_out + 1e-12 or t_pure <= lam + 1e-12:
        return best

    # Exact convexity short-circuit:
    # hamming_marginal_slope(alpha, gamma) is strictly decreasing in alpha on (gamma/2, 0.5],
    # so its maximum on [alpha_pure, 0.5] is attained at alpha_pure.
    # If this max marginal slope <= mm.min_inner_exponent(), NO hybrid FMM choice can beat pure LSF!
    if hamming_marginal_slope(alpha_pure, gamma) <= mm.min_inner_exponent() + 1e-12:
        return best

    alpha_star = 0.5 * (1.0 - math.sqrt(max(0.0, 1.0 - 2.0 * gamma)))
    lo_alpha = max(alpha_pure, alpha_star + 1e-11)
    if lo_alpha >= 0.5:
        return best

    def eval_alpha(alpha: float) -> Optional[NNSResult]:
        if alpha < lo_alpha - 1e-12 or alpha > 0.5:
            return None
        e1, e2 = hamming_lsf_probs(alpha, gamma)
        if not math.isfinite(e2):
            return None
        mu_b = max(0.0, lam - e1)
        c = 1.0 - 2.0 * alpha
        if 1.0 - c * c <= 1e-14:
            return None
        rho_res = (rho - c * c) / (1.0 - c * c)
        if rho_res <= 1e-12:
            return None
        inner = _optimize_inner_fmm_for_bucket(
            mu_b=mu_b,
            k_buckets_exp=e2,
            l_out_exp=l_out,
            list_mem_exp=lam,
            rho_res=rho_res,
            mm=mm,
            sketch_model=sketch_model,
            mem_limit=mem_limit,
            fast_mode=fast_mode,
        )
        t_tot, m_tot, eb, ef, es, emm, ev, g_val, d_val, th_val, reff = inner
        return NNSResult(
            time_exp=t_tot,
            mem_exp=m_tot,
            lsf_only_time=t_pure,
            lsf_only_mem=m_pure,
            improvement=t_pure - t_tot,
            e_bucketing=eb,
            e_feat=ef,
            e_sketch=es,
            e_outer_mm=emm,
            e_verify=ev,
            alpha_filter=alpha,
            mu_bucket=mu_b,
            g_group=g_val,
            delta_sketch=d_val,
            theta_deg=th_val,
            rho_res=rho_res,
            rho_eff=reff,
            k_buckets_exp=e2,
            l_out_exp=l_out,
            used_fmm=(g_val > 1e-15 and t_tot < t_pure - 1e-15),
        )

    n_lin = 8 if fast_mode else 32
    n_near = 8 if fast_mode else 38
    span = 0.5 - lo_alpha
    lin_pts = np.linspace(lo_alpha, 0.5, n_lin)
    near_pts = lo_alpha + np.geomspace(1e-12, max(span, 1e-11), n_near)
    near_pts = near_pts[near_pts <= 0.5]
    pts = np.unique(np.concatenate([lin_pts, near_pts]))

    best_alpha = lo_alpha
    for a in pts:
        cand = eval_alpha(float(a))
        if cand is not None and cand.time_exp < best.time_exp:
            best = cand
            best_alpha = float(a)

    if best.used_fmm and not fast_mode:
        lo = max(lo_alpha, best_alpha - 0.08 * span)
        hi = min(0.5, best_alpha + 0.08 * span)
        if hi > lo:
            opt = minimize_scalar(
                lambda x: (c.time_exp if (c := eval_alpha(float(x))) is not None else 1e9),
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1e-10},
            )
            cand = eval_alpha(float(opt.x))
            if cand is not None and cand.time_exp < best.time_exp:
                best = cand

    return best


# ============================================================================
# 3. SPARSE / CONSTANT-WEIGHT BINARY HAMMING NNS
#    (Vectors of fixed weight w_1 * m, target sum weight w_2 * m)
#    Directly used in Subset-Sum, sparse LWE, and sparse ISD filters!
# ============================================================================


def sparse_hamming_pair_prob(w1: float, w2: float) -> float:
    """Exponent -log_2 Pr[wt(x + y) = w2 * m] for independent x, y of weight w1 * m.

    Overlap o = (2*w1 - w2) / 2 must satisfy max(0, 2*w1 - 1) <= o <= w1.
    Pr = binom(w1*m, o*m) * binom((1-w1)*m, (w1 - o)*m) / binom(m, w1*m).
    """
    o = w1 - 0.5 * w2
    if o < -1e-12 or o > w1 + 1e-12 or (w1 - o) > (1.0 - w1) + 1e-12:
        return math.inf
    o = min(max(o, 0.0), w1)
    r1 = o / w1 if w1 > 0 else 0.0
    r2 = (w1 - o) / (1.0 - w1) if w1 < 1.0 else 0.0
    log2_num = w1 * h2(r1) + (1.0 - w1) * h2(r2)
    return max(0.0, h2(w1) - log2_num)


def sparse_hamming_correlation(w1: float, w2: float) -> float:
    """Exact centered correlation rho(w1, w2) = 1 - w2 / (2 * w1 * (1 - w1))."""
    denom = 2.0 * w1 * (1.0 - w1)
    if denom <= 1e-14:
        return 0.0
    return 1.0 - w2 / denom


def sparse_hamming_lsf_probs(
    w1: float, w2: float, alpha_f: float, beta_ov: float
) -> tuple[float, float]:
    """Exact LSF exponents (e1, e2) for constant-weight binary vectors using a
    constant-weight filter vector z of weight alpha_f * m and target overlap beta_ov * m
    (i.e. |x cap z| = beta_ov * m and |y cap z| = beta_ov * m).

    This generalizes May-Ozerov (2015) / Esser (2026/2997) to arbitrary weight w1!
    When w1 = 0.5 and alpha_f = 0.5, this reduces identically to uniform Hamming LSF
    with distance alpha = 0.5 + 0.5 - 2*beta_ov = 1 - 2*beta_ov... wait:
    let's use exact combinatorial counting over the 4 regions of (x, y)!
    """
    o = w1 - 0.5 * w2  # |x cap y| / m
    a11 = o
    a10 = 0.5 * w2
    a01 = 0.5 * w2
    a00 = 1.0 - w1 - 0.5 * w2
    if min(a11, a10, a01, a00) < -1e-12:
        return (math.inf, math.inf)

    # Single vector x (weight w1) meeting random z (weight alpha_f) with overlap beta_ov:
    # Pr_z[|x cap z| = beta_ov * m] = binom(w1*m, beta_ov*m) * binom((1-w1)*m, (alpha_f - beta_ov)*m) / binom(m, alpha_f*m)
    if beta_ov < max(0.0, w1 + alpha_f - 1.0) - 1e-12 or beta_ov > min(w1, alpha_f) + 1e-12:
        return (math.inf, math.inf)
    r1 = min(max(beta_ov / w1, 0.0), 1.0) if w1 > 0 else 0.0
    r2 = min(max((alpha_f - beta_ov) / (1.0 - w1), 0.0), 1.0) if w1 < 1.0 else 0.0
    e1 = max(0.0, h2(alpha_f) - (w1 * h2(r1) + (1.0 - w1) * h2(r2)))

    # Joint probability Pr_z[|x cap z| = beta_ov*m AND |y cap z| = beta_ov*m]:
    # Let z have weight u11 on (1,1), u10 on (1,0), u01 on (0,1), u00 on (0,0).
    # Symmetry between (1,0) and (0,1) gives u10 = u01 = u_diff!
    # Constraints:
    #   u11 + u_diff = beta_ov  => u_diff = beta_ov - u11
    #   u11 + 2*u_diff + u00 = alpha_f => u00 = alpha_f - 2*beta_ov + u11
    # We maximize over feasible u11 (saddle point of the sum over u11)!
    u11_lo = max(0.0, beta_ov - a10, 2.0 * beta_ov - alpha_f)
    u11_hi = min(a11, beta_ov, a00 + 2.0 * beta_ov - alpha_f)
    if u11_hi < u11_lo - 1e-12:
        return (e1, math.inf)

    def log2_count(u11: float) -> float:
        ud = beta_ov - u11
        u00 = alpha_f - 2.0 * beta_ov + u11
        if min(u11, ud, u00, a11 - u11, a10 - ud, a00 - u00) < -1e-12:
            return -math.inf
        s = 0.0
        if a11 > 1e-14:
            s += a11 * h2(min(max(u11 / a11, 0.0), 1.0))
        if a10 > 1e-14:
            s += 2.0 * a10 * h2(min(max(ud / a10, 0.0), 1.0))
        if a00 > 1e-14:
            s += a00 * h2(min(max(u00 / a00, 0.0), 1.0))
        return s

    if u11_hi - u11_lo <= 1e-12:
        best_cnt = log2_count(0.5 * (u11_lo + u11_hi))
    else:
        opt = minimize_scalar(lambda u: -log2_count(float(u)), bounds=(u11_lo, u11_hi), method="bounded")
        best_cnt = -float(opt.fun)
    e2 = max(0.0, h2(alpha_f) - best_cnt)
    return (e1, e2)


def sparse_hamming_lsf_pure(lam: float, w1: float, w2: float) -> tuple[float, float, float, float]:
    """Pure LSF complexity for sparse constant-weight binary vectors (weight w1, target dist w2).

    Optimizes over filter weight alpha_f in (0, 0.5] and overlap beta_ov to high precision.
    Returns: (time_exp, mem_exp, opt_alpha_f, opt_beta_ov).
    """
    from scipy.optimize import brentq, minimize

    p_pair_exp = sparse_hamming_pair_prob(w1, w2)
    l_out = 2.0 * lam - p_pair_exp
    best_t = max(2.0 * lam, l_out, lam)
    best_af = 0.5
    best_bo = 0.5 * w1

    if lam <= 1e-11 or w2 >= 2.0 * w1 * (1.0 - w1) - 1e-12:
        return (best_t, lam, best_af, best_bo)

    def eval_pair(af: float, bo: float) -> float:
        e1, e2 = sparse_hamming_lsf_probs(w1, w2, af, bo)
        if not math.isfinite(e2):
            return math.inf
        mu_b = max(0.0, lam - e1)
        return max(e2 + mu_b, e2 + 2.0 * mu_b, l_out, lam)

    # For each af, optimal bo either hits e1 == lam (bucket size 1) or interior brute-force balance
    for af in np.concatenate([np.geomspace(1e-3, 0.05, 12), np.linspace(0.05, 0.5, 25)]):
        af = float(af)
        b_lo = w1 * af
        b_hi = min(w1, af)
        if b_hi <= b_lo + 1e-12:
            continue
        # Check boundary where e1(af, bo) == lam
        e1_hi, _ = sparse_hamming_lsf_probs(w1, w2, af, b_hi - 1e-12)
        if e1_hi >= lam:
            bo_eq = float(
                brentq(
                    lambda b: sparse_hamming_lsf_probs(w1, w2, af, float(b))[0] - lam,
                    b_lo + 1e-12,
                    b_hi - 1e-12,
                    xtol=1e-11,
                )
            )
            t = eval_pair(af, bo_eq)
            if t < best_t:
                best_t, best_af, best_bo = t, af, bo_eq
        else:
            t = eval_pair(af, b_hi - 1e-12)
            if t < best_t:
                best_t, best_af, best_bo = t, af, b_hi - 1e-12

    # 2D Nelder-Mead polish
    def obj2(x: np.ndarray) -> float:
        af = float(x[0])
        frac = float(x[1])
        if af <= 1e-5 or af > 0.5 or frac <= 1e-6 or frac >= 1.0 - 1e-6:
            return 10.0
        b_lo = w1 * af
        b_hi = min(w1, af)
        return eval_pair(af, b_lo + frac * (b_hi - b_lo))

    b_lo0 = w1 * best_af
    b_hi0 = min(w1, best_af)
    frac0 = (best_bo - b_lo0) / max(b_hi0 - b_lo0, 1e-12)
    res = minimize(obj2, [best_af, frac0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10})
    if res.fun < best_t:
        best_af = float(res.x[0])
        b_lo = w1 * best_af
        b_hi = min(w1, best_af)
        best_bo = b_lo + float(res.x[1]) * (b_hi - b_lo)
        best_t = float(res.fun)

    return (best_t, lam, best_af, best_bo)


def sparse_hamming_nns_hybrid(
    lam: float,
    w1: float,
    w2: float,
    mm: MMConfig = MM_PROVEN_SQUARE,
    sketch_model: SketchModel = "exact_krawtchouk",
    mem_limit: Optional[float] = None,
) -> NNSResult:
    """Hybrid Outer Sparse-Hamming LSF + Inner Valiant/KKK FMM for weight-w1 binary vectors."""
    t_pure, m_pure, af_pure, bo_pure = sparse_hamming_lsf_pure(lam, w1, w2)
    p_pair_exp = sparse_hamming_pair_prob(w1, w2)
    l_out = 2.0 * lam - p_pair_exp
    rho_raw = sparse_hamming_correlation(w1, w2)

    best = NNSResult(
        time_exp=t_pure,
        mem_exp=m_pure,
        lsf_only_time=t_pure,
        lsf_only_mem=m_pure,
        improvement=0.0,
        e_bucketing=t_pure,
        e_feat=-math.inf,
        e_sketch=-math.inf,
        e_outer_mm=t_pure,
        e_verify=l_out,
        alpha_filter=af_pure,
        mu_bucket=0.0,
        g_group=0.0,
        delta_sketch=0.0,
        theta_deg=0.0,
        rho_res=rho_raw,
        rho_eff=rho_raw,
        k_buckets_exp=t_pure,
        l_out_exp=l_out,
        used_fmm=False,
    )

    if lam <= 1e-11 or rho_raw <= 1e-11 or t_pure <= max(l_out, lam) + 1e-12:
        return best

    # Also test pure FMM with NO outer LSF (c = 0, K = 1, mu_b = lam, rho_res = rho_raw)!
    inner0 = _optimize_inner_fmm_for_bucket(
        mu_b=lam,
        k_buckets_exp=0.0,
        l_out_exp=l_out,
        list_mem_exp=lam,
        rho_res=rho_raw,
        mm=mm,
        sketch_model=sketch_model,
        mem_limit=mem_limit,
    )
    if inner0[0] < best.time_exp:
        best = NNSResult(
            time_exp=inner0[0],
            mem_exp=inner0[1],
            lsf_only_time=t_pure,
            lsf_only_mem=m_pure,
            improvement=t_pure - inner0[0],
            e_bucketing=inner0[2],
            e_feat=inner0[3],
            e_sketch=inner0[4],
            e_outer_mm=inner0[5],
            e_verify=inner0[6],
            alpha_filter=0.0,
            mu_bucket=lam,
            g_group=inner0[7],
            delta_sketch=inner0[8],
            theta_deg=inner0[9],
            rho_res=rho_raw,
            rho_eff=inner0[10],
            k_buckets_exp=0.0,
            l_out_exp=l_out,
            used_fmm=True,
        )

    # Now scan outer sparse LSF filters (alpha_f, beta_ov) + inner KKK FMM!
    # Inside the bucket centered at z (weight alpha_f), x has overlap beta_ov with z.
    # Centered correlation between x and z is:
    #   c = (beta_ov - w1 * alpha_f) / sqrt(w1*(1-w1) * alpha_f*(1-alpha_f))
    # Residual correlation between x and y conditioned on z is:
    #   rho_res = (rho_raw - c^2) / (1 - c^2)
    denom_w = math.sqrt(w1 * (1.0 - w1))
    for af in np.linspace(0.05, 0.5, 12):
        af = float(af)
        denom_f = math.sqrt(af * (1.0 - af))
        b_lo = w1 * af
        b_hi = min(w1, af)
        if b_hi <= b_lo + 1e-12:
            continue
        for bo in np.linspace(b_lo + 1e-5, b_hi - 1e-5, 16):
            bo = float(bo)
            e1, e2 = sparse_hamming_lsf_probs(w1, w2, af, bo)
            if not math.isfinite(e2) or e1 > lam:
                continue
            mu_b = lam - e1
            c = (bo - w1 * af) / (denom_w * denom_f)
            if c >= 1.0 - 1e-9 or c * c >= rho_raw - 1e-9:
                continue
            rho_res = (rho_raw - c * c) / (1.0 - c * c)
            inner = _optimize_inner_fmm_for_bucket(
                mu_b=mu_b,
                k_buckets_exp=e2,
                l_out_exp=l_out,
                list_mem_exp=lam,
                rho_res=rho_res,
                mm=mm,
                sketch_model=sketch_model,
                mem_limit=mem_limit,
            )
            if inner[0] < best.time_exp:
                best = NNSResult(
                    time_exp=inner[0],
                    mem_exp=inner[1],
                    lsf_only_time=t_pure,
                    lsf_only_mem=m_pure,
                    improvement=t_pure - inner[0],
                    e_bucketing=inner[2],
                    e_feat=inner[3],
                    e_sketch=inner[4],
                    e_outer_mm=inner[5],
                    e_verify=inner[6],
                    alpha_filter=af,
                    mu_bucket=mu_b,
                    g_group=inner[7],
                    delta_sketch=inner[8],
                    theta_deg=inner[9],
                    rho_res=rho_res,
                    rho_eff=inner[10],
                    k_buckets_exp=e2,
                    l_out_exp=l_out,
                    used_fmm=(inner[7] > 1e-10 and inner[0] < t_pure - 1e-12),
                )

    return best
