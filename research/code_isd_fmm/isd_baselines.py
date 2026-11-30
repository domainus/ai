"""Exact asymptotic baselines for Code-Based Information Set Decoding (ISD) over F_2.

Reproduces published SOTA baselines to >= 4 decimal places across:
  - Half-Distance (HD) decoding: w = delta_GV(R) / 2  (unique decoding radius)
  - Full-Distance (FD) decoding: w = delta_GV(R)      (Gilbert-Varshamov bound)
  - Arbitrary (R, w) regimes (LPN / high-error / low-rate / McEliece low-weight)
  - Optional peak memory constraints M <= 2^{mem_limit * n}

Algorithms implemented:
  1. Prange (1962)
  2. Stern (1989) & Dumer (1991)
  3. MMT (May-Meurer-Thomae 2011)
  4. BJMM (Becker-Joux-May-Meurer 2012, depth 2 and depth 3)
  5. May-Ozerov (2015) (BJMM depth-3 + root Hamming NNS)
  6. Both-May (WCC 2017 / PQCrypto 2018) / Esser-Bellini (2022) (multi-level NNS ISD)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import differential_evolution, minimize

from .entropy import gv_distance, h2, log2_binom_asymp
from .nns_models import hamming_lsf_pure

# Pluggable uniform Hamming NNS cost oracle: (lam, gamma) -> (time_per_bit, mem_per_bit)
HammingNNSOracle = Callable[[float, float], tuple[float, float]]


def pure_mo_oracle(lam: float, gamma: float) -> tuple[float, float]:
    """Pure May-Ozerov (2015) Hamming LSF oracle."""
    t, m, _ = hamming_lsf_pure(lam, gamma)
    return (t, m)


@dataclass
class ISDResult:
    """Result of optimizing an ISD algorithm at a given (rate, weight)."""

    algorithm: str
    rate: float
    weight: float
    time_exp: float
    mem_exp: float
    params: dict[str, float] = field(default_factory=dict)
    nns_queries: list[dict[str, float]] = field(default_factory=list)


def _rep_exp(length: float, w_out: float, w_in: float) -> float:
    """log_2 number of pairs (x, y) of weight w_in summing to fixed weight w_out on `length` bits."""
    eps = w_in - 0.5 * w_out
    if eps < -1e-12 or w_out + eps > length + 1e-12 or w_out < -1e-12 or length < 0.0:
        return -math.inf
    return w_out + log2_binom_asymp(length - w_out, max(0.0, eps))


# ============================================================================
# 1. PRANGE (1962)
# ============================================================================


def prange(rate: float, weight: float) -> ISDResult:
    """Prange (1962) exact asymptotic exponent."""
    r = 1.0 - rate
    if weight > r + 1e-12:
        return ISDResult("Prange", rate, weight, math.inf, 0.0)
    t = log2_binom_asymp(1.0, weight) - log2_binom_asymp(r, weight)
    return ISDResult("Prange", rate, weight, max(0.0, t), 0.0, {"R": rate, "w": weight})


# ============================================================================
# 2. STERN (1989) & DUMER (1991)
# ============================================================================


def stern(rate: float, weight: float, mem_limit: Optional[float] = None) -> ISDResult:
    """Stern (1989): weight p/2 on each half of k, weight 0 on l bits, weight w-p on 1-R-l."""
    r = 1.0 - rate

    def eval_pt(p: float, ell: float) -> tuple[float, float]:
        rem = r - ell
        if p < 0.0 or ell < 0.0 or rem < 0.0 or p > min(weight, rate) or (weight - p) > rem:
            return (math.inf, math.inf)
        log_prob = (
            2.0 * log2_binom_asymp(0.5 * rate, 0.5 * p)
            + log2_binom_asymp(rem, weight - p)
            - log2_binom_asymp(1.0, weight)
        )
        L = log2_binom_asymp(0.5 * rate, 0.5 * p)
        if mem_limit is not None and L > mem_limit + 1e-9:
            return (math.inf, L)
        return (-log_prob + max(L, 2.0 * L - ell), L)

    res = differential_evolution(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]))[0]),
        [(0.0, min(weight, rate)), (0.0, r)],
        seed=1,
        tol=1e-9,
        maxiter=300,
    )
    res2 = minimize(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]))[0]),
        res.x,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 800},
    )
    p, ell = (res2.x if res2.fun < res.fun else res.x)
    t, m = eval_pt(float(p), float(ell))
    return ISDResult("Stern", rate, weight, t, m, {"p": float(p), "ell": float(ell)})


def dumer(rate: float, weight: float, mem_limit: Optional[float] = None) -> ISDResult:
    """Dumer (1991): weight p/2 on each half of k+l, weight w-p on 1-R-l."""
    r = 1.0 - rate

    def eval_pt(p: float, ell: float) -> tuple[float, float]:
        m0 = rate + ell
        rem = r - ell
        if p < 0.0 or ell < 0.0 or rem < 0.0 or p > min(weight, m0) or (weight - p) > rem:
            return (math.inf, math.inf)
        log_prob = (
            2.0 * log2_binom_asymp(0.5 * m0, 0.5 * p)
            + log2_binom_asymp(rem, weight - p)
            - log2_binom_asymp(1.0, weight)
        )
        L = log2_binom_asymp(0.5 * m0, 0.5 * p)
        if mem_limit is not None and L > mem_limit + 1e-9:
            return (math.inf, L)
        return (-log_prob + max(L, 2.0 * L - ell), L)

    res = differential_evolution(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]))[0]),
        [(0.0, min(weight, 0.99)), (0.0, r)],
        seed=1,
        tol=1e-9,
        maxiter=300,
    )
    res2 = minimize(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]))[0]),
        res.x,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 800},
    )
    p, ell = (res2.x if res2.fun < res.fun else res.x)
    t, m = eval_pt(float(p), float(ell))
    return ISDResult("Dumer", rate, weight, t, m, {"p": float(p), "ell": float(ell)})


# ============================================================================
# 3. MMT (May-Meurer-Thomae 2011)
# ============================================================================


def mmt(rate: float, weight: float, mem_limit: Optional[float] = None) -> ISDResult:
    """MMT (2011): depth-2 disjoint representation tree on R + ell bits."""
    r = 1.0 - rate

    def eval_pt(p: float, ell: float, frac_ell1: float = 1.0) -> tuple[float, float, float]:
        m0 = rate + ell
        rem = r - ell
        if (
            p < 0.0
            or ell < 0.0
            or frac_ell1 < 0.0
            or frac_ell1 > 1.0
            or rem < 0.0
            or p > min(weight, m0)
            or (weight - p) > rem
        ):
            return (math.inf, math.inf, 0.0)
        ell1 = frac_ell1 * min(p, ell)
        log_prob = (
            log2_binom_asymp(m0, p)
            + log2_binom_asymp(rem, weight - p)
            - log2_binom_asymp(1.0, weight)
        )
        L2 = log2_binom_asymp(0.5 * m0, 0.25 * p)
        L1 = 2.0 * L2 - ell1
        mem = max(L2, L1)
        if mem_limit is not None and mem > mem_limit + 1e-9:
            return (math.inf, mem, ell1)
        T0 = 2.0 * L1 - (ell - ell1)
        return (-log_prob + max(L2, L1, T0), mem, ell1)

    res = differential_evolution(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]), float(x[2]))[0]),
        [(0.0, min(weight, 0.5)), (0.0, r), (0.0, 1.0)],
        seed=2,
        tol=1e-9,
        maxiter=350,
    )
    res2 = minimize(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]), float(x[2]))[0]),
        res.x,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 1000},
    )
    x = res2.x if res2.fun < res.fun else res.x
    t, m, ell1 = eval_pt(float(x[0]), float(x[1]), float(x[2]))
    return ISDResult("MMT", rate, weight, t, m, {"p": float(x[0]), "ell": float(x[1]), "ell1": ell1})


# ============================================================================
# 4. BJMM (Becker-Joux-May-Meurer 2012, depth 2 and depth 3)
# ============================================================================


def bjmm_depth2(rate: float, weight: float, mem_limit: Optional[float] = None) -> ISDResult:
    """BJMM (2012) depth-2 tree with 1+1=0 representations."""
    r = 1.0 - rate

    def eval_pt(p: float, ell: float, eps1: float, frac1: float = 1.0) -> tuple[float, float, float]:
        m0 = rate + ell
        rem = r - ell
        p1 = 0.5 * p + eps1
        if (
            p < 0.0
            or ell < 0.0
            or eps1 < 0.0
            or frac1 < 0.0
            or frac1 > 1.0
            or rem < 0.0
            or p > min(weight, m0)
            or (weight - p) > rem
            or p + eps1 > m0
            or p1 > m0
        ):
            return (math.inf, math.inf, 0.0)
        r1 = p + log2_binom_asymp(m0 - p, eps1)
        ell1 = frac1 * min(r1, ell)
        log_prob = (
            log2_binom_asymp(m0, p)
            + log2_binom_asymp(rem, weight - p)
            - log2_binom_asymp(1.0, weight)
        )
        L2 = log2_binom_asymp(0.5 * m0, 0.5 * p1)
        L1 = 2.0 * L2 - ell1
        mem = max(L2, L1)
        if mem_limit is not None and mem > mem_limit + 1e-9:
            return (math.inf, mem, ell1)
        T0 = 2.0 * L1 - (ell - ell1)
        return (-log_prob + max(L2, L1, T0), mem, ell1)

    res = differential_evolution(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]), float(x[2]), float(x[3]))[0]),
        [(0.0, min(weight, 0.5)), (0.0, r), (0.0, 0.2), (0.0, 1.0)],
        seed=3,
        tol=1e-9,
        maxiter=400,
    )
    res2 = minimize(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]), float(x[2]), float(x[3]))[0]),
        res.x,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 1200},
    )
    x = res2.x if res2.fun < res.fun else res.x
    t, m, ell1 = eval_pt(float(x[0]), float(x[1]), float(x[2]), float(x[3]))
    return ISDResult("BJMM-2", rate, weight, t, m, {"p": float(x[0]), "ell": float(x[1]), "eps1": float(x[2]), "ell1": ell1})


def bjmm_depth3(rate: float, weight: float, mem_limit: Optional[float] = None) -> ISDResult:
    """BJMM (2012) depth-3 tree with 1+1=0 representations at levels 1 and 2."""
    r = 1.0 - rate

    def eval_pt(
        p: float, ell: float, eps1: float, eps2: float, frac1: float = 1.0, frac2: float = 1.0
    ) -> tuple[float, float, float, float]:
        m0 = rate + ell
        rem = r - ell
        p1 = 0.5 * p + eps1
        p2 = 0.5 * p1 + eps2
        if (
            p < 0.0
            or ell < 0.0
            or eps1 < 0.0
            or eps2 < 0.0
            or frac1 < 0.0
            or frac1 > 1.0
            or frac2 < 0.0
            or frac2 > 1.0
            or rem < 0.0
            or p > min(weight, m0)
            or (weight - p) > rem
            or p + eps1 > m0
            or p1 + eps2 > m0
            or p2 > m0
        ):
            return (math.inf, math.inf, 0.0, 0.0)
        r1 = p + log2_binom_asymp(m0 - p, eps1)
        r2 = p1 + log2_binom_asymp(m0 - p1, eps2)
        ell1 = frac1 * min(r1, ell)
        ell2 = frac2 * min(r2, ell1)
        log_prob = (
            log2_binom_asymp(m0, p)
            + log2_binom_asymp(rem, weight - p)
            - log2_binom_asymp(1.0, weight)
        )
        L3 = log2_binom_asymp(0.5 * m0, 0.5 * p2)
        L2 = 2.0 * L3 - ell2
        T1 = 2.0 * L2 - (ell1 - ell2)
        L1 = min(log2_binom_asymp(m0, p1) - ell1, T1)
        mem = max(L3, L2, L1)
        if mem_limit is not None and mem > mem_limit + 1e-9:
            return (math.inf, mem, ell1, ell2)
        T0 = 2.0 * L1 - (ell - ell1)
        return (-log_prob + max(L3, L2, T1, L1, T0), mem, ell1, ell2)

    res = differential_evolution(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]))[0]),
        [(0.0, min(weight, 0.5)), (0.0, r), (0.0, 0.15), (0.0, 0.10), (0.5, 1.0), (0.5, 1.0)],
        seed=4,
        tol=1e-9,
        maxiter=500,
    )
    res2 = minimize(
        lambda x: min(10.0, eval_pt(*[float(v) for v in x])[0]),
        res.x,
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 1500},
    )
    x = res2.x if res2.fun < res.fun else res.x
    t, m, ell1, ell2 = eval_pt(*[float(v) for v in x])
    return ISDResult(
        "BJMM-3", rate, weight, t, m,
        {"p": float(x[0]), "ell": float(x[1]), "eps1": float(x[2]), "eps2": float(x[3]), "ell1": ell1, "ell2": ell2},
    )


# ============================================================================
# 5. MAY-OZEROV (2015) — BJMM DEPTH-3 + ROOT HAMMING NNS
# ============================================================================


def may_ozerov(
    rate: float,
    weight: float,
    nns_oracle: HammingNNSOracle = pure_mo_oracle,
    mem_limit: Optional[float] = None,
    name: str = "May-Ozerov",
    maxiter: int = 350,
    seed: int = 5,
) -> ISDResult:
    """May-Ozerov (2015): Depth-3 BJMM tree + Hamming NNS on remaining (1 - R - ell) bits."""
    r = 1.0 - rate

    def eval_pt(
        p: float, ell: float, eps1: float, eps2: float, frac1: float = 1.0, frac2: float = 1.0
    ) -> tuple[float, float, float, float, list[dict[str, float]]]:
        m0 = rate + ell
        rem = r - ell
        p1 = 0.5 * p + eps1
        p2 = 0.5 * p1 + eps2
        w_rem = weight - p
        if (
            p < 0.0
            or ell < 0.0
            or eps1 < 0.0
            or eps2 < 0.0
            or frac1 < 0.0
            or frac1 > 1.0
            or frac2 < 0.0
            or frac2 > 1.0
            or rem <= 1e-7
            or p > min(weight, m0)
            or w_rem < 0.0
            or w_rem > 0.5 * rem
            or p + eps1 > m0
            or p1 + eps2 > m0
            or p2 > m0
        ):
            return (math.inf, math.inf, 0.0, 0.0, [])
        r1 = p + log2_binom_asymp(m0 - p, eps1)
        r2 = p1 + log2_binom_asymp(m0 - p1, eps2)
        ell1 = frac1 * min(r1, ell)
        ell2 = frac2 * min(r2, ell1)
        log_prob = (
            log2_binom_asymp(m0, p)
            + log2_binom_asymp(rem, w_rem)
            - log2_binom_asymp(1.0, weight)
        )
        L3 = log2_binom_asymp(0.5 * m0, 0.5 * p2)
        L2 = 2.0 * L3 - ell2
        T1 = 2.0 * L2 - (ell1 - ell2)
        L1 = min(log2_binom_asymp(m0, p1) - ell1, T1)
        d_exact = ell - ell1
        L1_b = max(0.0, L1 - d_exact)
        lam = L1_b / rem
        gamma = w_rem / rem
        t_nns_bit, m_nns_bit = nns_oracle(lam, gamma)
        T0 = d_exact + rem * t_nns_bit
        M0 = rem * m_nns_bit
        mem = max(L3, L2, L1, M0)
        if mem_limit is not None and mem > mem_limit + 1e-9:
            return (math.inf, mem, ell1, ell2, [])
        q = [
            {
                "level": 0,
                "m": rem,
                "lam": lam,
                "gamma": gamma,
                "rho": 1.0 - 2.0 * gamma,
                "t_nns": t_nns_bit,
                "l_out_per_bit": 2.0 * lam - (1.0 - h2(gamma)),
            }
        ]
        return (-log_prob + max(L3, L2, T1, L1, T0), mem, ell1, ell2, q)

    res = differential_evolution(
        lambda x: min(10.0, eval_pt(float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]))[0]),
        [(0.0, min(weight, 0.5)), (0.0, max(1e-5, r - 1e-5)), (0.0, 0.15), (0.0, 0.08), (0.5, 1.0), (0.5, 1.0)],
        seed=seed,
        tol=1e-8,
        maxiter=maxiter,
    )
    res2 = minimize(
        lambda x: min(10.0, eval_pt(*[float(v) for v in x])[0]),
        res.x,
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 1200},
    )
    x = res2.x if res2.fun < res.fun else res.x
    t, m, ell1, ell2, q = eval_pt(*[float(v) for v in x])
    return ISDResult(
        name, rate, weight, t, m,
        {"p": float(x[0]), "ell": float(x[1]), "eps1": float(x[2]), "eps2": float(x[3]), "ell1": ell1, "ell2": ell2},
        q,
    )


# ============================================================================
# 6. BOTH-MAY (WCC 2017 / PQCrypto 2018 / Esser-Bellini 2022) — DEPTH 2 & 3
# ============================================================================


def both_may_depth3(
    rate: float,
    weight: float,
    nns_oracle: HammingNNSOracle = pure_mo_oracle,
    mem_limit: Optional[float] = None,
    name: str = "Both-May-3",
    maxiter: int = 450,
    seed: int = 6,
    init_params: Optional[dict[str, float]] = None,
) -> ISDResult:
    """Rigorous Both-May (WCC 2017 / Esser-Bellini 2022) depth-3 multi-level NNS ISD.

    Exact formulation (zero double-counting, exact probability conservation):
      - Base coordinates m0 = R + r2 carry weight p, with level-2 exact match on r2 bits
        and BJMM cancellations eps1, eps2.
      - Block 1 of length r1 carries weight w1 (matched at level 1 via uniform Hamming NNS
        at target intermediate weight w11 = w1/2 + d1).
      - Block 0 of length r0 = 1 - R - r2 - r1 carries weight w0 = weight - p - w1
        (matched at level 0 via uniform Hamming NNS).
      - Exact representation survival conditions:
          rep2 = R(m0, p1, p2) >= r2
          rep1 = R(m0, p, p1) + R(r1, w1, w11) >= r1 + r2
    """
    r = 1.0 - rate

    def eval_pt(
        p: float,
        r2: float,
        r1: float,
        w1: float,
        eps1: float,
        eps2: float,
        d1: float,
    ) -> tuple[float, float, list[dict[str, float]]]:
        m0 = rate + r2
        r0 = r - r2 - r1
        w0 = weight - p - w1
        p1 = 0.5 * p + eps1
        p2 = 0.5 * p1 + eps2
        w11 = 0.5 * w1 + d1
        if (
            p < 0.0
            or r2 < 0.0
            or r1 <= 1e-7
            or r0 <= 1e-7
            or w1 < 0.0
            or w0 < 0.0
            or eps1 < 0.0
            or eps2 < 0.0
            or d1 < 0.0
            or p > m0
            or w1 > r1
            or w0 > 0.5 * r0
            or p + eps1 > m0
            or p1 + eps2 > m0
            or w1 + d1 > r1
            or w11 > 0.5 * r1
            or p2 > m0
        ):
            return (math.inf, math.inf, [])

        rep2 = _rep_exp(m0, p1, p2)
        rep1 = _rep_exp(m0, p, p1) + _rep_exp(r1, w1, w11)
        # EXACT probability conservation:
        # Each level-1 half (L1 and R1) independently survives level 2 with probability
        # 2^{-loss2} where loss2 = max(0, r2 - rep2). Therefore a level-1 representation
        # (e_L, e_R) has BOTH halves survive level 2 with probability 2^{-2 * loss2}!
        loss2 = max(0.0, r2 - rep2)
        e_surv = rep1 - (r1 + r2) - 2.0 * loss2
        rep_pen = max(0.0, -e_surv)

        log_prob = (
            log2_binom_asymp(m0, p)
            + log2_binom_asymp(r1, w1)
            + log2_binom_asymp(r0, w0)
            - log2_binom_asymp(1.0, weight)
        )

        L3 = log2_binom_asymp(0.5 * m0, 0.5 * p2)
        L2 = 2.0 * L3 - r2

        # Level 1 Hamming NNS on r1 bits with target weight w11
        lam1 = max(0.0, L2) / r1
        gam1 = w11 / r1
        t_nns1_bit, m_nns1_bit = nns_oracle(lam1, gam1)
        T1 = r1 * t_nns1_bit
        M1 = r1 * m_nns1_bit

        # Deduplicated size of L1 (exact conservation):
        L1 = log2_binom_asymp(m0, p1) - r2 - r1 * (1.0 - h2(gam1)) - loss2

        # Level 0 (root) Hamming NNS on r0 bits with target weight w0
        lam0 = max(0.0, L1) / r0
        gam0 = w0 / r0
        t_nns0_bit, m_nns0_bit = nns_oracle(lam0, gam0)
        T0 = r0 * t_nns0_bit
        M0 = r0 * m_nns0_bit

        mem = max(L3, L2, L1, M1, M0)
        q = [
            {
                "level": 1,
                "m": r1,
                "lam": lam1,
                "gamma": gam1,
                "rho": 1.0 - 2.0 * gam1,
                "t_nns": t_nns1_bit,
                "l_out_per_bit": 2.0 * lam1 - (1.0 - h2(gam1)),
            },
            {
                "level": 0,
                "m": r0,
                "lam": lam0,
                "gamma": gam0,
                "rho": 1.0 - 2.0 * gam0,
                "t_nns": t_nns0_bit,
                "l_out_per_bit": 2.0 * lam0 - (1.0 - h2(gam0)),
            },
        ]
        val = -log_prob + rep_pen + max(L3, L2, T1, L1, T0)
        if mem_limit is not None and mem > mem_limit + 1e-9:
            return (val + 50.0 * (mem - mem_limit), mem, q)
        return (val, mem, q)

    keys = ["p", "r2", "r1", "w1", "eps1", "eps2", "d1"]
    if init_params is not None:
        init_list = init_params if isinstance(init_params, list) else [init_params]
        starts = [np.array([ip[k] for k in keys], dtype=float) for ip in init_list]
        x0 = starts[0]
        best_x = x0.copy()
        best_f = min(eval_pt(*[float(v) for v in st])[0] for st in starts)
        for st in starts:
            val_st = eval_pt(*[float(v) for v in st])[0]
            if val_st <= best_f:
                best_f = val_st
                best_x = st.copy()
        rng = np.random.default_rng(seed)
        if maxiter > 30:
            for scale in (0.03, 0.06, 0.10, 0.14):
                starts.append(np.maximum(0.0, x0 * (1.0 + rng.normal(0.0, scale, size=len(x0)))))
        for st in starts:
            res2 = minimize(
                lambda z: min(10.0, eval_pt(*[float(v) for v in z])[0]),
                st,
                method="Nelder-Mead",
                options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": maxiter},
            )
            if res2.fun < best_f:
                best_f = float(res2.fun)
                best_x = res2.x.copy()
        x = best_x
    else:
        res = differential_evolution(
            lambda x: min(10.0, eval_pt(*[float(v) for v in x])[0]),
            [
                (0.0, min(weight, 0.5)),
                (0.0, r * 0.5),
                (1e-4, r * 0.75),
                (0.0, min(weight, r * 0.5)),
                (0.0, 0.15),
                (0.0, 0.08),
                (0.0, 0.15),
            ],
            seed=seed,
            tol=1e-8,
            maxiter=maxiter,
        )
        res2 = minimize(
            lambda x: min(10.0, eval_pt(*[float(v) for v in x])[0]),
            res.x,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 2000},
        )
        x = res2.x if res2.fun < res.fun else res.x
    t, m, q = eval_pt(*[float(v) for v in x])
    if mem_limit is not None and m > mem_limit + 1e-6:
        t = math.inf
    return ISDResult(
        name, rate, weight, t, m,
        dict(zip(keys, [float(v) for v in x])),
        q,
    )


def both_may_all_nns(
    rate: float,
    weight: float,
    nns_oracle: HammingNNSOracle = pure_mo_oracle,
    mem_limit: Optional[float] = None,
    name: str = "Both-May-AllNNS",
    maxiter: int = 500,
    seed: int = 7,
) -> ISDResult:
    """Exact-conservation Both-May (PQCrypto 2018 / Carrier-Esser corrected) depth-3 all-NNS ISD.

    Splits redundancy (1 - R) into 3 blocks (r2, r1, r0) with Hamming NNS at all 3 levels.
    Enforces exact probability conservation (both halves surviving level 2 => 2*loss2).
    """
    r = 1.0 - rate

    def eval_pt(x: Sequence[float]) -> tuple[float, float, list[dict[str, float]]]:
        p, r2, r1, w2, w1, eps1, eps2, d21, d22, d11 = x
        r0 = r - r2 - r1
        w0 = weight - p - w2 - w1
        p1 = 0.5 * p + eps1
        p2 = 0.5 * p1 + eps2
        w21 = 0.5 * w2 + d21
        w22 = 0.5 * w21 + d22
        w11 = 0.5 * w1 + d11
        if (
            min(p, r2, r1, r0, w2, w1, w0, eps1, eps2, d21, d22, d11) < 0.0
            or r2 <= 1e-6
            or r1 <= 1e-6
            or r0 <= 1e-6
            or p > rate
            or p + eps1 > rate
            or p1 + eps2 > rate
            or p2 > rate
            or w2 > r2
            or w2 + d21 > r2
            or w21 + d22 > r2
            or w22 > 0.5 * r2
            or w1 > r1
            or w1 + d11 > r1
            or w11 > 0.5 * r1
            or w0 > 0.5 * r0
        ):
            return (math.inf, math.inf, [])
        rep2 = _rep_exp(rate, p1, p2) + _rep_exp(r2, w21, w22)
        loss2 = max(0.0, r2 - rep2)
        rep1 = _rep_exp(rate, p, p1) + _rep_exp(r2, w2, w21) + _rep_exp(r1, w1, w11)
        e_surv = rep1 - (r1 + r2) - 2.0 * loss2
        rep_pen = max(0.0, -e_surv)
        log_prob = (
            log2_binom_asymp(rate, p)
            + log2_binom_asymp(r2, w2)
            + log2_binom_asymp(r1, w1)
            + log2_binom_asymp(r0, w0)
            - log2_binom_asymp(1.0, weight)
        )
        L3 = log2_binom_asymp(0.5 * rate, 0.5 * p2)
        lam2 = max(0.0, L3) / r2
        gam2 = w22 / r2
        t_nns2, m_nns2 = nns_oracle(lam2, gam2)
        T2 = r2 * t_nns2
        M2 = r2 * m_nns2
        L2 = 2.0 * L3 - r2 * (1.0 - h2(gam2))
        lam1 = max(0.0, L2) / r1
        gam1 = w11 / r1
        t_nns1, m_nns1 = nns_oracle(lam1, gam1)
        T1 = r1 * t_nns1
        M1 = r1 * m_nns1
        L1 = (
            log2_binom_asymp(rate, p1)
            + log2_binom_asymp(r2, w21)
            - r2
            - r1 * (1.0 - h2(gam1))
            - loss2
        )
        lam0 = max(0.0, L1) / r0
        gam0 = w0 / r0
        t_nns0, m_nns0 = nns_oracle(lam0, gam0)
        T0 = r0 * t_nns0
        M0 = r0 * m_nns0
        mem = max(L3, L2, L1, M2, M1, M0)
        if mem_limit is not None and mem > mem_limit + 1e-9:
            return (math.inf, mem, [])
        q = [
            {"level": 2, "m": r2, "lam": lam2, "gamma": gam2, "rho": 1.0 - 2.0 * gam2, "t_nns": t_nns2},
            {"level": 1, "m": r1, "lam": lam1, "gamma": gam1, "rho": 1.0 - 2.0 * gam1, "t_nns": t_nns1},
            {"level": 0, "m": r0, "lam": lam0, "gamma": gam0, "rho": 1.0 - 2.0 * gam0, "t_nns": t_nns0},
        ]
        return (-log_prob + rep_pen + max(L3, T2, L2, T1, L1, T0), mem, q)

    bounds = [
        (0.0, min(weight, rate)),
        (1e-4, r * 0.4),
        (1e-4, r * 0.65),
        (0.0, min(weight, r * 0.4)),
        (0.0, min(weight, r * 0.5)),
        (0.0, 0.12),
        (0.0, 0.08),
        (0.0, 0.08),
        (0.0, 0.08),
        (0.0, 0.12),
    ]
    res = differential_evolution(
        lambda x: min(10.0, eval_pt([float(v) for v in x])[0]),
        bounds,
        seed=seed,
        tol=1e-8,
        maxiter=maxiter,
    )
    res2 = minimize(
        lambda x: min(10.0, eval_pt([float(v) for v in x])[0]),
        res.x,
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 2500},
    )
    x = res2.x if res2.fun < res.fun else res.x
    t, m, q = eval_pt([float(v) for v in x])
    return ISDResult(
        name, rate, weight, t, m,
        dict(zip(["p", "r2", "r1", "w2", "w1", "eps1", "eps2", "d21", "d22", "d11"], [float(v) for v in x])),
        q,
    )


def worst_case_over_rate(
    solver: Callable[[float, float], ISDResult],
    mode: str = "full",
    rates: Optional[list[float]] = None,
) -> tuple[ISDResult, list[ISDResult]]:
    """Find worst-case asymptotic exponent over R for full or half GV distance."""
    if rates is None:
        rates = [round(0.05 * i, 2) for i in range(1, 20)]
    results = []
    worst: Optional[ISDResult] = None
    for R in rates:
        d_gv = gv_distance(R)
        w = d_gv if mode == "full" else 0.5 * d_gv
        res = solver(R, w)
        results.append(res)
        if worst is None or res.time_exp > worst.time_exp:
            worst = res

    assert worst is not None
    r_center = worst.rate
    fine_rates = np.linspace(max(0.02, r_center - 0.04), min(0.98, r_center + 0.04), 9)
    for R in fine_rates:
        d_gv = gv_distance(float(R))
        w = d_gv if mode == "full" else 0.5 * d_gv
        res = solver(float(R), w)
        if res.time_exp > worst.time_exp:
            worst = res
    return (worst, results)
