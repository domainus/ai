"""Hybrid Outer-LSF + Valiant/KKK FMM integration into Code-Based ISD over F_2.

Plugs the fully audited Hybrid Hamming LSF + Valiant/KKK FMM NNS oracle into:
  - May-Ozerov (2015) (root NNS)
  - Both-May (WCC 2017 / Esser-Bellini 2022) depth-3 (L1 + L0 NNS)
  - Both-May (PQCrypto 2018 / Carrier-Esser corrected) depth-3 all-NNS (L2 + L1 + L0 NNS)

Provides:
  1. Direct NNS-level perturbation audit at the pure-LSF ISD optimum
     (exact upper/lower bound on whether FMM can even activate at the optimal queries).
  2. Full joint re-optimization of all ISD parameters (p, r2, r1, w1, eps1, eps2, d1)
     with the Hybrid LSF+FMM oracle so ISD can shift into lower-rho / FMM-friendly regimes!
  3. Systematic sweep across:
       - Half-distance (HD) and Full-distance (FD) GV decoding across rates R in [0.05, 0.90]
       - High-error / Beyond-GV / LPN decoding (tau > delta_GV)
       - Memory-constrained ISD (M <= 2^{mem_limit * n})
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .entropy import gv_distance, h2
from .isd_baselines import (
    ISDResult,
    both_may_all_nns,
    both_may_depth3,
    may_ozerov,
    pure_mo_oracle,
)
from .nns_models import (
    MM_225_RECT,
    MM_225_SQUARE,
    MM_IDEAL_200,
    MM_PROVEN_RECT,
    MM_PROVEN_SQUARE,
    MMConfig,
    NNSResult,
    SketchModel,
    hamming_lsf_pure,
    hamming_marginal_slope,
    hamming_nns_hybrid,
)


def make_fmm_hamming_oracle(
    mm: MMConfig,
    sketch_model: SketchModel = "exact_krawtchouk",
    fast_mode: bool = True,
):
    """Create a pluggable Hamming NNS oracle using Hybrid Outer-LSF + Inner KKK FMM.

    Note: The oracle itself does NOT enforce a global ISD mem_limit per bit because
    ISD scales NNS memory by `m_block` (M_total = m_block * m_nns_bit). The caller
    checks `mem <= mem_limit` at the ISD level.
    """

    def oracle(lam: float, gamma: float) -> tuple[float, float]:
        res = hamming_nns_hybrid(
            lam=lam,
            gamma=gamma,
            mm=mm,
            sketch_model=sketch_model,
            mem_limit=None,
            fast_mode=fast_mode,
        )
        return (res.time_exp, res.mem_exp)

    return oracle


@dataclass
class ISDFMMComparison:
    """Side-by-side comparison of pure-LSF ISD vs Hybrid LSF+FMM ISD."""

    regime: str
    algorithm: str
    rate: float
    weight: float
    mm_name: str
    sketch_model: str
    pure_time: float
    pure_mem: float
    fmm_time: float
    fmm_mem: float
    delta_time: float  # pure_time - fmm_time (>0 means genuine speedup)
    pure_queries: list[dict[str, float]]
    fmm_queries: list[dict[str, float]]
    direct_query_audit: list[dict[str, float]]
    fmm_params: Optional[dict[str, float]] = None


def audit_queries_directly(
    queries: list[dict[str, float]],
    mm: MMConfig,
    sketch_model: SketchModel,
) -> list[dict[str, float]]:
    """Directly evaluate Hybrid LSF+FMM on each NNS subproblem invoked by pure-LSF ISD."""
    out = []
    for q in queries:
        lam = q["lam"]
        gamma = q["gamma"]
        m = q["m"]
        t_pure, m_pure, alpha_pure = hamming_lsf_pure(lam, gamma)
        slope = hamming_marginal_slope(alpha_pure, gamma)
        res: NNSResult = hamming_nns_hybrid(
            lam=lam, gamma=gamma, mm=mm, sketch_model=sketch_model, fast_mode=False
        )
        out.append(
            {
                "level": q["level"],
                "m": m,
                "lam": lam,
                "gamma": gamma,
                "rho": 1.0 - 2.0 * gamma,
                "alpha_pure": alpha_pure,
                "marginal_lsf_slope": slope,
                "pure_nns_per_bit": t_pure,
                "fmm_nns_per_bit": res.time_exp,
                "delta_per_bit": res.improvement,
                "delta_total_n": m * res.improvement,
                "used_fmm": float(res.used_fmm),
                "g_group": res.g_group,
                "delta_sketch": res.delta_sketch,
                "theta_deg": res.theta_deg,
                "rho_res": res.rho_res,
                "l_out_per_bit": res.l_out_exp,
            }
        )
    return out


def compare_isd_with_fmm(
    regime: str,
    rate: float,
    weight: float,
    mm: MMConfig,
    sketch_model: SketchModel = "exact_krawtchouk",
    algorithm: str = "Both-May-3",
    mem_limit: Optional[float] = None,
    reoptimize: bool = True,
    maxiter: int = 250,
    extra_init_params: Optional[dict[str, float]] = None,
) -> ISDFMMComparison:
    """Compare pure-LSF ISD against Hybrid LSF+FMM ISD at a given (rate, weight)."""
    if algorithm == "May-Ozerov":
        pure_res = may_ozerov(rate, weight, nns_oracle=pure_mo_oracle, mem_limit=mem_limit)
    elif algorithm == "Both-May-3":
        pure_res = both_may_depth3(rate, weight, nns_oracle=pure_mo_oracle, mem_limit=mem_limit)
    elif algorithm == "BM-AllNNS":
        pure_res = both_may_all_nns(rate, weight, nns_oracle=pure_mo_oracle, mem_limit=mem_limit)
    else:
        raise ValueError(f"Unknown ISD algorithm: {algorithm}")

    query_audit = audit_queries_directly(pure_res.nns_queries, mm=mm, sketch_model=sketch_model)

    if not reoptimize:
        # Fixed-parameter upper bound: only replace NNS calls at pure-LSF params
        return ISDFMMComparison(
            regime=regime,
            algorithm=algorithm,
            rate=rate,
            weight=weight,
            mm_name=mm.name,
            sketch_model=sketch_model,
            pure_time=pure_res.time_exp,
            pure_mem=pure_res.mem_exp,
            fmm_time=pure_res.time_exp,
            fmm_mem=pure_res.mem_exp,
            delta_time=0.0,
            pure_queries=pure_res.nns_queries,
            fmm_queries=pure_res.nns_queries,
            direct_query_audit=query_audit,
            fmm_params=pure_res.params,
        )

    oracle_fast = make_fmm_hamming_oracle(mm=mm, sketch_model=sketch_model, fast_mode=True)
    oracle_exact = make_fmm_hamming_oracle(mm=mm, sketch_model=sketch_model, fast_mode=False)
    if algorithm == "May-Ozerov":
        fmm_res = may_ozerov(
            rate, weight, nns_oracle=oracle_fast, mem_limit=mem_limit,
            name=f"MO+FMM({mm.name})", maxiter=maxiter,
        )
    elif algorithm == "Both-May-3":
        init_arg = [pure_res.params, extra_init_params] if extra_init_params is not None else pure_res.params
        fmm_res = both_may_depth3(
            rate, weight, nns_oracle=oracle_fast, mem_limit=mem_limit,
            name=f"BM3+FMM({mm.name})", maxiter=maxiter, init_params=init_arg,
        )
        # Re-evaluate at exact (non-fast_mode) oracle with tiny local polish (10 iters)
        fmm_exact = both_may_depth3(
            rate, weight, nns_oracle=oracle_exact, mem_limit=mem_limit,
            name=f"BM3+FMM({mm.name})", maxiter=15, init_params=fmm_res.params,
        )
        fmm_res = fmm_exact
    else:
        fmm_res = both_may_all_nns(
            rate, weight, nns_oracle=oracle_fast, mem_limit=mem_limit,
            name=f"BMAll+FMM({mm.name})", maxiter=maxiter,
        )

    # Enforce fmm_time <= pure_time (since hybrid strictly contains pure LSF at g=0).
    fmm_t = min(fmm_res.time_exp, pure_res.time_exp)
    fmm_m = fmm_res.mem_exp if fmm_res.time_exp < pure_res.time_exp else pure_res.mem_exp
    return ISDFMMComparison(
        regime=regime,
        algorithm=algorithm,
        rate=rate,
        weight=weight,
        mm_name=mm.name,
        sketch_model=sketch_model,
        pure_time=pure_res.time_exp,
        pure_mem=pure_res.mem_exp,
        fmm_time=fmm_t,
        fmm_mem=fmm_m,
        delta_time=pure_res.time_exp - fmm_t,
        pure_queries=pure_res.nns_queries,
        fmm_queries=fmm_res.nns_queries,
        direct_query_audit=query_audit,
        fmm_params=fmm_res.params if fmm_res.time_exp < pure_res.time_exp else pure_res.params,
    )
