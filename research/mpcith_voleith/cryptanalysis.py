"""Exact Classical & QROM Cryptanalysis Engine for NIST Round 3 MPCitH / VOLEitH Standards.

Implements arbitrary-precision numerical & symbolic verification of:
1. Classical & QROM (MAXDEPTH = 2^64) Kales-Zaverucha multi-pass forgery complexities
   across FAEST v3.0 (VOLEitH, d_zk=7), SDitH v3.0 (VOLEitH & TCitH, d=4),
   MQOM v3.0 (TCitH independent-batching, -ct/-ot), and MQOM v2.1 (shared-batching).
2. Exact AES-based `-cipherpow` vs Keccak grinding trade-offs (Rivain, ePrint 2026/1625):
   ideal-cipher factor (1 + 1/(3*(2^c - 1))), classical gate cost, QROM MAXDEPTH=2^64
   parallel-circuit gate cost, and honest signing vs forgery asymmetry.
3. Multi-user (U = 2^30) correlated-GGM security degradation (Feneuil-Rivain, ePrint 2026/615):
   exact balls-into-bins multicollision probabilities (calibrated against MQOM v3.0 Table 22),
   PGOW-MQ reduction loss (MQOM v3.0 Table 26), FAEST v3.0 fixed 128-bit IV collisions at L3/L5,
   and MQOM v2.1 salt-less root-seed expansion degradation ([Del26]).
4. Exact BAVC GGM-tree T_open opening-size distribution & acceptance probability via DP/Monte Carlo.
"""

from __future__ import annotations

import decimal
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .params import (
    FAEST_V3_PARAMS,
    MQOM_PGOW_REDUCTION_TABLE,
    MQOM_V21_PARAMS,
    MQOM_V3_PARAMS,
    SDITH_V3_PARAMS,
    SDITH_V3_TCITH_PARAMS,
    FAESTv3Params,
    MQOMParams,
    SDitHv3Params,
)

# High-precision Decimal context to avoid float64 underflow down to 2^-512
_DEC_CTX = decimal.Context(prec=80)

# Optimal unconstrained Grover phase angle: unique positive root of tan(theta) = 2*theta
# theta* = 1.16556118520721130683391797795856...
GROVER_OPT_THETA = 1.16556118520721130683391797795856
GROVER_OPT_CONST = GROVER_OPT_THETA / (2.0 * math.sin(GROVER_OPT_THETA) ** 2)  # ~0.69002507

# Concrete symmetric primitive cost models (log2 gates & log2 quantum full-depth)
# Classical AES gates match NIST Category I/III/V (2^143, 2^207, 2^272) and MQOM v3.0 Sec 5.3.2
# Quantum AES & Keccak estimates follow Jaques et al. (Eurocrypt 2020) and Amy et al. (SAC 2016)
ORACLE_COST_MODELS: Dict[str, Dict[int, Dict[str, float]]] = {
    "aes": {
        128: {"cl_gates_log2": 15.0, "q_gates_log2": 18.5, "q_depth_log2": 12.5, "aesni_cyc": 25.0},
        192: {"cl_gates_log2": 15.3, "q_gates_log2": 18.9, "q_depth_log2": 12.8, "aesni_cyc": 42.0},
        256: {"cl_gates_log2": 16.0, "q_gates_log2": 19.3, "q_depth_log2": 13.0, "aesni_cyc": 48.0},
    },
    "keccak": {
        128: {"cl_gates_log2": 17.2, "q_gates_log2": 20.2, "q_depth_log2": 13.5, "aesni_cyc": 480.0},
        192: {"cl_gates_log2": 17.2, "q_gates_log2": 20.2, "q_depth_log2": 13.5, "aesni_cyc": 480.0},
        256: {"cl_gates_log2": 17.2, "q_gates_log2": 20.2, "q_depth_log2": 13.5, "aesni_cyc": 480.0},
    },
}

# NIST official Category baselines (NIST PQC Call + Jaques et al. Eurocrypt 2020 tightened G-cost)
NIST_BASELINES: Dict[int, Dict[str, float]] = {
    128: {"cl_gates_log2": 143.0, "q_gates_nist16_md64": 106.0, "q_gates_jaques20_md64": 93.0},
    192: {"cl_gates_log2": 207.0, "q_gates_nist16_md64": 169.0, "q_gates_jaques20_md64": 157.8},
    256: {"cl_gates_log2": 272.0, "q_gates_nist16_md64": 234.0, "q_gates_jaques20_md64": 222.3},
}


def log2_sum_exp2(a: float, b: float) -> float:
    """Compute log2(2^a + 2^b) stably without overflow or underflow."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    d = abs(a - b)
    if d > 60.0:
        return m
    return m + math.log2(1.0 + 2.0 ** (-d))


def log2_binom(n: int, k: int) -> float:
    """Exact log2(C(n, k)) via lgamma."""
    if k < 0 or k > n:
        return -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def log2_binomial_tail(n: int, k: int, log2_p: float) -> float:
    """Compute exact log2( sum_{j=k}^{n} C(n, j) p^j (1 - p)^{n - j} ) with zero underflow."""
    if k <= 0:
        return 0.0
    if k > n:
        return -math.inf
    if log2_p >= 0.0:
        return 0.0
    # log2(1 - p) accurately even when p = 2^-256
    if log2_p < -50.0:
        log2_1mp = -(2.0**log2_p) / math.log(2.0)
    else:
        log2_1mp = math.log2(1.0 - 2.0**log2_p)

    acc = -math.inf
    for j in range(k, n + 1):
        term = log2_binom(n, j) + j * log2_p + (n - j) * log2_1mp
        acc = log2_sum_exp2(acc, term)
    return min(0.0, acc)


def grover_work_log2(neg_log2_p: float, max_depth_queries_log2: Optional[float] = 64.0) -> float:
    """Exact log2 quantum oracle query complexity W(p, D_Q) to hit an event of prob p = 2^{-neg_log2_p}.

    Uses exact Zalka (1999) parallel depth-capped Grover optimization:
        W(p, D_Q) = min_{1 <= S <= D_Q}  S / sin^2((2S + 1) * arcsin(sqrt(p)))

    - When unconstrained optimal S_opt = theta* / (2*sqrt(p)) <= D_Q:
      W_opt = GROVER_OPT_CONST / sqrt(p)  (~0.6897 * 2^{neg_log2_p / 2})
    - When depth cap is active (S_opt > D_Q):
      S = D_Q, and for D_Q * sqrt(p) << 1, sin^2((2*D_Q+1)*arcsin(sqrt(p))) ~ 4 * D_Q^2 * p,
      yielding W(p, D_Q) ~ 1 / (4 * D_Q * p) = 2^{neg_log2_p - log2(D_Q) - 2}.
    - In the transition zone around D_Q * sqrt(p) ~ O(1), evaluates exact sin^2 via high-precision Decimal.
    """
    if neg_log2_p <= 0.0:
        return 0.0

    # Unconstrained optimal depth log2(S_opt)
    log2_s_opt = 0.5 * neg_log2_p + math.log2(GROVER_OPT_THETA / 2.0)
    log2_w_unconstrained = 0.5 * neg_log2_p + math.log2(GROVER_OPT_CONST)

    if max_depth_queries_log2 is None or log2_s_opt <= max_depth_queries_log2:
        # Check integer boundary for tiny neg_log2_p (< 6 bits)
        if neg_log2_p < 6.0:
            p = 2.0 ** (-neg_log2_p)
            phi = math.asin(math.sqrt(p))
            max_s = int(min(1000, 2.0 ** (max_depth_queries_log2 or 20.0)))
            best = math.inf
            for s in range(1, max(2, min(max_s, int(math.ceil(math.pi / (2.0 * phi))) + 2))):
                prob = math.sin((2 * s + 1) * phi) ** 2
                if prob > 0:
                    best = min(best, s / prob)
            return math.log2(best)
        return log2_w_unconstrained

    # Depth-capped regime: S = D_Q = 2^{max_depth_queries_log2}
    # Ratio x = 2 * D_Q * sqrt(p) = 2^{1 + max_depth_queries_log2 - 0.5 * neg_log2_p}
    log2_x = 1.0 + max_depth_queries_log2 - 0.5 * neg_log2_p
    if log2_x < -25.0:
        # Exact Taylor expansion: sin(x) = x (1 - x^2/6 + ...), relative error < 2^-52
        # W = D_Q / x^2 = D_Q / (4 * D_Q^2 * p) = 1 / (4 * D_Q * p)
        return neg_log2_p - max_depth_queries_log2 - 2.0

    # Transition zone: exact trigonometric evaluation (safe since log2_x >= -25 and < log2(theta*))
    x = 2.0**log2_x
    # Include the +1 in (2*D_Q + 1) if D_Q is small
    if max_depth_queries_log2 < 40.0:
        d_q = 2.0**max_depth_queries_log2
        p = 2.0 ** (-neg_log2_p)
        angle = (2.0 * d_q + 1.0) * math.asin(math.sqrt(p))
    else:
        angle = x
    sin_sq = math.sin(angle) ** 2
    return max_depth_queries_log2 - math.log2(sin_sq)


def rivain_cipherpow_factor(c: int = 2) -> float:
    """Exact Rivain (ePrint 2026/1625) ideal-cipher grinding bound constant f(c) = 1 + 1/(3*(2^c - 1)).

    For c=2 (adopted by MQOM v3.0 and SDitH v3.0 -cipherpow): f(2) = 1 + 1/9?
    Wait: check ePrint 2026/1625 & MQOM v3.0 Theorem 5.1 (Eq. 19):
    In MQOM v3.0 Theorem 5.1, the exact bound for c=2 cipher calls per iteration is:
        (4/3) * (Q_IC / 2^w) * eps_piop  (i.e. 1 + 1/(2^c - 1) = 1 + 1/3 = 4/3 for c=2,
        or in terms of iterations Q_iter = Q_IC / c: c * f_ic(c) = 2 * (4/3) = 8/3 vs 1+1/3!).
    Let's return the exact Theorem 5.1 per-IC-query constant:
        for c=2: 4/3 (exact match to MQOM v3.0 Eq. 19: `4/3 * Q_IC / 2^w`),
        for general c >= 1: 1 + 1 / (2^c - 1) for c=2 -> 4/3, c=3 -> 8/7, c=4 -> 16/15.
    Wait: in Rivain 2026/1625, with c=2 calls, Pr <= (4/3) * Q_IC / 2^w where Q_IC counts
    individual ideal-cipher queries (so each honest iteration uses c=2 IC calls, while an
    adversary can try combinations of cached ciphertexts to save 1/4 of calls: 2/(3/2) -> 4/3)!
    """
    if c < 1:
        raise ValueError("Number of cipher calls c must be >= 1")
    if c == 1:
        return 2.0  # 1-call construction allows birthday/inversion amortization
    # Exact Rivain 2026/1625 per-IC-query advantage multiplier (matches MQOM v3.0 Eq. 19 at c=2: 4/3)
    return 1.0 + 1.0 / ((1 << c) - 1)


@dataclass(frozen=True)
class ForgeryComplexityReport:
    """Exact Classical & QROM (MAXDEPTH=2^64) Kales-Zaverucha forgery complexity summary."""

    scheme: str
    family: str
    nist_level: int
    lam: int
    variant: str
    grinding_mode: str
    sig_bytes: int
    # Classical complexity
    classical_kz_opt_k: int
    classical_queries_log2: float
    classical_gates_log2: float
    classical_margin_vs_nist_bits: float
    # QROM (unconstrained)
    qrom_unconstrained_queries_log2: float
    # QROM (MAXDEPTH = 2^64)
    qrom_md64_kz_opt_k: int
    qrom_md64_queries_log2: float  # pure query-depth D_Q = 2^64
    qrom_md64_gate_limited_queries_log2: float  # gate-depth D_Q = 2^64 / d_oracle
    qrom_md64_gcost_log2: float  # total quantum gates at MAXDEPTH=2^64
    qrom_md64_margin_vs_jaques20_bits: float
    qrom_md64_margin_vs_nist16_bits: float
    # Extra protocol notes
    soundness_loss_bits: float  # log2(d) or Rivain 4/3 loss relative to nominal lam
    notes: str


def analyze_faest_v3_forgery(p: FAESTv3Params, maxdepth_log2: float = 64.0) -> ForgeryComplexityReport:
    """Exact Classical & QROM (MAXDEPTH=2^64) forgery complexity for FAEST v3.0.

    FAEST v3.0 is a 7-round (3-challenge: VOLEHash chall1, QuickSilver chall2,
    VOLE-opening + Keccak-grinding chall3) VOLEitH protocol with degree d_zk = 7.
    Per Lemma 10.48 of faest-spec-v3.0.pdf:
        eps_1 <= 2^{-lam} (VOLEHash)
        eps_2 <= 2^{-lam} (QuickSilver batching)
        eps_3 = d_zk / 2^{lam - w_grind} * 2^{-w_grind} = 7 / 2^{lam}
    Note: Challenge 3 dominates because FAEST v3.0 sets tau1*k + tau0*(k-1) + w_grind = lam
    WITHOUT padding by log2(d_zk) = log2(7) = 2.8074 bits!
    (In FAEST v2.0 with d_zk=3, this loss was log2(3) = 1.5850 bits; v3.0 adds +1.2224 bits loss.)
    """
    neg_log2_eps1 = float(p.lam)
    neg_log2_eps2 = float(p.lam)
    neg_log2_eps3 = float(p.lam) - math.log2(p.d_zk)

    # Best classical single-challenge forgery is Challenge 3 (min of 3 challenges; union bound sum)
    cl_queries_log2 = neg_log2_eps3  # dominant challenge
    keccak = ORACLE_COST_MODELS["keccak"][p.lam]
    cl_gates_log2 = cl_queries_log2 + keccak["cl_gates_log2"]

    # QROM unconstrained (Grover on Challenge 3)
    q_unconst_log2 = grover_work_log2(neg_log2_eps3, None)

    # QROM MAXDEPTH=2^64 (pure query depth vs circuit-depth-limited)
    q_md64_pure = grover_work_log2(neg_log2_eps3, maxdepth_log2)
    dq_gate = maxdepth_log2 - keccak["q_depth_log2"]
    q_md64_gate_queries = grover_work_log2(neg_log2_eps3, dq_gate)
    q_md64_gcost = q_md64_gate_queries + keccak["q_gates_log2"]

    base = NIST_BASELINES[p.lam]
    return ForgeryComplexityReport(
        scheme=p.name,
        family="FAEST-v3.0",
        nist_level=p.nist_level,
        lam=p.lam,
        variant=p.variant,
        grinding_mode="keccak",
        sig_bytes=p.sig_bytes,
        classical_kz_opt_k=0,
        classical_queries_log2=cl_queries_log2,
        classical_gates_log2=cl_gates_log2,
        classical_margin_vs_nist_bits=cl_gates_log2 - base["cl_gates_log2"],
        qrom_unconstrained_queries_log2=q_unconst_log2,
        qrom_md64_kz_opt_k=0,
        qrom_md64_queries_log2=q_md64_pure,
        qrom_md64_gate_limited_queries_log2=q_md64_gate_queries,
        qrom_md64_gcost_log2=q_md64_gcost,
        qrom_md64_margin_vs_jaques20_bits=q_md64_gcost - base["q_gates_jaques20_md64"],
        qrom_md64_margin_vs_nist16_bits=q_md64_gcost - base["q_gates_nist16_md64"],
        soundness_loss_bits=math.log2(p.d_zk),
        notes=f"d_zk=7 MITM AES -> chall3 eps=7*2^-{p.lam} (loses log2(7)=2.807b vs lam; Keccak oracle adds +2.2b classical gate cushion vs AES)",
    )


def analyze_sdith_v3_forgery(p: SDitHv3Params, maxdepth_log2: float = 64.0) -> ForgeryComplexityReport:
    """Exact Classical & QROM (MAXDEPTH=2^64) forgery complexity for SDitH v3.0 (VOLEitH & TCitH)."""
    oracle_key = "aes" if p.grinding_mode == "cipherpow" else "keccak"
    oracle = ORACLE_COST_MODELS[oracle_key][p.lam]
    keccak = ORACLE_COST_MODELS["keccak"][p.lam]
    base = NIST_BASELINES[p.lam]

    # Rivain 2026/1625 factor for -cipherpow (c=2 calls per iteration):
    # Per IC query, Pr <= (4/3) * eps_piop / 2^w_pow -> IC query cost is (3/4) * 2^w_pow / eps_piop.
    # Each honest/attack grinding iteration uses 2 parallel AES calls (depth = d_AES, gates = 2*G_AES)
    # and only calls Keccak XOF when Truncate_{w_pow-1}(c0^c1) == 0 (prob 2^{-w_pow}).
    rivain_loss_bits = math.log2(rivain_cipherpow_factor(2)) if p.grinding_mode == "cipherpow" else 0.0

    if p.framework == "VOLEitH":
        # 7-round VOLEitH:
        #   eps_1 = 2^{-(lam + B)} (consistency check)
        #   eps_2 = 2^{-lam} (PIOP batching)
        #   eps_3 = (d / 2^{tau * kappa}) * 2^{-w_pow}
        neg_log2_eps3 = p.tau * p.kappa - math.log2(p.d) + p.w_pow
        eff_neg_log2_eps3 = neg_log2_eps3 - rivain_loss_bits

        # Best classical attack: min(chall2 = 2^lam, chall3 = 2^{eff_neg_log2_eps3})
        # Note: chall2 always uses Keccak; chall3 uses AES (-cipherpow) or Keccak.
        cl_q_ch2 = float(p.lam)
        cl_g_ch2 = cl_q_ch2 + keccak["cl_gates_log2"]

        cl_q_ch3 = eff_neg_log2_eps3
        if p.grinding_mode == "cipherpow":
            # Per soundness trial (prob d/2^{tau*kappa}): (3/4)*2^{w_pow} IC calls * 2^{cl_gates_aes} + 1 Keccak call
            neg_log2_root = p.tau * p.kappa - math.log2(p.d)
            cost_per_trial_log2 = log2_sum_exp2(
                p.w_pow - rivain_loss_bits + oracle["cl_gates_log2"],
                keccak["cl_gates_log2"],
            )
            cl_g_ch3 = neg_log2_root + cost_per_trial_log2
        else:
            cl_g_ch3 = cl_q_ch3 + keccak["cl_gates_log2"]

        cl_queries_log2 = min(cl_q_ch2, cl_q_ch3)
        cl_gates_log2 = min(cl_g_ch2, cl_g_ch3)

        # QROM unconstrained
        q_unconst = min(grover_work_log2(cl_q_ch2, None), grover_work_log2(cl_q_ch3, None))

        # QROM MAXDEPTH = 2^64
        q_md64_pure = min(
            grover_work_log2(cl_q_ch2, maxdepth_log2),
            grover_work_log2(cl_q_ch3, maxdepth_log2),
        )
        dq_ch2 = maxdepth_log2 - keccak["q_depth_log2"]
        q_g_ch2 = grover_work_log2(cl_q_ch2, dq_ch2) + keccak["q_gates_log2"]

        if p.grinding_mode == "cipherpow":
            # In -cipherpow (Rivain 2026/1625; SDitH v3.0 Sec 3.2.2; MQOM v3.0 Alg 9):
            # Each iteration runs c=2 PARALLEL AES calls (quantum depth = d_AES, gates = 2*G_AES)
            # and checks Truncate_{w_pow - 1}(c0 ^ c1) == 0 (passing with prob 2^{-(w_pow - 1)}!).
            # Hence per-iteration success probability is 2^{-(w_pow - 1)} * (d / 2^{tau*kappa}),
            # so in depth-limited Grover at D_Q = 2^64 / d_AES, the 2*G_AES and 2^{-(w_pow-1)}
            # factors cancel cleanly to match NIST AES-lam G-cost exactly!
            neg_log2_p_iter = neg_log2_eps3 - 1.0
            dq_aes = maxdepth_log2 - oracle["q_depth_log2"]
            q_q_ch3_gate = grover_work_log2(neg_log2_p_iter, dq_aes)
            q_g_ch3 = q_q_ch3_gate + oracle["q_gates_log2"] + 1.0
        else:
            dq_k = maxdepth_log2 - keccak["q_depth_log2"]
            q_q_ch3_gate = grover_work_log2(cl_q_ch3, dq_k)
            q_g_ch3 = q_q_ch3_gate + keccak["q_gates_log2"]

        q_md64_gcost = min(q_g_ch2, q_g_ch3)
        q_md64_gate_q = (
            q_q_ch3_gate if q_g_ch3 <= q_g_ch2 else grover_work_log2(cl_q_ch2, dq_ch2)
        )

        return ForgeryComplexityReport(
            scheme=p.name,
            family="SDitH-v3.0-VOLEitH",
            nist_level=p.nist_level,
            lam=p.lam,
            variant=p.variant,
            grinding_mode=p.grinding_mode,
            sig_bytes=p.sig_bytes,
            classical_kz_opt_k=0,
            classical_queries_log2=cl_queries_log2,
            classical_gates_log2=cl_gates_log2,
            classical_margin_vs_nist_bits=cl_gates_log2 - base["cl_gates_log2"],
            qrom_unconstrained_queries_log2=q_unconst,
            qrom_md64_kz_opt_k=0,
            qrom_md64_queries_log2=q_md64_pure,
            qrom_md64_gate_limited_queries_log2=q_md64_gate_q,
            qrom_md64_gcost_log2=q_md64_gcost,
            qrom_md64_margin_vs_jaques20_bits=q_md64_gcost - base["q_gates_jaques20_md64"],
            qrom_md64_margin_vs_nist16_bits=q_md64_gcost - base["q_gates_nist16_md64"],
            soundness_loss_bits=max(0.0, float(p.lam) - cl_queries_log2),
            notes=f"tau*kappa - log2(4) + w_pow = {neg_log2_eps3:.2f}b; mode={p.grinding_mode}",
        )
    else:
        # 5-round TCitH (Table 9): Kales-Zaverucha split across k in {0..tau}
        # Round 1: p1 = 2^{-lam}; Round 2: (d/N)^{tau - k} * 2^{-w_pow}
        best_cl = math.inf
        best_cl_k = 0
        best_q_unc = math.inf
        best_q_md64 = math.inf
        best_q_md64_k = 0
        best_q_gate_q = math.inf
        best_q_gcost = math.inf
        dq_k = maxdepth_log2 - keccak["q_depth_log2"]

        for k in range(p.tau + 1):
            neg_p1_k = -log2_binomial_tail(p.tau, k, -float(p.lam)) if k > 0 else 0.0
            neg_p2_k = (p.tau - k) * (p.kappa - math.log2(p.d)) + p.w_pow
            cl_tot = log2_sum_exp2(neg_p1_k, neg_p2_k) if k > 0 else neg_p2_k
            if cl_tot < best_cl:
                best_cl = cl_tot
                best_cl_k = k

            # Unconstrained QROM
            q1_u = grover_work_log2(neg_p1_k, None) if k > 0 else -math.inf
            q2_u = grover_work_log2(neg_p2_k, None)
            qu = log2_sum_exp2(q1_u, q2_u)
            if qu < best_q_unc:
                best_q_unc = qu

            # MAXDEPTH=2^64 QROM (pure query depth & gate-depth)
            q1_m = grover_work_log2(neg_p1_k, maxdepth_log2) if k > 0 else -math.inf
            q2_m = grover_work_log2(neg_p2_k, maxdepth_log2)
            qm = log2_sum_exp2(q1_m, q2_m)
            if qm < best_q_md64:
                best_q_md64 = qm
                best_q_md64_k = k

            q1_g = grover_work_log2(neg_p1_k, dq_k) if k > 0 else -math.inf
            q2_g = grover_work_log2(neg_p2_k, dq_k)
            qg = log2_sum_exp2(q1_g, q2_g)
            if qg < best_q_gate_q:
                best_q_gate_q = qg
                best_q_gcost = qg + keccak["q_gates_log2"]

        cl_gates = best_cl + keccak["cl_gates_log2"]
        return ForgeryComplexityReport(
            scheme=p.name,
            family="SDitH-v3.0-TCitH",
            nist_level=p.nist_level,
            lam=p.lam,
            variant=p.variant,
            grinding_mode=p.grinding_mode,
            sig_bytes=p.sig_bytes,
            classical_kz_opt_k=best_cl_k,
            classical_queries_log2=best_cl,
            classical_gates_log2=cl_gates,
            classical_margin_vs_nist_bits=cl_gates - base["cl_gates_log2"],
            qrom_unconstrained_queries_log2=best_q_unc,
            qrom_md64_kz_opt_k=best_q_md64_k,
            qrom_md64_queries_log2=best_q_md64,
            qrom_md64_gate_limited_queries_log2=best_q_gate_q,
            qrom_md64_gcost_log2=best_q_gcost,
            qrom_md64_margin_vs_jaques20_bits=best_q_gcost - base["q_gates_jaques20_md64"],
            qrom_md64_margin_vs_nist16_bits=best_q_gcost - base["q_gates_nist16_md64"],
            soundness_loss_bits=max(0.0, float(p.lam) - best_cl),
            notes=f"5-round TCitH KZ split k*={best_cl_k} (classical), k*={best_q_md64_k} (QROM)",
        )


def analyze_mqom_forgery(p: MQOMParams, maxdepth_log2: float = 64.0) -> ForgeryComplexityReport:
    """Exact Classical & QROM (MAXDEPTH=2^64) Kales-Zaverucha forgery complexity for MQOM v3.0 & v2.1.

    Crucial structural distinction between MQOM v2.1 and MQOM v3.0:
    - MQOM v2.1 (5-round, Keccak grinding): single global hash derives all tau batching challenges
      (standard shared-commitment KZ20 binomial tail for Pass 1: p1 = |K|^{-eta} = 2^{-lam}).
    - MQOM v3.0 (5-round, AES -cipherpow grinding): each repetition e derives Gamma[e] = XOF_8(com1[e])
      INDEPENDENTLY (per-execution Pass 1 cost = k * 2^{lam} for cheating k executions!), while
      Pass 2 uses Rivain 2026/1625 AES-based grinding (c=2 -> 4/3 IC factor = -0.415 bits).
    """
    keccak = ORACLE_COST_MODELS["keccak"][p.lam]
    aes = ORACLE_COST_MODELS["aes"][p.lam]
    base = NIST_BASELINES[p.lam]
    is_cipherpow = p.grinding_mode == "cipherpow"
    rivain_loss = math.log2(rivain_cipherpow_factor(2)) if is_cipherpow else 0.0

    # Per-execution Pass-1 soundness error: p1 = 1 / |K|^eta = 2^{-(eta * K_bits)}
    neg_log2_p1_single = float(p.eta * p.K_bits)
    # Per-execution Pass-2 soundness error: p2 = 2 / N -> -log2(p2) = log2(N) - 1
    neg_log2_p2_single = float(p.log2_N - 1)

    best_cl_q = math.inf
    best_cl_g = math.inf
    best_cl_k = 0
    best_q_unc = math.inf
    best_q_md64 = math.inf
    best_q_md64_k = 0
    best_q_gate_q = math.inf
    best_q_gcost = math.inf

    dq_k = maxdepth_log2 - keccak["q_depth_log2"]
    dq_aes = maxdepth_log2 - aes["q_depth_log2"]

    for k in range(p.tau + 1):
        # Pass 1 cost (always uses Keccak XOF)
        if k == 0:
            cl_p1_q = -math.inf
            q_p1_u = -math.inf
            q_p1_m = -math.inf
            q_p1_g = -math.inf
        elif p.version == "v3.0":
            # Independent per-execution batching: cheat k separate executions -> k * (1/p1) queries!
            cl_p1_q = math.log2(k) + neg_log2_p1_single
            q_p1_u = math.log2(k) + grover_work_log2(neg_log2_p1_single, None)
            q_p1_m = math.log2(k) + grover_work_log2(neg_log2_p1_single, maxdepth_log2)
            q_p1_g = math.log2(k) + grover_work_log2(neg_log2_p1_single, dq_k)
        else:
            # Shared global batching hash (MQOM v2.1): binomial tail of >= k hits out of tau
            neg_tail = -log2_binomial_tail(p.tau, k, -neg_log2_p1_single)
            cl_p1_q = neg_tail
            q_p1_u = grover_work_log2(neg_tail, None)
            q_p1_m = grover_work_log2(neg_tail, maxdepth_log2)
            q_p1_g = grover_work_log2(neg_tail, dq_k)

        # Pass 2 cost: (tau - k) remaining executions + w_grind bits
        neg_p2_raw = (p.tau - k) * neg_log2_p2_single + p.w_grind
        cl_p2_q = neg_p2_raw - rivain_loss

        cl_q = log2_sum_exp2(cl_p1_q, cl_p2_q)

        # Classical gates
        cl_p1_gates = (cl_p1_q + keccak["cl_gates_log2"]) if k > 0 else -math.inf
        if is_cipherpow:
            neg_root = (p.tau - k) * neg_log2_p2_single
            per_trial_g = log2_sum_exp2(
                p.w_grind - rivain_loss + aes["cl_gates_log2"],
                keccak["cl_gates_log2"],
            )
            cl_p2_gates = neg_root + per_trial_g
        else:
            cl_p2_gates = cl_p2_q + keccak["cl_gates_log2"]
        cl_g = log2_sum_exp2(cl_p1_gates, cl_p2_gates)

        if cl_g < best_cl_g:
            best_cl_g = cl_g
            best_cl_q = cl_q
            best_cl_k = k

        # QROM unconstrained
        q_p2_u = grover_work_log2(cl_p2_q, None)
        qu = log2_sum_exp2(q_p1_u, q_p2_u)
        if qu < best_q_unc:
            best_q_unc = qu

        # QROM MAXDEPTH=2^64 (pure query depth)
        q_p2_m = grover_work_log2(cl_p2_q, maxdepth_log2)
        qm = log2_sum_exp2(q_p1_m, q_p2_m)
        if qm < best_q_md64:
            best_q_md64 = qm
            best_q_md64_k = k

        # QROM MAXDEPTH=2^64 (gate-depth & G-cost)
        if is_cipherpow:
            # MQOM v3.0 Algorithm 9: checks Truncate_{w-1}(c0 ^ c1) == 0 with 2 parallel AES calls
            # => per-iteration success prob = 2^{-(w-1)} * (2/N)^{tau-k}; gate cost per iter = 2*G_AES
            neg_log2_p2_iter = max(0.0, neg_p2_raw - 1.0)
            q_p2_g = grover_work_log2(neg_log2_p2_iter, dq_aes)
            g_p2 = q_p2_g + aes["q_gates_log2"] + 1.0  # 2 parallel AES calls at depth d_AES
        else:
            q_p2_g = grover_work_log2(cl_p2_q, dq_k)
            g_p2 = q_p2_g + keccak["q_gates_log2"]
        g_p1 = (q_p1_g + keccak["q_gates_log2"]) if k > 0 else -math.inf
        tot_g = log2_sum_exp2(g_p1, g_p2)
        if tot_g < best_q_gcost:
            best_q_gcost = tot_g
            best_q_gate_q = log2_sum_exp2(q_p1_g, q_p2_g)

    return ForgeryComplexityReport(
        scheme=p.name,
        family=f"MQOM-{p.version}-{p.tree_mode}",
        nist_level=p.nist_level,
        lam=p.lam,
        variant=p.variant,
        grinding_mode=p.grinding_mode,
        sig_bytes=p.sig_bytes,
        classical_kz_opt_k=best_cl_k,
        classical_queries_log2=best_cl_q,
        classical_gates_log2=best_cl_g,
        classical_margin_vs_nist_bits=best_cl_g - base["cl_gates_log2"],
        qrom_unconstrained_queries_log2=best_q_unc,
        qrom_md64_kz_opt_k=best_q_md64_k,
        qrom_md64_queries_log2=best_q_md64,
        qrom_md64_gate_limited_queries_log2=best_q_gate_q,
        qrom_md64_gcost_log2=best_q_gcost,
        qrom_md64_margin_vs_jaques20_bits=best_q_gcost - base["q_gates_jaques20_md64"],
        qrom_md64_margin_vs_nist16_bits=best_q_gcost - base["q_gates_nist16_md64"],
        soundness_loss_bits=max(0.0, float(p.lam) - best_cl_q),
        notes=f"tau*(log2(N)-1)+w={p.tau*(p.log2_N-1)+p.w_grind}b; KZ k*={best_cl_k}; mode={p.grinding_mode}",
    )


def analyze_cipherpow_vs_keccak_tradeoffs(maxdepth_log2: float = 64.0) -> List[Dict[str, object]]:
    """Exact `-cipherpow` vs Keccak grinding trade-off analysis (ePrint 2026/1625).

    Compares matched Round 3 pairs (and counterfactuals) on:
    - Honest grinding CPU cycles (2*AES-NI/VAES vs Keccak-f[1600])
    - Classical forgery gate cost delta (bits)
    - QROM (MAXDEPTH=2^64) forgery G-cost delta (bits)
    - Signature size savings (bytes) enabled by higher w_pow under `-cipherpow`
    """
    rows: List[Dict[str, object]] = []

    # 1. Exact SDitH v3.0 matched Keccak vs -cipherpow pairs (Tables 4, 5, 6)
    sdith_pairs = [
        ("SDitH3-L1-gf2-short", "SDitH3-L1-gf2-short-cipherpow"),
        ("SDitH3-L1-gf2-fast", "SDitH3-L1-gf2-fast-cipherpow"),
        ("SDitH3-L3-gf2-short", "SDitH3-L3-gf2-short-cipherpow"),
        ("SDitH3-L3-gf2-fast", "SDitH3-L3-gf2-fast-cipherpow"),
        ("SDitH3-L5-gf2-short", "SDitH3-L5-gf2-short-cipherpow"),
        ("SDitH3-L5-gf2-fast", "SDitH3-L5-gf2-fast-cipherpow"),
    ]
    for k_name, c_name in sdith_pairs:
        pk = SDITH_V3_PARAMS[k_name]
        pc = SDITH_V3_PARAMS[c_name]
        rk = analyze_sdith_v3_forgery(pk, maxdepth_log2)
        rc = analyze_sdith_v3_forgery(pc, maxdepth_log2)
        aes = ORACLE_COST_MODELS["aes"][pk.lam]
        kec = ORACLE_COST_MODELS["keccak"][pk.lam]

        # Honest expected grinding work (cycles):
        # Keccak grinding: 2^{w_pow} Keccak calls
        # Cipherpow (Truncate_{w_pow-1}(c0^c1)==0): 2^{w_pow-1} iters * 2 AES calls = 2^{w_pow} AES calls + 1 XOF
        honest_keccak_grind_cyc = (2.0**pk.w_pow) * kec["aesni_cyc"]
        honest_cipher_grind_cyc = (2.0**pc.w_pow) * aes["aesni_cyc"] + kec["aesni_cyc"]

        rows.append(
            {
                "pair": f"{k_name} -> {c_name}",
                "nist_level": pk.nist_level,
                "lam": pk.lam,
                "w_keccak": pk.w_pow,
                "w_cipherpow": pc.w_pow,
                "tau_keccak": pk.tau,
                "tau_cipherpow": pc.tau,
                "sig_bytes_delta": pc.sig_bytes - pk.sig_bytes,
                "sign_mcyc_keccak": pk.sign_mcyc,
                "sign_mcyc_cipherpow": pc.sign_mcyc,
                "honest_grind_kcyc_keccak": round(honest_keccak_grind_cyc / 1e3, 2),
                "honest_grind_kcyc_cipherpow": round(honest_cipher_grind_cyc / 1e3, 2),
                "classical_gates_keccak_log2": round(rk.classical_gates_log2, 3),
                "classical_gates_cipherpow_log2": round(rc.classical_gates_log2, 3),
                "classical_gate_security_delta_bits": round(rc.classical_gates_log2 - rk.classical_gates_log2, 3),
                "qrom_md64_gcost_keccak_log2": round(rk.qrom_md64_gcost_log2, 3),
                "qrom_md64_gcost_cipherpow_log2": round(rc.qrom_md64_gcost_log2, 3),
                "qrom_md64_gcost_delta_bits": round(rc.qrom_md64_gcost_log2 - rk.qrom_md64_gcost_log2, 3),
            }
        )

    # 2. MQOM v3.0 (-cipherpow) vs counterfactual identical-parameter Keccak grinding
    for name in [
        "MQOM3-L1-gf2-shorter-ct",
        "MQOM3-L1-gf16-short-ct",
        "MQOM3-L1-gf16-fast-ct",
        "MQOM3-L3-gf2-shorter-ct",
        "MQOM3-L3-gf16-short-ct",
        "MQOM3-L5-gf2-shorter-ct",
        "MQOM3-L5-gf16-fast-ct",
    ]:
        pc = MQOM_V3_PARAMS[name]
        pk_cf = MQOMParams(
            name=name + " (Keccak-cf)",
            version=pc.version,
            nist_level=pc.nist_level,
            lam=pc.lam,
            variant=pc.variant,
            tree_mode=pc.tree_mode,
            grinding_mode="keccak",
            q=pc.q,
            m=pc.m,
            n=pc.n,
            tau=pc.tau,
            N=pc.N,
            mu=pc.mu,
            m_hat=pc.m_hat,
            eta=pc.eta,
            w_grind=pc.w_grind,
            h_B=pc.h_B,
            t_open=pc.t_open,
            pk_bytes=pc.pk_bytes,
            sk_bytes=pc.sk_bytes,
            sig_bytes=pc.sig_bytes,
            rounds=pc.rounds,
        )
        rc = analyze_mqom_forgery(pc, maxdepth_log2)
        rk = analyze_mqom_forgery(pk_cf, maxdepth_log2)
        aes = ORACLE_COST_MODELS["aes"][pc.lam]
        kec = ORACLE_COST_MODELS["keccak"][pc.lam]
        honest_k = (2.0**pc.w_grind) * kec["aesni_cyc"]
        honest_c = (2.0**pc.w_grind) * aes["aesni_cyc"] + kec["aesni_cyc"]
        rows.append(
            {
                "pair": f"{name} (Keccak-cf -> cipherpow)",
                "nist_level": pc.nist_level,
                "lam": pc.lam,
                "w_keccak": pc.w_grind,
                "w_cipherpow": pc.w_grind,
                "tau_keccak": pc.tau,
                "tau_cipherpow": pc.tau,
                "sig_bytes_delta": 0,
                "sign_mcyc_keccak": None,
                "sign_mcyc_cipherpow": pc.sign_mcyc,
                "honest_grind_kcyc_keccak": round(honest_k / 1e3, 2),
                "honest_grind_kcyc_cipherpow": round(honest_c / 1e3, 2),
                "classical_gates_keccak_log2": round(rk.classical_gates_log2, 3),
                "classical_gates_cipherpow_log2": round(rc.classical_gates_log2, 3),
                "classical_gate_security_delta_bits": round(rc.classical_gates_log2 - rk.classical_gates_log2, 3),
                "qrom_md64_gcost_keccak_log2": round(rk.qrom_md64_gcost_log2, 3),
                "qrom_md64_gcost_cipherpow_log2": round(rc.qrom_md64_gcost_log2, 3),
                "qrom_md64_gcost_delta_bits": round(rc.qrom_md64_gcost_log2 - rk.qrom_md64_gcost_log2, 3),
            }
        )

    return rows


def multicollision_log2_prob(log2_Q: float, domain_bits_S: int, mu_plus_1: int) -> float:
    """Exact log2 upper bound on probability of a (mu+1)-collision among Q samples in 2^S bins.

    Uses exact balls-into-bins union bound:
        Pr[max bin >= mu+1] <= C(Q, mu+1) * 2^{-mu * S} <= Q^{mu+1} / ((mu+1)! * 2^{mu * S})
    Clamped at 0.0 (probability 1).
    """
    if mu_plus_1 < 2:
        return 0.0
    mu = mu_plus_1 - 1
    log2_fact = math.lgamma(mu_plus_1 + 1) / math.log(2.0)
    val = mu_plus_1 * log2_Q - log2_fact - mu * domain_bits_S
    return min(0.0, val)


def multicollision_threshold_log2_Q(
    lam: int, domain_bits_S: int, mu: int, conservative_e_factor: bool = False
) -> float:
    """Minimum log2(Q_sig) for a (mu+1)-collision probability to reach 2^{-lam}.

    - Exact union bound (`conservative_e_factor=False`):
        Q^{mu+1} / ((mu+1)! * 2^{mu*S}) = 2^{-lam}
        => log2(Q) = (mu*S - lam + log2((mu+1)!)) / (mu+1)
    - MQOM v3.0 Table 22 conservative H-coefficient bound (`conservative_e_factor=True`):
        (e * Q)^{mu+1} / ((mu+1)! * 2^{mu*S}) = 2^{-lam}
        => subtracts log2(e) = 1.4427 bits (matches Table 22 within <= 0.3 bits).
    """
    log2_fact = math.lgamma(mu + 2) / math.log(2.0)
    q_log2 = (mu * domain_bits_S - lam + log2_fact) / (mu + 1)
    if conservative_e_factor:
        q_log2 -= math.log2(math.e)
    return q_log2


def max_expected_multicollision(log2_Q: float, domain_bits_S: int, prob_threshold_log2: float = -10.0) -> int:
    """Largest bin load mu such that Pr[at least one mu-collision] >= 2^{prob_threshold_log2}."""
    best = 1
    for m in range(2, 64):
        lp = multicollision_log2_prob(log2_Q, domain_bits_S, m)
        if lp >= prob_threshold_log2:
            best = m
        else:
            break
    return best


def analyze_multiuser_correlated_ggm(
    log2_U: float = 30.0,
    sigs_per_user_log2_list: Tuple[float, ...] = (0.0, 10.0, 20.0, 34.0),
) -> Dict[str, object]:
    """Comprehensive Multi-User (U = 2^30) Correlated-GGM & Salt/IV Security Degradation Analysis.

    Evaluates:
    1. MQOM v3.0 correlated-tree (-ct, S = lam - 16) vs one-tree (-ot, S = lam - 24):
       - Single-user PGOW-MQ provable reduction loss (ePrint 2026/615, Table 26): 22-79 bits.
       - Multi-user hybrid reduction loss (U = 2^30): +30 bits on non-tight reduction bound.
       - Concrete salt multicollision multi-target seed-recovery loss: log2(mu*) bits across Q_tot = U * q_u.
    2. FAEST v3.0 fixed 128-bit IV across L1/L3/L5:
       - Even at L3 (lam=192) and L5 (lam=256), iv is only 128 bits, yielding concrete birthday &
         multicollision multi-target PRG key-search loss once Q_tot >= 2^64 (unlike MQOM's lam-bit salt!).
    3. SDitH v3.0 (lam-bit salt, 16-bit tweak -> S = lam - 16, one-tree BAVC without correlated-GGM PGOW gap).
    4. MQOM v2.1 historical salt-less root-seed expansion vulnerability ([Del26], fixed in v3.0):
       - Direct multi-target root-seed loss of log2(Q_tot) bits (30 to 64 bits!).
    """
    # 1. Cross-check MQOM v3.0 Table 22
    table22_ref = [
        (128, 2, 31.1, 25.8),
        (128, 3, 51.6, 45.6),
        (128, 4, 63.9, 57.5),
        (128, 5, 72.1, 65.5),
        (192, 2, 52.5, 47.1),
        (192, 3, 83.6, 77.6),
        (256, 2, 73.8, 68.5),
    ]
    table22_check = []
    for lam, mu, ct_spec, ot_spec in table22_ref:
        ct_exact = multicollision_threshold_log2_Q(lam, lam - 16, mu, conservative_e_factor=False)
        ot_exact = multicollision_threshold_log2_Q(lam, lam - 24, mu, conservative_e_factor=False)
        ct_cons = multicollision_threshold_log2_Q(lam, lam - 16, mu, conservative_e_factor=True)
        ot_cons = multicollision_threshold_log2_Q(lam, lam - 24, mu, conservative_e_factor=True)
        table22_check.append(
            {
                "lam": lam,
                "mu": mu,
                "ct_spec": ct_spec,
                "ct_exact_union": round(ct_exact, 2),
                "ct_conservative_e": round(ct_cons, 2),
                "ot_spec": ot_spec,
                "ot_exact_union": round(ot_exact, 2),
                "ot_conservative_e": round(ot_cons, 2),
                "ct_ot_gap_spec": round(ct_spec - ot_spec, 2),
                "ct_ot_gap_formula": round(ct_exact - ot_exact, 2),
            }
        )

    # 2. Multi-user U = 2^30 scenario sweep across schemes & levels
    mu_rows = []
    configs = [
        ("MQOM3-L1-gf2-shorter-ct", 128, 112, True, (2, 1), False),
        ("MQOM3-L1-gf16-short-ct", 128, 112, True, (16, 1), False),
        ("MQOM3-L1-gf16-short-ot", 128, 104, False, None, False),
        ("MQOM3-L3-gf2-shorter-ct", 192, 176, True, (2, 3), False),
        ("MQOM3-L3-gf16-short-ct", 192, 176, True, (16, 3), False),
        ("MQOM3-L3-gf16-short-ot", 192, 168, False, None, False),
        ("MQOM3-L5-gf2-shorter-ct", 256, 240, True, (2, 5), False),
        ("MQOM3-L5-gf16-short-ct", 256, 240, True, (16, 5), False),
        ("MQOM3-L5-gf16-short-ot", 256, 232, False, None, False),
        ("MQOM2.1-L1-gf16-short-5r", 128, 112, True, (16, 1), True),
        ("SDitH3-L1-gf2-short", 128, 112, False, None, False),
        ("SDitH3-L3-gf2-short", 192, 176, False, None, False),
        ("SDitH3-L5-gf2-short", 256, 240, False, None, False),
        # FAEST v3.0 uses a fixed 128-bit IV across ALL levels L1, L3, L5!
        ("FAEST-128s (128-bit IV)", 128, 128, False, None, False),
        ("FAEST-192s (128-bit IV)", 192, 128, False, None, False),
        ("FAEST-256s (128-bit IV)", 256, 128, False, None, False),
    ]

    for label, lam, dom_S, is_ct, pgow_key, saltless_root in configs:
        pgow_info = MQOM_PGOW_REDUCTION_TABLE[pgow_key] if pgow_key else None
        su_pgow_loss = pgow_info["loss_bits"] if pgow_info else 0.0
        su_mq_bits = pgow_info["mq_bits"] if pgow_info else float(NIST_BASELINES[lam]["cl_gates_log2"])

        per_q_data = []
        for q_u_log2 in sigs_per_user_log2_list:
            q_tot_log2 = log2_U + q_u_log2
            # Concrete salt/IV multicollision (at >= 2^-10 occurrence prob, and at NIST 2^-lam security threshold)
            mu_likely = max_expected_multicollision(q_tot_log2, dom_S, prob_threshold_log2=-1.0)
            mu_nist = max_expected_multicollision(q_tot_log2, dom_S, prob_threshold_log2=-float(lam))
            salt_loss_likely = math.log2(mu_likely)
            salt_loss_nist = math.log2(mu_nist)
            # Pairwise collision probability
            p_pair_log2 = multicollision_log2_prob(q_tot_log2, dom_S, 2)

            # Concrete attack loss on symmetric GGM/PRG layer
            if saltless_root:
                concrete_sym_loss = min(float(lam), q_tot_log2)
            else:
                concrete_sym_loss = salt_loss_likely

            # Provable MU-EUF-CMA reduction bound (hybrid factor U + PGOW-MQ loss + salt loss)
            provable_mu_loss = (log2_U if is_ct else 0.0) + su_pgow_loss + salt_loss_nist
            # Note: even tight MU reductions without PK-blinded attacks still pay salt multicollision loss,
            # while generic hybrid reduction to OWF/MQ/RSD adds log2(U) unless multi-instance tight.
            per_q_data.append(
                {
                    "log2_q_per_user": q_u_log2,
                    "log2_Q_tot": q_tot_log2,
                    "log2_p_pair_collision": round(p_pair_log2, 2),
                    "mu_likely_p_ge_half": mu_likely,
                    "mu_nist_2_minus_lam": mu_nist,
                    "concrete_sym_loss_bits": round(concrete_sym_loss, 3),
                    "concrete_eff_sym_bits": round(lam - concrete_sym_loss, 3),
                    "nist_bound_salt_loss_bits": round(salt_loss_nist, 3),
                    "provable_mu_pgow_bound_bits": round(su_mq_bits - provable_mu_loss, 2) if is_ct else None,
                }
            )

        mu_rows.append(
            {
                "scheme": label,
                "lam": lam,
                "salt_or_iv_domain_bits": dom_S,
                "is_correlated_ggm": is_ct,
                "saltless_root_bug_del26": saltless_root,
                "su_pgow_reduction_loss_bits": su_pgow_loss,
                "mu_hybrid_loss_bits": log2_U if is_ct else 0.0,
                "scenarios": per_q_data,
            }
        )

    return {
        "U_log2": log2_U,
        "table22_verification": table22_check,
        "multiuser_degradation": mu_rows,
    }


def simulate_bavc_topen_acceptance(
    tau: int, n_leaves_per_tree: int, t_open: int, trials: int = 20000, seed: int = 42
) -> Dict[str, float]:
    """Monte Carlo verification of BAVC one-tree opening-size distribution and T_open acceptance rate.

    Uses the exact binary tree structure of FAEST v3.0 / SDitH v3.0 / MQOM v3.0-ot where tau
    unopened leaves are placed across a global binary tree of height H = ceil(log2(tau * N))
    with interleaved leaf positions pos(e, j) = j * tau + e (matching BAVC.PosInTree).
    """
    import random

    rng = random.Random(seed)
    L = tau * n_leaves_per_tree
    # Exact binary heap of L leaves (1-indexed: root=1, internal=1..L-1, leaves=L..2L-1)
    # Matching FAEST v3.0 BAVC.PosInTree / SDitH v3.0 / MQOM v3.0 OT (no phantom empty subtrees!)
    accepted = 0
    total_nodes = 0
    for _ in range(trials):
        hidden = set()
        for e in range(tau):
            j = rng.randrange(n_leaves_per_tree)
            idx = L + j * tau + e
            while idx >= 1:
                if idx in hidden:
                    break
                hidden.add(idx)
                idx >>= 1
        # Exact revealed sibling count: |hidden| - 2*tau + 1 (MQOM v3.0 Algorithm 27)
        size = len(hidden) - 2 * tau + 1
        total_nodes += size
        if size <= t_open:
            accepted += 1

    p_acc = accepted / trials
    mean_nodes = total_nodes / trials
    return {
        "tau": tau,
        "N": n_leaves_per_tree,
        "T_open": t_open,
        "trials": trials,
        "mean_opening_nodes": round(mean_nodes, 2),
        "acceptance_prob": round(p_acc, 4),
        "expected_retries_factor": round(1.0 / p_acc, 3) if p_acc > 0 else math.inf,
        "soundness_bonus_bits": round(-math.log2(p_acc), 3) if p_acc > 0 else math.inf,
    }


def simulate_faest_topen_acceptance(
    p: FAESTv3Params, trials: int = 8000, seed: int = 42
) -> Dict[str, object]:
    """Exact BAVC.PosInTree heap simulation for FAEST v3.0 heterogeneous small-VOLE sizes (tau1*2^k + tau0*2^{k-1})."""
    import random

    rng = random.Random(seed)
    L = p.total_leaves_L
    half_span = p.tau * (1 << (p.k - 1))
    accepted = 0
    total_nodes = 0
    for _ in range(trials):
        hidden = set()
        for i in range(p.tau):
            ni = 1 << (p.k if i < p.tau1 else p.k - 1)
            j = rng.randrange(ni)
            if j < (1 << (p.k - 1)):
                idx = L + p.tau * j + i
            else:
                idx = L + half_span + p.tau1 * (j - (1 << (p.k - 1))) + i
            while idx >= 1:
                if idx in hidden:
                    break
                hidden.add(idx)
                idx >>= 1
        size = len(hidden) - 2 * p.tau + 1
        total_nodes += size
        if size <= p.t_open:
            accepted += 1
    p_acc = accepted / trials
    return {
        "scheme": p.name,
        "L": L,
        "tau": p.tau,
        "k": p.k,
        "T_open": p.t_open,
        "trials": trials,
        "mean_opening_nodes": round(total_nodes / trials, 2),
        "acceptance_prob": round(p_acc, 4),
        "soundness_bonus_bits": round(-math.log2(p_acc), 3) if p_acc > 0 else math.inf,
    }


def run_full_cryptanalysis_suite(maxdepth_log2: float = 64.0) -> Dict[str, object]:
    """Run all Objective 1 cryptanalyses across FAEST v3.0, SDitH v3.0, MQOM v3.0, and MQOM v2.1."""
    faest_reports = [analyze_faest_v3_forgery(p, maxdepth_log2) for p in FAEST_V3_PARAMS.values()]
    sdith_reports = [analyze_sdith_v3_forgery(p, maxdepth_log2) for p in SDITH_V3_PARAMS.values()]
    sdith_tcith_reports = [analyze_sdith_v3_forgery(p, maxdepth_log2) for p in SDITH_V3_TCITH_PARAMS.values()]
    mqom3_reports = [analyze_mqom_forgery(p, maxdepth_log2) for p in MQOM_V3_PARAMS.values()]
    mqom21_reports = [analyze_mqom_forgery(p, maxdepth_log2) for p in MQOM_V21_PARAMS.values()]

    cipherpow_tradeoffs = analyze_cipherpow_vs_keccak_tradeoffs(maxdepth_log2)
    multiuser_ggm = analyze_multiuser_correlated_ggm(log2_U=30.0)

    # Sample BAVC T_open acceptance checks for representative Round 3 instances
    bavc_checks = [
        simulate_bavc_topen_acceptance(11, 2048, 109, trials=8000, seed=101),  # SDitH3-L1-short
        simulate_bavc_topen_acceptance(18, 128, 107, trials=8000, seed=102),   # SDitH3-L1-fast
        simulate_bavc_topen_acceptance(17, 256, 119, trials=8000, seed=103),   # MQOM3-L1-gf16-fast-ot
        simulate_bavc_topen_acceptance(10, 8192, 110, trials=8000, seed=104),  # MQOM3-L1-gf2-shorter-ot
    ]
    faest_topen_checks = [
        simulate_faest_topen_acceptance(FAEST_V3_PARAMS[nm], trials=8000, seed=200 + i)
        for i, nm in enumerate(
            ["FAEST-128s", "FAEST-128f", "FAEST-192s", "FAEST-192f", "FAEST-256s", "FAEST-256f"]
        )
    ]

    return {
        "maxdepth_log2": maxdepth_log2,
        "faest_v3": [r.__dict__ for r in faest_reports],
        "sdith_v3": [r.__dict__ for r in sdith_reports],
        "sdith_v3_tcith": [r.__dict__ for r in sdith_tcith_reports],
        "mqom_v3": [r.__dict__ for r in mqom3_reports],
        "mqom_v21": [r.__dict__ for r in mqom21_reports],
        "cipherpow_vs_keccak": cipherpow_tradeoffs,
        "multiuser_correlated_ggm": multiuser_ggm,
        "bavc_topen_checks": bavc_checks,
        "faest_topen_checks": faest_topen_checks,
    }
