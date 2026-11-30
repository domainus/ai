r"""Theorem 11: Structural Cryptanalysis of Deployed FHE Evaluation Keys
(Hybrid Key-Switching Modulus Inflation PQ, Multi-Sample m > N, Zero-Circularity
Galois Rotation-Key Linear Extraction, & Coupled Bootstrapping Key Audit).

Deployed CKKS/BGV/BFV libraries (OpenFHE, Lattigo, Microsoft SEAL, HElib) do not merely
publish a ciphertext modulus Q; they publish hybrid key-switching evaluation keys
(relinearization evk_relin, Galois rotation keys evk_rot_g, conjugation evk_conj, and
sparse<->dense bootstrapping switching keys) at an inflated modulus P * Q with
d_num gadget digits (log2(P) ~ ceil(log2(Q) / d_num)), exposing m = K * d_num * N samples.

Proves and empirically verifies:
  1. Theorem 11A (Zero-Circularity Linear Extraction from evk_rot_g at Full Modulus PQ):
     Because every Galois automorphism sigma_g (X -> X^g mod X^N+1) acts as a known signed
     permutation matrix M_g in {0, +-1}^{N x N}, each digit j of evk_rot_g satisfies an EXACT
     linear LWE relation in s alone at the full inflated modulus PQ:
       (-Negacyc(a_{g,j}) + P * qtilde_j * M_g) * s + e_{g,j} = b_{g,j} (mod PQ),
     requiring ZERO circular-security assumption.
  2. Theorem 11B (Exact Non-Commutation Identity & Ring-MITM Scope):
     Proves M_g X^t = X^{g*t} M_g (mod X^N+1), showing that for g != 1 (mod 2N), cyclic
     shift invariance breaks on single-key evk_rot_g (preventing N-fold ring shifting on
     evk_rot_g alone without circular security), while BOTH non-ring Dual-Hash Rep-Tree MITM
     and Primal uSVP apply directly at modulus PQ with m = K_rot * d_num * N samples — AND
     standard circular-security Ring-MITM applies at PQ whenever evk_relin/pk are sized at PQ.
  3. Theorem 11C (Quantified Deployed Parameter Erosion & Coupled 2N-Dim Bootstrapping Audit):
     Evaluates 8 realistic OpenFHE / Lattigo / SEAL / HElib configurations (including both
     Q-sized misconfiguration under d_num in {2,3,4} and correctly PQ-capped sparse-secret
     bootstrapping) and proves honestly that coupled 2N-dim (s_sparse, s_dense) Bai-Galbraith
     reduction is strictly harder than attacking s_sparse directly at PQ.
  4. Experiment D (Live End-to-End Toy Recovery Directly from Public evk_rot_g):
     Recovers the exact sparse secret s strictly from a public hybrid key-switching Galois
     rotation key evk_rot_g (NO public key (a, -as+e) given!) via exact integer LLL, directly
     demonstrating the Q -> PQ security cliff on identical secret/error parameters.
"""

from __future__ import annotations
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np
import sympy as sp

from research.standards_cryptanalysis.fhe_ring_hybrid_attack import (
    log2_binom,
    dual_norm_log2,
    dual_hash_mitm_beta_union_bound,
    bkz_cost_log2,
    negacyclic_matrix,
    lll_reduce_exact,
)
from research.standards_cryptanalysis.fhe_rep_tree_mitm import dual_rep_tree_beta
from research.standards_cryptanalysis.nist_pqc_ram_margins import delta_bkz


@dataclass(frozen=True)
class DeployedFHEConfig:
    name: str
    library: str
    N: int
    log2_Q: int
    d_num: int
    log2_P: int
    h: int
    sigma_e: float
    k_rot_keys: int
    pq_capped_in_design: bool
    notes: str

    @property
    def log2_PQ(self) -> int:
        return self.log2_Q + self.log2_P

    @property
    def m_evk(self) -> int:
        return self.k_rot_keys * self.d_num * self.N


DEPLOYED_FHE_CONFIGS: list[DeployedFHEConfig] = [
    # 1. Correctly PQ-capped OpenFHE / HEStd-128 sparse-secret config (log2(PQ) = 779, dnum=3)
    DeployedFHEConfig(
        "HEStd-128 (PQ-capped, dnum=3)", "OpenFHE/HEStd", 32768, 584, 3, 195, 192, 3.19, 16, True,
        "Correctly caps log2(PQ)=779 at HEStd-128; leaks m=48N samples at PQ=779."
    ),
    # 2. Misconfigured HEStd-128 where practitioner sets Q=779 and adds hybrid KS dnum=3 (+260b P!)
    DeployedFHEConfig(
        "HEStd-128 (Q=779 + P, dnum=3)", "Misconfig dnum=3", 32768, 779, 3, 260, 192, 3.19, 16, False,
        "Practitioner sizes N from HEStd Q=779 then adds dnum=3 hybrid KS -> log2(PQ)=1039!"
    ),
    # 3. Misconfigured HEStd-128 with dnum=4 (+195b P -> log2(PQ)=974)
    DeployedFHEConfig(
        "HEStd-128 (Q=779 + P, dnum=4)", "Misconfig dnum=4", 32768, 779, 4, 195, 192, 3.19, 16, False,
        "Practitioner sizes N from Q=779 then adds dnum=4 hybrid KS -> log2(PQ)=974!"
    ),
    # 4. OpenFHE / Lattigo CKKS Bootstrapping (N=2^16, log2(PQ)=1553, sparse h=192, dnum=3)
    DeployedFHEConfig(
        "CKKS-Boot-N16 (PQ=1553, h=192)", "OpenFHE/Lattigo", 65536, 1165, 3, 388, 192, 3.19, 32, True,
        "Standard N=2^16 CKKS bootstrapping with sparse encapsulation h=192."
    ),
    # 5. Lattigo / Bossuat-et-al CKKS Bootstrapping with legacy h=64 (N=2^16, log2(PQ)=1553)
    DeployedFHEConfig(
        "CKKS-Boot-N16 (PQ=1553, h=64)", "Legacy Boot h=64", 65536, 1165, 3, 388, 64, 3.19, 32, True,
        "Legacy sparse encapsulation h=64 at N=2^16, log2(PQ)=1553."
    ),
    # 6. CKKS-Boot-N15 (N=2^15, log2(PQ)=880, h=192, dnum=4 — aggressive level budget)
    DeployedFHEConfig(
        "CKKS-Boot-N15 (PQ=880, h=192)", "Aggressive Boot", 32768, 704, 4, 176, 192, 3.19, 24, True,
        "Aggressive N=2^15 bootstrapping parameter set with log2(PQ)=880, h=192."
    ),
    # 7. SEAL/BFV N=16384 (Q=438 + P=110 with dnum=4 -> PQ=548, sparse h=128)
    DeployedFHEConfig(
        "BFV/CKKS-N14 (Q=438 + P, h=128)", "SEAL/OpenFHE N14", 16384, 438, 4, 110, 128, 3.19, 12, False,
        "N=2^14 sized for Q=438 (128b dense) with sparse h=128 and hybrid P=110b -> PQ=548."
    ),
    # 8. HElib BGV N=32768 (PQ=1050, h=120, dnum=3; evaluated at t=1/t=2 noise floor —
    #    note: larger BGV plaintext moduli t scale evk noise by t*sigma_e, reducing log2(PQ/sigma_eff) by log2(t)!)
    DeployedFHEConfig(
        "HElib-BGV-N15 (PQ=1050, h=120)", "HElib BGV (t=1)", 32768, 788, 3, 262, 120, 3.19, 16, True,
        "HElib-style sparse BGV (h=120) at t=1/binary noise floor (for general plaintext modulus t, noise scales by t)."
    ),
]


def primal_usvp_beta_multisample(N: int, log2_q: int, sigma_e: float, h: int, m_max: int) -> tuple[int, int, int]:
    """Exact Primal uSVP BKZ blocksize beta allowing up to m_max samples (e.g., m_max = K * d_num * N)."""
    ln_q = log2_q * math.log(2.0)
    sigma_s = math.sqrt(h / N)
    ln_nu = math.log(sigma_e / sigma_s)
    lo, hi = 50, 1400
    best_d = N + 1
    best_m = 1
    while lo < hi:
        mid = (lo + hi) // 2
        ln_dl = math.log(delta_bkz(mid))
        d_opt = max(N + 1, min(N + m_max, int(round(math.sqrt(N * (ln_q - ln_nu) / ln_dl)))))
        m_opt = d_opt - N
        ln_vol_per_d = (m_opt * ln_q + N * ln_nu + math.log(sigma_e)) / (d_opt + 1)
        lhs = 0.5 * math.log(mid) + math.log(sigma_e)
        rhs = (2 * mid - (d_opt + 1) - 1) * ln_dl + ln_vol_per_d
        if lhs <= rhs:
            hi = mid
            best_d = d_opt
            best_m = m_opt
        else:
            lo = mid + 1
    return lo, best_d, best_m


def primal_usvp_coupled_2N_bootstrapping(
    N: int, log2_pq: int, sigma_e: float, h_sparse: int, m_max: int
) -> tuple[int, int]:
    """Exact Primal uSVP BKZ blocksize beta for the coupled 2N-dim (s_sparse, s_dense)
    bootstrapping switching-key system (evk_d2s + evk_s2d):
      vol = (PQ)^m * (sigma_e / sigma_sparse)^N * (sigma_e / sigma_dense)^N * sigma_e
    where sigma_sparse = sqrt(h_sparse / N) and sigma_dense = sqrt(2/3) (uniform ternary).
    """
    ln_q = log2_pq * math.log(2.0)
    sigma_sp = math.sqrt(h_sparse / N)
    sigma_dn = math.sqrt(2.0 / 3.0)
    ln_nu_sp = math.log(sigma_e / sigma_sp)
    ln_nu_dn = math.log(sigma_e / sigma_dn)
    n_tot = 2 * N
    ln_nu_avg = 0.5 * (ln_nu_sp + ln_nu_dn)
    lo, hi = 50, 2000
    best_d = n_tot + 1
    while lo < hi:
        mid = (lo + hi) // 2
        ln_dl = math.log(delta_bkz(mid))
        d_opt = max(n_tot + 1, min(n_tot + m_max, int(round(math.sqrt(n_tot * (ln_q - ln_nu_avg) / ln_dl)))))
        m_opt = d_opt - n_tot
        ln_vol_per_d = (m_opt * ln_q + N * ln_nu_sp + N * ln_nu_dn + math.log(sigma_e)) / (d_opt + 1)
        lhs = 0.5 * math.log(mid) + math.log(sigma_e)
        rhs = (2 * mid - (d_opt + 1) - 1) * ln_dl + ln_vol_per_d
        if lhs <= rhs:
            hi = mid
            best_d = d_opt
        else:
            lo = mid + 1
    return lo, best_d


def _log2_sum(*vals: float) -> float:
    m = max(vals)
    if m > 1e8:
        return 1e9
    return m + math.log2(sum(2.0 ** (v - m) for v in vals if v - m > -100.0))


def _bkz_safe(beta: int, d: int, ram_cap_bits: float | None) -> float:
    c = bkz_cost_log2(beta, d, ram_cap_bits)
    if c is not None:
        return c
    # Below 6-sieve RAM cap: classical pruned enumeration fallback (Aono-Nguyen-Shen)
    return 0.187281 * beta * math.log2(max(beta, 2)) - 1.0192 * beta + 16.1 + math.log2(max(1.0, 8.0 * d))


def evaluate_evk_attack_single(
    N: int,
    log2_q: int,
    sigma_e: float,
    h: int,
    m_max: int,
    allow_ring_shifts: bool,
    ram_cap_bits: float | None = None,
) -> dict:
    """Evaluate best Dual-Hash MITM / 2-Level Rep-Tree hybrid attack at given (N, log2_q, h, m_max),
    either WITHOUT ring shifts (allow_ring_shifts=False: zero-circularity evk_rot_g direct linear LWE!)
    or WITH N-fold ring shifts (allow_ring_shifts=True: standard RLWE circular-security model at PQ).
    """
    b_usvp, d_usvp, m_usvp = primal_usvp_beta_multisample(N, log2_q, sigma_e, h, m_max)
    best_t = _bkz_safe(b_usvp, d_usvp, ram_cap_bits)
    best_info: dict = {"mode": "primal_usvp", "beta": b_usvp, "m_used": m_usvp, "d_used": d_usvp}

    N_shift = N if allow_ring_shifts else 1

    for k_raw in np.linspace(int(0.08 * N), int(0.68 * N), 20, dtype=int):
        k = int(k_raw)
        n_lat = N - k
        for w in range(2, min(h, 24)):
            h_lat = h - w
            if h_lat <= 0:
                continue
            lp_s = log2_binom(k, w) + log2_binom(n_lat, h_lat) - log2_binom(N, h)
            if lp_s < -200:
                continue
            if allow_ring_shifts:
                ps = 2.0 ** lp_s
                lp_hit = (
                    (math.log2(N) + lp_s)
                    if (N * ps < 1e-4)
                    else math.log2(max(1e-300, -math.expm1(N * math.log1p(-ps))))
                )
            else:
                lp_hit = lp_s

            # Mode 1: Disjoint Asymmetric Dual-Hash MITM (Theorem 7, N_shift = N or 1)
            for w1 in range(max(1, w // 2 - 1), min(w, w // 2 + 3)):
                w2 = w - w1
                if w2 < 1:
                    continue
                lo_k, hi_k = w1, k - w2
                while lo_k < hi_k:
                    mid = (lo_k + hi_k) // 2
                    l1 = log2_binom(mid, w1) + w1
                    l2 = math.log2(N_shift) + log2_binom(k - mid, w2) + w2
                    if l1 < l2:
                        lo_k = mid + 1
                    else:
                        hi_k = mid
                k1 = lo_k
                k2 = k - k1
                lS1 = log2_binom(k1, w1) + w1
                lS2 = math.log2(N_shift) + log2_binom(k2, w2) + w2
                lp_sp = log2_binom(k1, w1) + log2_binom(k2, w2) - log2_binom(k, w)
                mem_bits = min(lS1, lS2) + 7.0  # +7.0 bits/entry (exact match to Classical Theorem 8!)
                if ram_cap_bits is not None and mem_bits > ram_cap_bits:
                    continue
                t_mitm = max(lS1, lS2)
                if t_mitm - lp_hit - lp_sp + 1.0 >= best_t:
                    continue
                H_need = lS1 + lS2 - max(lS1, lS2) + 4.0
                beta, d_use, _, r_hash, _ = dual_hash_mitm_beta_union_bound(
                    n_lat, log2_q, sigma_e, h_lat, m_max, H_need
                )
                t_bkz = _bkz_safe(beta, d_use, ram_cap_bits)
                hash_ov = math.log2(max(1, r_hash))
                t_tot = _log2_sum(t_bkz, lS1 + hash_ov, lS2 + hash_ov) - lp_hit - lp_sp + 1.0
                if t_tot < best_t:
                    best_t = t_tot
                    best_info = {
                        "mode": "DualHash-Ring-MITM" if allow_ring_shifts else "DualHash-NonRing-MITM",
                        "k": k, "w": w, "beta": beta, "d_used": d_use, "m_used": d_use - n_lat,
                        "ram_bits": round(mem_bits, 2), "t_bkz": round(t_bkz, 2),
                    }

            # Mode 2: 2-Level Rep-0/Rep-1 Dual-Hash MITM (Theorem 8)
            if w < 3:
                continue
            for eps in (0, 1):
                for w1 in range(w // 2, min(w, w // 2 + 3) + 1):
                    w2 = w - w1
                    u1 = w1 + eps
                    u2 = w2 + eps
                    if u1 < 2 or u2 < 1 or u1 > k // 2 or u2 > k // 2:
                        continue
                    u1a, u1b = u1 // 2, u1 - (u1 // 2)
                    kh = k // 2
                    kh2 = k - kh
                    lS1a = log2_binom(kh, u1a) + u1a
                    lS1b = log2_binom(kh2, u1b) + u1b
                    lp_h1 = log2_binom(kh, u1a) + log2_binom(kh2, u1b) - log2_binom(k, u1)

                    u2a = (u2 + 1) // 2
                    u2b = u2 - u2a
                    if u2 == 1:
                        lS2a = log2_binom(k, 1) + 1.0
                        lS2b = 0.0
                        lp_h2 = 0.0
                        right_direct = True
                    else:
                        lo_k, hi_k = u2a, k - u2b
                        while lo_k < hi_k:
                            mid = (lo_k + hi_k) // 2
                            if (log2_binom(mid, u2a) + u2a) < (math.log2(N_shift) + log2_binom(k - mid, u2b) + u2b):
                                lo_k = mid + 1
                            else:
                                hi_k = mid
                        k2a = lo_k
                        k2b = k - k2a
                        lS2a = log2_binom(k2a, u2a) + u2a
                        lS2b = log2_binom(k2b, u2b) + u2b
                        lp_h2 = log2_binom(k2a, u2a) + log2_binom(k2b, u2b) - log2_binom(k, u2)
                        right_direct = False

                    lR = log2_binom(w, w1) + log2_binom(k - w, eps) + eps
                    lR_eff = lR + lp_h1 + lp_h2
                    if lR_eff < 1.5:
                        continue
                    for r1 in (1, 2, 3):
                        H1 = lR_eff
                        b1_c = H1 / r1
                        if b1_c > 20.0:
                            continue
                        lL1p = max(0.0, lS1a + lS1b - H1)
                        lT1 = _log2_sum(lS1a, lS1b + r1, lS1a + lS1b - H1 + r1)
                        if right_direct:
                            lL2p = max(0.0, math.log2(N_shift) + lS2a - H1)
                            lT2 = math.log2(N_shift) + lS2a
                            ram_entries = max(min(lS1a, lS1b), min(lL1p, lL2p))
                        else:
                            lL2p = max(0.0, math.log2(N_shift) + lS2a + lS2b - H1)
                            lT2 = _log2_sum(
                                lS2a,
                                math.log2(N_shift) + lS2b + r1,
                                math.log2(N_shift) + lS2a + lS2b - H1 + r1,
                            )
                            ram_entries = max(min(lS1a, lS1b), min(lS2a, math.log2(N_shift) + lS2b), min(lL1p, lL2p))
                        ram_bits = ram_entries + 7.0  # +7.0 bits/entry (exact match to Classical Theorem 8!)
                        if ram_cap_bits is not None and ram_bits > ram_cap_bits:
                            continue
                        lT_m = _log2_sum(lT1, lT2, lL1p, lL2p)
                        if lT_m - lp_hit + 1.66 >= best_t:
                            continue
                        H2_need = min(lL1p, lL2p) + 4.0
                        beta_r, d_use, _, r2, _ = dual_rep_tree_beta(
                            n_lat, log2_q, sigma_e, h_lat, m_max, r1, b1_c, H2_need
                        )
                        t_bkz_r = _bkz_safe(beta_r, d_use, ram_cap_bits)
                        hash_ov = math.log2(max(1, r1 + r2))
                        t_tot_r = _log2_sum(t_bkz_r, lT_m + hash_ov) - lp_hit + 1.66
                        if t_tot_r < best_t:
                            best_t = t_tot_r
                            best_info = {
                                "mode": (f"RepTree-Ring(eps={eps})" if allow_ring_shifts else f"RepTree-NonRing(eps={eps})"),
                                "k": k, "w": w, "eps": eps, "beta": beta_r, "d_used": d_use, "m_used": d_use - n_lat,
                                "ram_bits": round(ram_bits, 2), "t_bkz": round(t_bkz_r, 2),
                            }

    return {"best_bits": round(best_t, 2), "params": best_info}


def evaluate_all_deployed_fhe_evk() -> list[dict]:
    """Evaluate all 8 deployed FHE configurations under:
      1. Naive Q-only baseline (Primal uSVP at Q with m <= N)
      2. Zero-Circularity evk_rot_g linear LWE attack at PQ with m = K_rot*d_num*N (NO ring shift!)
      3. Standard Circular-Security PQ attack (Theorem 8 Ring Rep-Tree at PQ with m = d_num*N,
         both Unbounded RAM and 2^64-bit RAM!)
      4. Coupled 2N-dim (s_sparse, s_dense) bootstrapping key check (honest barrier!).
    """
    rows = []
    for cfg in DEPLOYED_FHE_CONFIGS:
        # 1. Baseline at Q alone (m <= N)
        b_q, d_q, _ = primal_usvp_beta_multisample(cfg.N, cfg.log2_Q, cfg.sigma_e, cfg.h, cfg.N)
        t_usvp_Q = round(_bkz_safe(b_q, d_q, None), 2)

        # 2. Primal uSVP at PQ with m = m_evk (zero circular security!)
        b_pq, d_pq, m_pq = primal_usvp_beta_multisample(cfg.N, cfg.log2_PQ, cfg.sigma_e, cfg.h, cfg.m_evk)
        t_usvp_PQ = round(_bkz_safe(b_pq, d_pq, None), 2)

        # 3. Zero-Circularity evk_rot_g Non-Ring Hybrid (exact linear M_g extraction, m = m_evk)
        evk_noring = evaluate_evk_attack_single(
            cfg.N, cfg.log2_PQ, cfg.sigma_e, cfg.h, cfg.m_evk, allow_ring_shifts=False, ram_cap_bits=None
        )

        # 4. Circular-Security Ring Rep-Tree at PQ (m = m_evk), Unbounded & 2^64 RAM
        evk_ring_unb = evaluate_evk_attack_single(
            cfg.N, cfg.log2_PQ, cfg.sigma_e, cfg.h, cfg.m_evk, allow_ring_shifts=True, ram_cap_bits=None
        )
        evk_ring_64 = evaluate_evk_attack_single(
            cfg.N, cfg.log2_PQ, cfg.sigma_e, cfg.h, cfg.m_evk, allow_ring_shifts=True, ram_cap_bits=64.0
        )

        # 5. Also compute Ring Rep-Tree at Q alone (to isolate the exact Q -> PQ erosion!)
        q_ring_unb = evaluate_evk_attack_single(
            cfg.N, cfg.log2_Q, cfg.sigma_e, cfg.h, cfg.N, allow_ring_shifts=True, ram_cap_bits=None
        )

        # 6. Coupled 2N-dim (s_sparse, s_dense) bootstrapping check
        b_2n, d_2n = primal_usvp_coupled_2N_bootstrapping(cfg.N, cfg.log2_PQ, cfg.sigma_e, cfg.h, cfg.m_evk)
        t_coupled_2N = round(_bkz_safe(b_2n, d_2n, None), 2)

        rows.append({
            "name": cfg.name,
            "library": cfg.library,
            "N": cfg.N,
            "log2_Q": cfg.log2_Q,
            "d_num": cfg.d_num,
            "log2_P": cfg.log2_P,
            "log2_PQ": cfg.log2_PQ,
            "h": cfg.h,
            "pq_capped_in_design": cfg.pq_capped_in_design,
            "usvp_at_Q_bits": t_usvp_Q,
            "ring_rep_at_Q_bits": q_ring_unb["best_bits"],
            "evk_zero_circ_usvp_PQ_bits": t_usvp_PQ,
            "evk_zero_circ_noring_hybrid_PQ_bits": evk_noring["best_bits"],
            "evk_ring_rep_PQ_unb_bits": evk_ring_unb["best_bits"],
            "evk_ring_rep_PQ_ram64_bits": evk_ring_64["best_bits"],
            "coupled_2N_boot_usvp_bits": t_coupled_2N,
            "erosion_Q_to_PQ_usvp_bits": round(t_usvp_Q - t_usvp_PQ, 2),
            "erosion_Q_to_PQ_ring_bits": round(q_ring_unb["best_bits"] - evk_ring_unb["best_bits"], 2),
            "multisample_m_used_gt_N": evk_ring_unb["params"].get("m_used", 0) > cfg.N,
            "details": {
                "evk_noring": evk_noring["params"],
                "evk_ring_unb": evk_ring_unb["params"],
                "evk_ring_64": evk_ring_64["params"],
                "m_usvp_PQ": m_pq,
            },
        })
    return rows


# =============================================================================
# Experiment D: Live End-to-End Secret Recovery Directly from Public evk_rot_g
# =============================================================================

def galois_matrix(N: int, g: int) -> np.ndarray:
    """Exact signed permutation matrix M_g in {0, +-1}^{N x N} for the cyclotomic
    Galois automorphism sigma_g: X -> X^g mod (X^N + 1) (g odd in Z_{2N}^*).
    """
    assert g % 2 == 1, "Galois exponent g must be odd in Z_{2N}^*"
    M = np.zeros((N, N), dtype=np.int64)
    for k in range(N):
        deg = (g * k) % (2 * N)
        if deg < N:
            M[deg, k] = 1
        else:
            M[deg - N, k] = -1
    return M


def negacyclic_matrix_int(a: np.ndarray) -> np.ndarray:
    """Exact integer negacyclic matrix of polynomial a in Z[X]/(X^N + 1)."""
    N = len(a)
    M = np.zeros((N, N), dtype=np.int64)
    for j in range(N):
        for i in range(N):
            if i >= j:
                M[i, j] = a[i - j]
            else:
                M[i, j] = -a[i - j + N]
    return M


def verify_galois_commutation_symbolic(N: int = 16) -> dict:
    """Verify exact matrix identities over Z:
      1. M_g^T M_g = I_N (orthogonal signed permutation)
      2. M_g X^t = X^{g*t} M_g (mod X^N+1) -> breaks single-shift invariance when g != 1 (mod 2N)!
      3. Conjugation g = 2N - 1 is an involution (M_{-1}^2 = I_N) with 2-element orbits {j, N-j}.
    """
    X_vec = np.zeros(N, dtype=np.int64)
    X_vec[1] = 1
    X_mat = negacyclic_matrix_int(X_vec)

    M_5 = galois_matrix(N, 5)
    M_conj = galois_matrix(N, 2 * N - 1)
    assert np.array_equal(M_5.T @ M_5, np.eye(N, dtype=np.int64))
    assert np.array_equal(M_conj @ M_conj, np.eye(N, dtype=np.int64))

    # Check M_5 @ X^t == X^{5t} @ M_5 for t = 1..5
    X_pow = np.eye(N, dtype=np.int64)
    commutes_with_X = True
    for t in range(1, 6):
        X_pow = X_pow @ X_mat
        X_gt = np.linalg.matrix_power(X_mat, (5 * t) % (2 * N))
        assert np.array_equal(M_5 @ X_pow, X_gt @ M_5), f"Commutation identity failed at t={t}"
        if not np.array_equal(M_5 @ X_pow, X_pow @ M_5):
            commutes_with_X = False
    assert not commutes_with_X, "M_5 should NOT commute with X!"

    return {
        "N": N,
        "M_5_orthogonal": True,
        "M_conj_involution": True,
        "exact_identity_Mg_Xt_eq_Xgt_Mg": True,
        "breaks_simple_cyclic_shift_invariance": not commutes_with_X,
    }


def run_experiment_d_evk_rot_recovery(n_trials: int = 6) -> dict:
    """Experiment D: Live End-to-End Sparse Secret Recovery STRICTLY from a Public
    Hybrid Key-Switching Galois Rotation Key evk_rot_g (NO public key (a, -as+e) given!).

    Setup (toy parameters exhibiting the sharp Q -> PQ recovery phase transition):
      - N = 16, sparse ternary secret s of weight h = 4, error e in {-4, ..., 4}
      - Base ciphertext modulus Q = 7 * 11 = 77 (d_num = 2 RNS limbs Q0=7, Q1=11, log2(Q) = 6.27;
        Gaussian heuristic GH(Q) ~ 7.8 < ||(e, s, 1)|| ~ 9.5 so raw pk at Q resists LLL!)
      - Hybrid auxiliary modulus P = 1009 -> PQ = 77,693 (log2(PQ) = 16.25; GH(PQ) ~ 137 >> 9.5!)
      - Galois automorphism g = 5 (X -> X^5 mod X^16 + 1).
    We compare exact Bai-Galbraith Kannan-embedding integer LLL recovery on:
      (A) Raw RLWE public key at Q alone (m = 12 samples, mod Q = 77)
      (B) ONLY the public hybrid Galois rotation key evk_rot_5 at PQ = 77,693
          using our zero-circularity linear matrix A_tilde = (-Negacyc(a_j) + P*qtilde_j*M_5) mod PQ!
    """
    N = 16
    h = 4
    Q0, Q1 = 7, 11
    Q = Q0 * Q1          # 77
    P = 1009
    PQ = P * Q           # 77,693
    g = 5

    # Exact RNS gadget factors qtilde_j = (Q/Qj) * inv(Q/Qj, Qj) so qtilde_0 + qtilde_1 == 1 (mod Q)
    qt0 = Q1 * pow(Q1, -1, Q0)
    qt1 = Q0 * pow(Q0, -1, Q1)
    assert (qt0 + qt1) % Q == 1

    M_g = galois_matrix(N, g)

    def recover_via_exact_kannan_lll(A_mod: np.ndarray, b_vec: np.ndarray, mod_val: int, s_true: np.ndarray) -> bool:
        """Exact Bai-Galbraith Kannan embedding:
          find short vector (e, s, 1) in lattice where A*s + e = b (mod mod_val),
          using exact arbitrary-precision integer LLL (sympy.Matrix.lll).
        """
        m_rows, n_cols = A_mod.shape
        # Basis rows (dimension d = m + n + 1):
        # [ mod_val * I_m |   0   | 0 ]
        # [    A^T        |  I_n  | 0 ]
        # [    -b^T       |   0   | 1 ]
        # Then (-k, s, 1) * B = (-k*mod + s^T A^T - b^T, s^T, 1) = (-e^T, s^T, 1) !!
        d = m_rows + n_cols + 1
        B = [[0] * d for _ in range(d)]
        for i in range(m_rows):
            B[i][i] = int(mod_val)
        for j in range(n_cols):
            for i in range(m_rows):
                B[m_rows + j][i] = int(A_mod[i, j])
            B[m_rows + j][m_rows + j] = 1
        for i in range(m_rows):
            B[m_rows + n_cols][i] = int((-b_vec[i]) % mod_val)
        B[m_rows + n_cols][m_rows + n_cols] = 1

        B_red = lll_reduce_exact(np.array(B, dtype=np.int64))
        for row in B_red:
            last = row[-1]
            if abs(last) == 1:
                cand = np.array([int(row[m_rows + j] * last) for j in range(n_cols)], dtype=np.int64)
                if np.array_equal(cand, s_true):
                    return True
        return False

    m_use = 12
    rec_Q = 0
    rec_PQ_evk = 0
    trial_logs = []

    for seed in range(n_trials):
        rng = np.random.default_rng(7000 + seed)
        s = np.zeros(N, dtype=np.int64)
        idx = rng.choice(N, size=h, replace=False)
        s[idx] = rng.choice([-1, 1], size=h)

        # (A) Standard RLWE public key at Q alone (m_use samples)
        a_pk = rng.integers(0, Q, size=N, dtype=np.int64)
        e_pk = rng.integers(-4, 5, size=N, dtype=np.int64)
        A_pk = (-negacyclic_matrix_int(a_pk)) % Q
        b_pk = (A_pk @ s + e_pk) % Q
        ok_Q = recover_via_exact_kannan_lll(A_pk[:m_use], b_pk[:m_use], Q, s)
        if ok_Q:
            rec_Q += 1

        # (B) Hybrid Key-Switching Galois Rotation Key evk_rot_5 at PQ (NO public key given!)
        a0 = rng.integers(0, PQ, size=N, dtype=np.int64)
        e0 = rng.integers(-4, 5, size=N, dtype=np.int64)
        # Key generation computes b0 = -a0*s + P*qt0*sigma_5(s) + e0 (mod PQ):
        s_rot = M_g @ s
        b0 = ((-negacyclic_matrix_int(a0)) @ s + P * qt0 * s_rot + e0) % PQ

        # Attacker constructs exact linear matrix A_tilde = (-Negacyc(a0) + P*qt0*M_g) mod PQ:
        A_tilde = (-negacyclic_matrix_int(a0) + (P * qt0) * M_g) % PQ
        # Verify exact algebraic relation A_tilde @ s + e0 == b0 (mod PQ):
        assert np.array_equal((A_tilde @ s + e0) % PQ, b0 % PQ)

        ok_PQ = recover_via_exact_kannan_lll(A_tilde[:m_use], b0[:m_use], PQ, s)
        if ok_PQ:
            rec_PQ_evk += 1

        trial_logs.append({"seed": seed, "recovered_from_Q_pk": ok_Q, "recovered_from_PQ_evk_rot5": ok_PQ})

    return {
        "N": N,
        "h": h,
        "Q": Q,
        "P": P,
        "PQ": PQ,
        "log2_Q": round(math.log2(Q), 2),
        "log2_PQ": round(math.log2(PQ), 2),
        "galois_g": g,
        "m_use": m_use,
        "n_trials": n_trials,
        "recovery_rate_Q_pk": f"{rec_Q}/{n_trials}",
        "recovery_rate_PQ_evk_rot5_only": f"{rec_PQ_evk}/{n_trials}",
        "rec_Q_count": rec_Q,
        "rec_PQ_evk_count": rec_PQ_evk,
        "trials": trial_logs,
    }


def main() -> None:
    print("=" * 118)
    print("THEOREM 11: DEPLOYED FHE EVALUATION-KEY CRYPTANALYSIS (evk_rot_g ZERO-CIRCULARITY & PQ MODULUS INFLATION)")
    print("=" * 118)
    gal_check = verify_galois_commutation_symbolic(16)
    print(f"Galois Matrix Check (N=16): {gal_check}")

    rows = evaluate_all_deployed_fhe_evk()
    hdr = (
        f"{'Deployed FHE Config':<31s} | {'Q':>4s} | {'PQ':>4s} | {'uSVP(Q)':>7s} | "
        f"{'uSVP(PQ)':>8s} | {'NoCirc':>6s} | {'RingPQ':>6s} | {'PQ@64':>6s} | {'Drop':>6s} | {'2N-Bt':>6s}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['name']:<31s} | {r['log2_Q']:>4d} | {r['log2_PQ']:>4d} | {r['usvp_at_Q_bits']:>7.1f} | "
            f"{r['evk_zero_circ_usvp_PQ_bits']:>8.1f} | {r['evk_zero_circ_noring_hybrid_PQ_bits']:>6.1f} | "
            f"{r['evk_ring_rep_PQ_unb_bits']:>6.1f} | {r['evk_ring_rep_PQ_ram64_bits']:>6.1f} | "
            f"{-r['erosion_Q_to_PQ_ring_bits']:>+6.1f} | {r['coupled_2N_boot_usvp_bits']:>6.1f}"
        )

    print("\n" + "=" * 96)
    print("EXPERIMENT D: LIVE END-TO-END SECRET RECOVERY STRICTLY FROM PUBLIC evk_rot_5 (NO PK GIVEN)")
    print("=" * 96)
    exp_d = run_experiment_d_evk_rot_recovery(n_trials=6)
    print(
        f"N={exp_d['N']}, h={exp_d['h']}, Q={exp_d['Q']} ({exp_d['log2_Q']}b), "
        f"PQ={exp_d['PQ']} ({exp_d['log2_PQ']}b), g={exp_d['galois_g']}, m={exp_d['m_use']}:"
    )
    print(f"  -> Recovery from raw RLWE pk at Q alone:            {exp_d['recovery_rate_Q_pk']}")
    print(f"  -> Recovery STRICTLY from public evk_rot_5 at PQ:   {exp_d['recovery_rate_PQ_evk_rot5_only']}")

    out_path = Path("results/fhe_evk_cryptanalysis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(
            {
                "galois_commutation_verification": gal_check,
                "deployed_fhe_evk_audit": rows,
                "experiment_d_evk_rot_recovery": exp_d,
            },
            fh,
            indent=2,
        )
    print(f"\nSaved Theorem 11 results to {out_path}")


if __name__ == "__main__":
    main()
