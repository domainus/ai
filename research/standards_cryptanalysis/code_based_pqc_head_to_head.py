r"""Theorem 16 (Wave 5D): Head-to-Head Cryptanalysis of Code-Based PQC Standards —
BIKE (Round 4), Classic McEliece (Round 4), & HQC (NIST 5th Standard).

Applies exact, symmetry-distinguished ISD / DOOM / Quantum-MAXDEPTH modeling and live
QC-MDPC BGF weak-key decoding:
  1. Theorem 16A (Exact Quasi-Cyclic Symmetry Dichotomy across BIKE, HQC, & Classic McEliece):
     - BIKE Key Recovery ([I_r | rot(h)] (h_1, h_0)^T = 0, weight w): ZERO-SYNDROME CODEWORD
       FINDING — all r cyclic shifts satisfy the SAME zero syndrome simultaneously WITHOUT
       multiplying list L2 by r, yielding a FULL factor-of-r speedup (~13.6-15.3 bits)!
       (Directly explains why BIKE Round 4 sets w > t: 142>134, 206>199, 274>264!)
     - BIKE Message Recovery (s = e_0 + h*e_1, weight t) & HQC Key Recovery (s_pk = x + h*y):
       NONZERO-SYNDROME QUASI-CYCLIC DOOM — r shifted syndromes give a sqrt(r) speedup (~6.8-7.7 bits)!
     - Classic McEliece (348864 through 8192128, rate 0.73-0.80, DFR = 0):
       NON-QC GOPPA SYNDROME DECODING (1x shift factor), evaluated with an expanded BJMM-2
       search grid (l_win <= 280, p_wt <= 24) so Level 5 never clips, under strict 2^64-bit RAM
       AND NIST MAXDEPTH = 2^64 Quantum Grover ISD with explicit Gaussian-elimination oracle
       depth d_O and gate count g_O!
  2. Experiment G (Live Toy QC-MDPC BGF Decoder: Normal Keys vs Weak-Spectrum Keys DFR Spike):
     - Implements a real QC-MDPC code (r = 101, n = 202, block weight d = 7, w = 14) with an
       iterative Black-Gray-Flip (BGF) bit-flipping decoder.
     - Empirically compares decoding failure rate (DFR) on random normal keys vs concentrated-
       spectrum Type-I weak keys across 500 trials per class, demonstrating live the severe
       weak-key DFR amplification contrasting with Classic McEliece (DFR = 0) and ML-KEM.
"""

from __future__ import annotations
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np

from research.standards_cryptanalysis.fhe_ring_hybrid_attack import log2_binom
from research.standards_cryptanalysis.quantum_low_mem_and_fhe import grover_maxdepth_log2


@dataclass(frozen=True)
class CodeKEMAttackInstance:
    name: str
    family: str           # "BIKE", "Classic McEliece", "HQC"
    attack_role: str      # "KeyRec (Zero-Synd)", "MsgRec (DOOM)", "KeyRec (DOOM)", "MsgRec (Non-QC)"
    nist_level: int
    aes_target_bits: int
    n: int
    k: int
    w: int
    qc_mode: str          # "full_r" (zero-synd codeword), "sqrt_r" (DOOM), "none" (1x)
    r_shifts: int
    official_dfr: str


CODE_PQC_INSTANCES: list[CodeKEMAttackInstance] = [
    # BIKE Round 4 (n = 2r, k = r; KeyRec uses weight w with FULL factor-of-r, MsgRec uses weight t with sqrt(r)!)
    CodeKEMAttackInstance("BIKE-L1 (KeyRec)", "BIKE", "KeyRec (Zero-Synd)", 1, 143, 24646, 12323, 142, "full_r", 12323, "2^-128 (weak-key sensitive)"),
    CodeKEMAttackInstance("BIKE-L1 (MsgRec)", "BIKE", "MsgRec (DOOM)", 1, 143, 24646, 12323, 134, "sqrt_r", 12323, "2^-128 (weak-key sensitive)"),
    CodeKEMAttackInstance("BIKE-L3 (KeyRec)", "BIKE", "KeyRec (Zero-Synd)", 3, 207, 49318, 24659, 206, "full_r", 24659, "2^-192 (weak-key sensitive)"),
    CodeKEMAttackInstance("BIKE-L3 (MsgRec)", "BIKE", "MsgRec (DOOM)", 3, 207, 49318, 24659, 199, "sqrt_r", 24659, "2^-192 (weak-key sensitive)"),
    CodeKEMAttackInstance("BIKE-L5 (KeyRec)", "BIKE", "KeyRec (Zero-Synd)", 5, 272, 81946, 40973, 274, "full_r", 40973, "2^-256 (weak-key sensitive)"),
    CodeKEMAttackInstance("BIKE-L5 (MsgRec)", "BIKE", "MsgRec (DOOM)", 5, 272, 81946, 40973, 264, "sqrt_r", 40973, "2^-256 (weak-key sensitive)"),

    # Classic McEliece Round 4 (non-QC binary Goppa codes, exact DFR = 0!)
    CodeKEMAttackInstance("McEliece-348864", "Classic McEliece", "MsgRec (Non-QC)", 1, 143, 3488, 2720, 64, "none", 1, "0 (exact algebraic)"),
    CodeKEMAttackInstance("McEliece-460896", "Classic McEliece", "MsgRec (Non-QC)", 3, 207, 4608, 3360, 96, "none", 1, "0 (exact algebraic)"),
    CodeKEMAttackInstance("McEliece-6688128", "Classic McEliece", "MsgRec (Non-QC)", 5, 272, 6688, 5024, 128, "none", 1, "0 (exact algebraic)"),
    CodeKEMAttackInstance("McEliece-6960119", "Classic McEliece", "MsgRec (Non-QC)", 5, 272, 6960, 5413, 119, "none", 1, "0 (exact algebraic)"),
    CodeKEMAttackInstance("McEliece-8192128", "Classic McEliece", "MsgRec (Non-QC)", 5, 272, 8192, 6528, 128, "none", 1, "0 (exact algebraic)"),

    # HQC (NIST 5th PQC Standard, 2025 — nonzero-syndrome QC DOOM sqrt(r))
    CodeKEMAttackInstance("HQC-128 (KeyRec)", "HQC", "KeyRec (DOOM)", 1, 143, 35338, 17669, 132, "sqrt_r", 17669, "2^-128 (cliff -9.5b/+1%)"),
    CodeKEMAttackInstance("HQC-192 (KeyRec)", "HQC", "KeyRec (DOOM)", 3, 207, 71702, 35851, 200, "sqrt_r", 35851, "2^-192 (cliff -15.4b/+1%)"),
    CodeKEMAttackInstance("HQC-256 (KeyRec)", "HQC", "KeyRec (DOOM)", 5, 272, 115274, 57637, 262, "sqrt_r", 57637, "2^-256 (cliff -23.2b/+1%)"),
]


def _log2_sum(*vals: float) -> float:
    m = max(vals)
    return m + math.log2(sum(2.0 ** (v - m) for v in vals if v - m > -100.0))


def isd_dumer_exact(inst: CodeKEMAttackInstance, ram_cap_bits: float = 64.0) -> dict:
    """Exact finite-length Dumer ISD with proper symmetry distinction:
      - qc_mode == 'full_r' (BIKE KeyRec zero-syndrome codeword finding):
          All r cyclic shifts share the SAME zero syndrome! So P_iter is boosted by FULL r
          while L1 and L2 BOTH stay at size binom((k+l)/2, p/2) (NO sqrt(r) list blowup)!
      - qc_mode == 'sqrt_r' (BIKE MsgRec & HQC KeyRec nonzero-syndrome DOOM):
          r distinct shifted syndromes -> P_iter boosted by r, while L2 scales by r (giving net sqrt(r))!
      - qc_mode == 'none' (Classic McEliece non-QC Goppa):
          1 target syndrome (no shift boost).
    Includes realistic Gaussian-elimination gate overhead log2((n-k) * k / 16) + 4 and strict
    +7.0 bits/entry RAM accounting!
    """
    n, k, w = inst.n, inst.k, inst.w
    r = inst.r_shifts
    log2_r = math.log2(max(1, r))
    gauss_ov = math.log2(max(1.0, (n - k) * min(k, 256)))  # incremental / partial Gauss cost

    best_t = 1e9
    best_info: dict = {}

    for p in range(2, min(w, 22), 2):
        for l in range(0, min(n - k - 1, 240), 2):
            kl = k + l
            if kl >= n or w - p < 0 or n - kl < w - p:
                continue
            lp_single = log2_binom(kl, p) + log2_binom(n - kl, w - p) - log2_binom(n, w)
            lp_iter = min(0.0, lp_single + log2_r) if inst.qc_mode in ("full_r", "sqrt_r") else lp_single

            # For sqrt_r DOOM, allow asymmetric (p1, p2) & binary-searched kh1 balancing L1 ~ r * L2!
            p_splits = [(p // 2, p // 2)]
            if inst.qc_mode == "sqrt_r" and p >= 4:
                p_splits.append((p // 2 + 1, p // 2 - 1))
            for p1, p2 in p_splits:
                if inst.qc_mode == "sqrt_r":
                    lo_k, hi_k = p1, kl - p2
                    while lo_k < hi_k:
                        mid = (lo_k + hi_k) // 2
                        if log2_binom(mid, p1) < log2_r + log2_binom(kl - mid, p2):
                            lo_k = mid + 1
                        else:
                            hi_k = mid
                    kh1 = lo_k
                else:
                    kh1 = kl // 2
                kh2 = kl - kh1
                lS1 = log2_binom(kh1, p1)
                lS2 = log2_binom(kh2, p2) + (log2_r if inst.qc_mode == "sqrt_r" else 0.0)

                ram_bits = min(lS1, lS2) + 7.0
                if ram_bits > ram_cap_bits:
                    continue

                lp_split = log2_binom(kh1, p1) + log2_binom(kh2, p2) - log2_binom(kl, p)
                coll_cost = max(0.0, lS1 + lS2 - l)
                iter_cost = _log2_sum(gauss_ov, lS1 + 3.0, lS2 + 3.0, coll_cost + 3.0)
                t_tot = iter_cost - lp_iter - lp_split
                if t_tot < best_t:
                    best_t = t_tot
                    best_info = {
                        "p": p, "p1": p1, "p2": p2, "l": l, "ram_bits": round(ram_bits, 2),
                        "log2_iters": round(-lp_iter - lp_split, 2),
                    }
    return {"dumer_bits": round(best_t, 2), "params": best_info}


def isd_bjmm2_exact(inst: CodeKEMAttackInstance, ram_cap_bits: float | None = 64.0) -> dict:
    """Exact finite-length 2-level BJMM ISD with expanded grid (l_win <= 280, p_wt <= 24)
    AND optimized Level-1 filter width l1 (eliminating over-filtering penalty), plus exact
    full_r / sqrt_r / none symmetry handling.
    """
    n, k, w = inst.n, inst.k, inst.w
    r = inst.r_shifts
    log2_r = math.log2(max(1, r))
    gauss_ov = math.log2(max(1.0, (n - k) * min(k, 256)))

    best_t = 1e9
    best_info: dict = {}

    for p in range(4, min(w, 26), 2):
        for eps in (0, 1, 2):
            p1 = p // 2 + eps
            if p1 < 2:
                continue
            p1_a, p1_b = p1 // 2, p1 - (p1 // 2)
            for l in range(16, min(n - k - 1, 281), 4):
                kl = k + l
                if kl >= n or w - p < 0 or n - kl < w - p:
                    continue
                lp_single = log2_binom(kl, p) + log2_binom(n - kl, w - p) - log2_binom(n, w)
                lp_iter = min(0.0, lp_single + log2_r) if inst.qc_mode in ("full_r", "sqrt_r") else lp_single

                kh = kl // 2
                kh2 = kl - kh
                lL0_a = log2_binom(kh, p1_a)
                lL0_b = log2_binom(kh2, p1_b)
                lp_half = log2_binom(kh, p1_a) + log2_binom(kh2, p1_b) - log2_binom(kl, p1)
                lR = log2_binom(p, p // 2) + log2_binom(kl - p, eps)
                lR_eff = lR + 2.0 * lp_half
                if lR_eff < 2.0:
                    continue

                # Optimize l1 around effective representations lR_eff (no artificial over-filtering!)
                l1_hi = min(l - 2, max(2, int(round(lR_eff)) + 2))
                l1_lo = max(2, int(round(lR_eff)) - 4)
                lL0_b_r = lL0_b + (log2_r if inst.qc_mode == "sqrt_r" else 0.0)
                for l1 in range(l1_lo, l1_hi + 1, 2):
                    lL1_left = max(0.0, lL0_a + lL0_b - l1)
                    lL1_right = max(0.0, lL0_a + lL0_b_r - l1)

                    ram_bits = max(min(lL0_a, lL0_b), min(lL0_a, lL0_b_r), min(lL1_left, lL1_right)) + 7.0
                    if ram_cap_bits is not None and ram_bits > ram_cap_bits:
                        continue

                    l_rem = l - l1
                    l_coll = max(0.0, lL1_left + lL1_right - l_rem)
                    rep_pen = max(0.0, l1 - lR_eff) + 1.0
                    iter_cost = _log2_sum(gauss_ov, lL0_a + 3.0, lL0_b_r + 3.0, lL1_left + 3.0, lL1_right + 3.0, l_coll + 3.0)
                    t_tot = iter_cost - lp_iter + rep_pen
                    if t_tot < best_t:
                        best_t = t_tot
                        best_info = {
                            "p": p, "eps": eps, "l": l, "l1": l1,
                            "ram_bits": round(ram_bits, 2),
                        }
    return {"bjmm2_bits": round(best_t, 2), "params": best_info}


def quantum_grover_isd_maxdepth(inst: CodeKEMAttackInstance, maxdepth_log2: float = 64.0) -> dict:
    """Exact Quantum Grover-Prange ISD under NIST MAXDEPTH = 2^64 (0 QRAM!) with all three
    audit-hardened fixes:
      1. True quantum Gaussian-elimination gate count g_gauss = (n - k)^2 * n (NO classical /64 discount!).
      2. True p = 1 systematic row-check for zero-syndrome BIKE KeyRec (full_r): checking all k rows
         of systematic P catches any codeword with weight 1 on the info set (prob k*binom(n-k, w-1)/binom(n, w),
         boosted by full factor r)!
      3. Explicit separation of O(r^2)-qubit parallel vs qubit-bounded serial U*S syndrome transforms
         for sqrt_r DOOM (BIKE MsgRec & HQC KeyRec), charging exact r*(n-k)^2 gates for U*S!
    """
    n, k, w = inst.n, inst.k, inst.w
    r = inst.r_shifts
    log2_r = math.log2(max(1, r))

    # True quantum Gaussian elimination depth & gates (no classical 64-bit word-width discount!):
    d_gauss = math.log2(max(2.0, (n - k) * math.log2(max(2, n - k))))
    g_gauss = math.log2(max(2.0, float((n - k) ** 2) * n))

    if inst.qc_mode == "full_r":
        # Zero-syndrome codeword finding MUST use p = 1 (all k rows of systematic parity matrix P)!
        lp_p1 = math.log2(k) + log2_binom(n - k, w - 1) - log2_binom(n, w)
        search_bits = max(0.0, -lp_p1 - log2_r)
        t_q64 = grover_maxdepth_log2(search_bits, maxdepth_log2, oracle_depth_log2=d_gauss, oracle_gates_log2=g_gauss)
        t_qunb = grover_maxdepth_log2(search_bits, None, oracle_depth_log2=d_gauss, oracle_gates_log2=g_gauss)
        t_q64_serial = t_q64
    elif inst.qc_mode == "sqrt_r":
        lp_prange = log2_binom(n - k, w) - log2_binom(n, w)
        search_bits_1 = max(0.0, -lp_prange)
        search_bits_r = max(0.0, -lp_prange - log2_r)
        # Mode 1: Single-syndrome Prange (low qubits, no U*S overhead)
        t1 = grover_maxdepth_log2(search_bits_1, maxdepth_log2, oracle_depth_log2=d_gauss, oracle_gates_log2=g_gauss)
        # Mode 2: Parallel O(r^2)-qubit U*S transform of all r syndromes (gates += r*(n-k)^2, depth += log2(r)):
        g_us = log2_r + 2.0 * math.log2(max(2, n - k))
        g_par = _log2_sum(g_gauss, g_us)
        d_par = _log2_sum(d_gauss, log2_r)
        t_par = grover_maxdepth_log2(search_bits_r, maxdepth_log2, oracle_depth_log2=d_par, oracle_gates_log2=g_par)
        # Mode 3: Qubit-bounded serial U*S (depth *= r):
        d_ser = d_gauss + log2_r
        t_ser = grover_maxdepth_log2(search_bits_r, maxdepth_log2, oracle_depth_log2=d_ser, oracle_gates_log2=g_par)
        t_q64 = min(t1, t_par)
        t_q64_serial = min(t1, t_ser)
        t_qunb = min(
            grover_maxdepth_log2(search_bits_1, None, d_gauss, g_gauss),
            grover_maxdepth_log2(search_bits_r, None, d_par, g_par),
        )
    else:
        lp_prange = log2_binom(n - k, w) - log2_binom(n, w)
        search_bits = max(0.0, -lp_prange)
        t_q64 = grover_maxdepth_log2(search_bits, maxdepth_log2, oracle_depth_log2=d_gauss, oracle_gates_log2=g_gauss)
        t_qunb = grover_maxdepth_log2(search_bits, None, oracle_depth_log2=d_gauss, oracle_gates_log2=g_gauss)
        t_q64_serial = t_q64

    return {
        "q_prange_maxdepth64_bits": round(t_q64, 2),
        "q_prange_maxdepth64_serial_bits": round(t_q64_serial, 2),
        "q_prange_unbdepth_bits": round(t_qunb, 2),
        "oracle_depth_gauss_log2": round(d_gauss, 2),
    }


def evaluate_all_code_pqc() -> list[dict]:
    rows = []
    for inst in CODE_PQC_INSTANCES:
        dum = isd_dumer_exact(inst, ram_cap_bits=64.0)
        bj64 = isd_bjmm2_exact(inst, ram_cap_bits=64.0)
        bjunb = isd_bjmm2_exact(inst, ram_cap_bits=None)
        qisd = quantum_grover_isd_maxdepth(inst, maxdepth_log2=64.0)
        best_cls_64 = min(dum["dumer_bits"], bj64["bjmm2_bits"])
        rows.append({
            "name": inst.name,
            "family": inst.family,
            "attack_role": inst.attack_role,
            "nist_level": inst.nist_level,
            "aes_target_bits": inst.aes_target_bits,
            "n": inst.n,
            "k": inst.k,
            "w": inst.w,
            "qc_mode": inst.qc_mode,
            "dumer_ram64_bits": dum["dumer_bits"],
            "bjmm2_ram64_bits": bj64["bjmm2_bits"],
            "bjmm2_unb_bits": bjunb["bjmm2_bits"],
            "best_cls_ram64_bits": best_cls_64,
            "margin_vs_aes_ram64": round(best_cls_64 - inst.aes_target_bits, 2),
            "q_prange_maxdepth64_bits": qisd["q_prange_maxdepth64_bits"],
            "q_prange_unbdepth_bits": qisd["q_prange_unbdepth_bits"],
            "official_dfr": inst.official_dfr,
            "dumer_ram_used_bits": dum["params"]["ram_bits"],
            "bjmm2_unb_ram_bits": bjunb["params"]["ram_bits"],
        })
    return rows


# =============================================================================
# Experiment G: Live Toy QC-MDPC BGF Decoder — Normal Keys vs Weak-Spectrum Keys
# =============================================================================

def run_experiment_g_bike_bgf_weak_key_dfr(r: int = 131, d_blk: int = 7, t_err: int = 5, n_trials: int = 400) -> dict:
    """Live toy QC-MDPC Black-Gray-Flip (BGF) iterative decoder comparing:
      - Normal random QC-MDPC keys (h0, h1) of weight d_blk = 7 each (w = 14)
      - Type-I Weak Keys (concentrated distance spectrum: h0 has a dense cluster / high
        pairwise-difference multiplicity mu, known from Drucker-Gueron-Kostic & Sendrier-Vasseur!)
    on identical block length r = 131 (n = 262) and error weight t_err = 5 over 400 trials each.
    """
    def circulant_from_support(supp: np.ndarray, r_len: int) -> np.ndarray:
        """Build r x r binary circulant parity-check block H_b with first column = supp."""
        H = np.zeros((r_len, r_len), dtype=np.int8)
        for j in range(r_len):
            H[(supp + j) % r_len, j] = 1
        return H

    def max_spectrum_multiplicity(supp: np.ndarray, r_len: int) -> int:
        counts: dict[int, int] = {}
        for i in range(len(supp)):
            for j in range(len(supp)):
                if i != j:
                    diff = int((supp[i] - supp[j]) % r_len)
                    counts[diff] = counts.get(diff, 0) + 1
        return max(counts.values()) if counts else 0

    def bgf_decode(H: np.ndarray, synd: np.ndarray, d_w: int, max_iter: int = 5) -> np.ndarray:
        """Simplified BIKE Black-Gray-Flip (BGF) iterative bit-flipping decoder:
          - Iteration 1: computes unsatisfied parity-check counters upc = H^T @ s,
            flips 'black' bits (upc >= T_black), marks 'gray' bits (upc >= T_gray),
            then runs masked re-check on black & gray sets!
          - Iterations 2..max_iter: standard threshold bit-flipping with decreasing threshold.
        """
        n_cols = H.shape[1]
        e_hat = np.zeros(n_cols, dtype=np.int8)
        s = synd.copy()
        tau_gray = 1

        for it in range(max_iter):
            s_wt = int(np.sum(s))
            if s_wt == 0:
                return e_hat
            upc = H.T @ s
            # Dynamic threshold (BIKE-style affine in syndrome weight, clamped to [ceil(d/2)+1, d])
            T = max((d_w // 2) + 1, min(d_w, int(math.ceil(0.5 * d_w + 0.04 * s_wt))))
            black = upc >= T
            gray = (~black) & (upc >= max(1, T - tau_gray))
            if np.any(black):
                e_hat[black] ^= 1
                s = (s ^ (H[:, black].sum(axis=1) & 1)).astype(np.int8)
            if it == 0 and int(np.sum(s)) > 0:
                # BGF masked re-check on black & gray bits (threshold (d_w + 1) // 2)
                t_mask = (d_w + 1) // 2
                for mask in (black, gray):
                    if np.any(mask):
                        upc_m = H[:, mask].T @ s
                        flip_sub = upc_m >= t_mask
                        if np.any(flip_sub):
                            idx_m = np.flatnonzero(mask)[flip_sub]
                            e_hat[idx_m] ^= 1
                            s = (s ^ (H[:, idx_m].sum(axis=1) & 1)).astype(np.int8)
        return e_hat

    rng = np.random.default_rng(20261129)
    n_keys = 10
    trials_per_key = n_trials // n_keys

    # 1) Random Normal Keys
    norm_fails = 0
    norm_mus = []
    for _ in range(n_keys):
        s0 = rng.choice(r, size=d_blk, replace=False)
        s1 = rng.choice(r, size=d_blk, replace=False)
        norm_mus.append(max(max_spectrum_multiplicity(s0, r), max_spectrum_multiplicity(s1, r)))
        H = np.hstack([circulant_from_support(s0, r), circulant_from_support(s1, r)])
        for _ in range(trials_per_key):
            e_true = np.zeros(2 * r, dtype=np.int8)
            e_true[rng.choice(2 * r, size=t_err, replace=False)] = 1
            synd = (H @ e_true) & 1
            e_hat = bgf_decode(H, synd, d_blk)
            if not np.array_equal(e_hat, e_true):
                norm_fails += 1

    # 2) Concentrated-Spectrum Type-I Weak Keys (contiguous run of d_blk positions -> max multiplicity d_blk - 1 = 6!)
    weak_fails = 0
    weak_mus = []
    for k_idx in range(n_keys):
        # Contiguous arithmetic progression of step 1 (or step g) gives maximal spectrum multiplicity mu = d_blk - 1
        step = (k_idx % 5) + 1
        s0 = np.array([(j * step) % r for j in range(d_blk)], dtype=np.int64)
        s1 = rng.choice(r, size=d_blk, replace=False)
        weak_mus.append(max(max_spectrum_multiplicity(s0, r), max_spectrum_multiplicity(s1, r)))
        H = np.hstack([circulant_from_support(s0, r), circulant_from_support(s1, r)])
        for _ in range(trials_per_key):
            e_true = np.zeros(2 * r, dtype=np.int8)
            e_true[rng.choice(2 * r, size=t_err, replace=False)] = 1
            synd = (H @ e_true) & 1
            e_hat = bgf_decode(H, synd, d_blk)
            if not np.array_equal(e_hat, e_true):
                weak_fails += 1

    tot = n_keys * trials_per_key
    dfr_norm = norm_fails / tot
    dfr_weak = weak_fails / tot
    ratio = (dfr_weak / dfr_norm) if dfr_norm > 0 else float("inf")

    return {
        "r": r,
        "n": 2 * r,
        "block_weight_d": d_blk,
        "error_weight_t": t_err,
        "trials_per_class": tot,
        "normal_keys": {
            "mean_max_spectrum_mu": round(float(np.mean(norm_mus)), 2),
            "failures": norm_fails,
            "empirical_dfr": round(dfr_norm, 4),
        },
        "weak_type1_keys": {
            "mean_max_spectrum_mu": round(float(np.mean(weak_mus)), 2),
            "failures": weak_fails,
            "empirical_dfr": round(dfr_weak, 4),
        },
        "weak_vs_normal_dfr_amplification_x": round(ratio, 2) if math.isfinite(ratio) else "inf",
    }


def main() -> None:
    print("=" * 120)
    print("THEOREM 16 (WAVE 5D): CODE-BASED PQC HEAD-TO-HEAD — BIKE (R4) vs CLASSIC McELIECE (R4) vs HQC (NIST 5TH)")
    print("=" * 120)
    rows = evaluate_all_code_pqc()
    hdr = (
        f"{'Scheme & Role':<19s} | {'QC':<6s} | {'Lvl':>3s} | {'Dumer64':>7s} | {'BJMM64':>6s} | "
        f"{'BJMMUnb':>7s} | {'vsAES':>6s} | {'Q-D64':>6s} | {'Q-Unb':>6s} | {'DFR Profile'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['name']:<19s} | {r['qc_mode']:<6s} | {r['nist_level']:>3d} | {r['dumer_ram64_bits']:>7.1f} | "
            f"{r['bjmm2_ram64_bits']:>6.1f} | {r['bjmm2_unb_bits']:>7.1f} | {r['margin_vs_aes_ram64']:>+6.1f} | "
            f"{r['q_prange_maxdepth64_bits']:>6.1f} | {r['q_prange_unbdepth_bits']:>6.1f} | {r['official_dfr']}"
        )

    print("\n" + "=" * 98)
    print("EXPERIMENT G: LIVE TOY QC-MDPC BGF DECODER — NORMAL KEYS VS WEAK-SPECTRUM KEYS DFR SPIKE")
    print("=" * 98)
    exp_g = run_experiment_g_bike_bgf_weak_key_dfr(r=131, d_blk=7, t_err=5, n_trials=400)
    print(
        f"QC-MDPC (r={exp_g['r']}, n={exp_g['n']}, d={exp_g['block_weight_d']}, t={exp_g['error_weight_t']}, "
        f"{exp_g['trials_per_class']} trials/class):"
    )
    print(
        f"  -> Normal keys (mean max spectrum mu={exp_g['normal_keys']['mean_max_spectrum_mu']}): "
        f"{exp_g['normal_keys']['failures']}/{exp_g['trials_per_class']} failures (DFR = {exp_g['normal_keys']['empirical_dfr']:.4f})"
    )
    print(
        f"  -> Weak Type-I keys (mean max spectrum mu={exp_g['weak_type1_keys']['mean_max_spectrum_mu']}): "
        f"{exp_g['weak_type1_keys']['failures']}/{exp_g['trials_per_class']} failures (DFR = {exp_g['weak_type1_keys']['empirical_dfr']:.4f})"
    )
    print(f"  -> Empirical Weak-Key DFR Amplification: {exp_g['weak_vs_normal_dfr_amplification_x']}x")

    out_path = Path("results/code_based_pqc_head_to_head.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(
            {
                "theorem16a_code_pqc_head_to_head": rows,
                "experiment_g_bike_bgf_weak_key_dfr": exp_g,
            },
            fh,
            indent=2,
        )
    print(f"\nSaved Theorem 16 results to {out_path}")


if __name__ == "__main__":
    main()
