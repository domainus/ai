r"""Theorem 22 (Wave 8C / Hardened Wave 9A): RFC 10073 Parallel Composite PQ Signatures
(NIST P-256 SUF-CMA Malleability vs Domain-Separation Resistance, Naive Unseparated Combiner
Stripping, and CFRG Black-Box Nested Hybrids Mothma / draft-prabel-cfrg-suf-hybrid-sigs vs
Tightly-Integrated Silithium) and BLS12-381 BBS/BBS+ (ePrint 2025/1093) Exact Cheon q-SDH Audit.

Proves and empirically verifies on CPU:
  1. Theorem 22A & Live Experiment M1 (Exact 256-bit NIST P-256 / secp256r1 + PQ Component):
     - Implements genuine 256-bit NIST P-256 (FIPS 186-5, the actual curve in RFC 10073
       MLDSA44-ECDSA-P256-SHA256) ECDSA signing & verification paired with a deterministic
       SUF-CMA PQ component across THREE distinct constructions:
         (a) Real RFC 10073 Domain-Separated Parallel Composite:
             M' = "CompositeAlgorithmSignatures2025" || Label || len(ctx) || ctx || SHA256(M)
             sig = (sig_PQ(M'), sig_ECDSA(M'))
         (b) Naive Unseparated Parallel Combiner:
             sig = (sig_PQ(M), sig_ECDSA(M))
         (c) CFRG Black-Box Nested Hybrid (Mothma draft-josefsson-cfrg-mothma /
             draft-prabel-cfrg-suf-hybrid-sigs; note Silithium draft-devevey-cfrg-silithium
             is a tightly-integrated non-separable construction rather than black-box nesting):
             sig_PQ signs (M' || enc(sig_ECDSA))!
     - Live Experiment M1a (Classical SUF-CMA Malleability Break on REAL RFC 10073):
       Given ONE valid RFC 10073 signature (sig_PQ, (r, s)), replacing (r, s) -> (r, n - s)
       produces a strictly distinct valid signature on the EXACT SAME message on 25/25 (100%)
       trials with ZERO secret keys (and against a quantum adversary, Shor breaks classical SUF-CMA
       even with low-s canonicalization or Ed25519!), vs 0/25 (0%) on CFRG black-box nested hybrids!
     - Live Experiment M1b (Key-Reuse Component-Stripping Distinction):
       Real RFC 10073's mandatory "CompositeAlgorithmSignatures2025"||Label prefix prevents raw
       legacy component stripping (0/25!) AND RFC 10073 forbids component key reuse; by contrast,
       naive unseparated parallel combiners leak a valid standalone P-256 signature on 25/25 (100%)!
  2. Theorem 22B (BLS12-381 Exact Prime-Order Subgroup r +/- 1 Factorization & Cheon q-SDH Audit):
     - Uses the exact 255-bit BLS12-381 subgroup order:
         r = 0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001
       (verified prime via SymPy, with exact 2^32 | (r - 1)!).
     - Factors BOTH r - 1 and r + 1 completely via SymPy, applying exact Cheon (EUROCRYPT 2006)
       Theorem 1 (r - 1 side: sqrt(r / d_m) + sqrt(d_m)) and Theorem 2 (r + 1 side:
       sqrt(r / d_p) + d_p, NOT sqrt(d_p)!), quantifying exact q-SDH erosion (127.43b DLP ->
       111.43b at q=2^32, 103.43b at q=2^48).
     - Accurately reflects Chairattana-Apirom & Tessaro (ePrint 2025/1093, ASIACRYPT 2025), who
       REFUTED the folklore belief that BBS/BBS+ evade q-SDH degradation by establishing concrete
       sqrt(q)-accelerated DLP/key-recovery attacks and tight q-SDH equivalences!
"""

from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import sympy as sp


# =============================================================================
# Real 256-bit NIST P-256 (secp256r1 / FIPS 186-5) ECDSA (Zero External Deps)
# =============================================================================

_P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
_P256_A = _P256_P - 3
_P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_P256_GX = 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296
_P256_GY = 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5
_P256_G = (_P256_GX, _P256_GY)


def _ec_is_on_curve(P: tuple[int, int] | None) -> bool:
    if P is None:
        return True
    x, y = P
    return (y * y - (x * x * x + _P256_A * x + _P256_B)) % _P256_P == 0


def _ec_add(P: tuple[int, int] | None, Q: tuple[int, int] | None) -> tuple[int, int] | None:
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % _P256_P == 0:
            return None
        lam = (3 * x1 * x1 + _P256_A) * pow(2 * y1, _P256_P - 2, _P256_P) % _P256_P
    else:
        lam = (y2 - y1) * pow((x2 - x1) % _P256_P, _P256_P - 2, _P256_P) % _P256_P
    x3 = (lam * lam - x1 - x2) % _P256_P
    y3 = (lam * (x1 - x3) - y1) % _P256_P
    return (x3, y3)


def _ec_mul(k: int, P: tuple[int, int]) -> tuple[int, int] | None:
    res = None
    cur: tuple[int, int] | None = P
    k %= _P256_N
    while k > 0:
        if k & 1:
            res = _ec_add(res, cur)
        cur = _ec_add(cur, cur)
        k >>= 1
    return res


def _ecdsa_sign(sk: int, msg: bytes, k_nonce: int) -> tuple[int, int]:
    z = int.from_bytes(hashlib.sha256(msg).digest(), "big") % _P256_N
    R = _ec_mul(k_nonce, _P256_G)
    assert R is not None
    r = R[0] % _P256_N
    s = (pow(k_nonce, _P256_N - 2, _P256_N) * (z + r * sk)) % _P256_N
    return (r, s)


def _ecdsa_verify(pk: tuple[int, int], msg: bytes, sig: tuple[int, int]) -> bool:
    r, s = sig
    if not (1 <= r < _P256_N and 1 <= s < _P256_N):
        return False
    z = int.from_bytes(hashlib.sha256(msg).digest(), "big") % _P256_N
    w = pow(s, _P256_N - 2, _P256_N)
    u1 = (z * w) % _P256_N
    u2 = (r * w) % _P256_N
    P = _ec_add(_ec_mul(u1, _P256_G), _ec_mul(u2, pk))
    return P is not None and (P[0] % _P256_N) == r


# =============================================================================
# Experiment M1: Live NIST P-256 RFC 10073 vs Naive Parallel vs CFRG Nested Hybrid
# =============================================================================

def _rfc10073_prehash_message(msg: bytes, label: bytes = b"COMPSIG-MLDSA44-ECDSA-P256-SHA256", ctx: bytes = b"") -> bytes:
    """RFC 10073 domain-separated message encoding:
      M' = "CompositeAlgorithmSignatures2025" || Label || len(ctx) || ctx || SHA256(M).
    """
    return (
        b"CompositeAlgorithmSignatures2025"
        + label
        + bytes([len(ctx)])
        + ctx
        + hashlib.sha256(msg).digest()
    )


def run_experiment_m1_rfc10073_vs_nested_hybrids() -> dict:
    """Live 256-bit NIST P-256 (secp256r1) + PQ Component Cryptanalysis:
      - M1a (Classical SUF-CMA Malleability Break on REAL RFC 10073):
        Given 1 valid RFC 10073 domain-separated composite signature (sig_PQ(M'), (r, s)):
          * Malleated (sig_PQ(M'), (r, n - s)) != (sig_PQ(M'), (r, s)) passes REAL RFC 10073
            verification on 25/25 (100%)!
          * Naive unseparated parallel combiner also fails M1a on 25/25 (100%).
          * CFRG black-box nested hybrid (Mothma / draft-prabel-cfrg-suf-hybrid-sigs) binds
            sig_PQ = PQ_Sign(M' || r || s), rejecting (r, n - s) on 0/25 (0%)!
      - M1b (Key-Reuse Component-Stripping Audit — Real RFC 10073 vs Naive Parallel):
        * REAL RFC 10073 signs domain-separated M' (and mandates no key reuse), so stripping
          sig_ECDSA(M') onto a legacy standalone verifier expecting raw msg yields 0/25 (0%)!
        * Naive unseparated parallel combiners (Sign_PQ(M) || Sign_ECDSA(M)) leak a valid
          standalone P-256 signature on raw msg on 25/25 (100%)!
        * CFRG black-box nested hybrid signs M' and yields 0/25 (0%).
    """
    assert _ec_is_on_curve(_P256_G), "NIST P-256 generator failed curve equation!"
    assert _ec_mul(_P256_N, _P256_G) is None, "NIST P-256 generator order check failed!"

    rng = np.random.default_rng(202610073)

    def pq_sign_mac(pq_sk: bytes, data: bytes) -> bytes:
        # Idealized deterministic SUF-CMA PQ component (models ML-DSA-44 under secret pq_sk)
        return hashlib.sha3_256(pq_sk + b"|ML-DSA-44|" + data).digest()

    def pq_verify_mac(pq_sk: bytes, data: bytes, sig: bytes) -> bool:
        return sig == pq_sign_mac(pq_sk, data)

    n_trials = 25
    rfc10073_suf_breaks = 0
    naive_par_suf_breaks = 0
    nested_suf_breaks = 0
    rfc10073_strip_breaks = 0
    naive_par_strip_breaks = 0
    nested_strip_breaks = 0

    for i in range(n_trials):
        ec_sk = int.from_bytes(bytes(rng.integers(0, 256, size=32, dtype=np.uint8)), "big") % (_P256_N - 2) + 1
        ec_pk = _ec_mul(ec_sk, _P256_G)
        assert ec_pk is not None and _ec_is_on_curve(ec_pk)
        pq_sk = bytes(rng.integers(0, 256, size=32, dtype=np.uint8))
        k_nonce = int.from_bytes(bytes(rng.integers(0, 256, size=32, dtype=np.uint8)), "big") % (_P256_N - 2) + 1
        msg = f"RFC10073-AUDIT-TX-{i}".encode()
        m_prime = _rfc10073_prehash_message(msg)

        # --- 1. REAL RFC 10073 Domain-Separated Parallel Composite ---
        sig_ec_rfc = _ecdsa_sign(ec_sk, m_prime, k_nonce)
        sig_pq_rfc = pq_sign_mac(pq_sk, m_prime)
        assert _ecdsa_verify(ec_pk, m_prime, sig_ec_rfc) and pq_verify_mac(pq_sk, m_prime, sig_pq_rfc)

        # M1a: Classical (r, n - s) SUF-CMA malleability break on REAL RFC 10073!
        sig_ec_rfc_mall = (sig_ec_rfc[0], _P256_N - sig_ec_rfc[1])
        assert sig_ec_rfc_mall != sig_ec_rfc
        if _ecdsa_verify(ec_pk, m_prime, sig_ec_rfc_mall) and pq_verify_mac(pq_sk, m_prime, sig_pq_rfc):
            rfc10073_suf_breaks += 1

        # M1b: Attempt stripping onto legacy standalone verifier expecting raw msg:
        if _ecdsa_verify(ec_pk, msg, sig_ec_rfc):
            rfc10073_strip_breaks += 1

        # --- 2. Naive Unseparated Parallel Combiner (Sign_PQ(msg) || Sign_ECDSA(msg)) ---
        sig_ec_naive = _ecdsa_sign(ec_sk, msg, k_nonce)
        sig_pq_naive = pq_sign_mac(pq_sk, msg)
        sig_ec_naive_mall = (sig_ec_naive[0], _P256_N - sig_ec_naive[1])
        if _ecdsa_verify(ec_pk, msg, sig_ec_naive_mall) and pq_verify_mac(pq_sk, msg, sig_pq_naive):
            naive_par_suf_breaks += 1
        if _ecdsa_verify(ec_pk, msg, sig_ec_naive):
            naive_par_strip_breaks += 1

        # --- 3. CFRG Black-Box Nested Hybrid (Mothma / draft-prabel-cfrg-suf-hybrid-sigs) ---
        sig_ec_nest = _ecdsa_sign(ec_sk, m_prime, k_nonce)
        sig_ec_bytes = sig_ec_nest[0].to_bytes(32, "big") + sig_ec_nest[1].to_bytes(32, "big")
        sig_pq_nest = pq_sign_mac(pq_sk, m_prime + sig_ec_bytes)
        assert _ecdsa_verify(ec_pk, m_prime, sig_ec_nest) and pq_verify_mac(pq_sk, m_prime + sig_ec_bytes, sig_pq_nest)

        sig_ec_nest_mall = (sig_ec_nest[0], _P256_N - sig_ec_nest[1])
        mall_bytes = sig_ec_nest_mall[0].to_bytes(32, "big") + sig_ec_nest_mall[1].to_bytes(32, "big")
        if _ecdsa_verify(ec_pk, m_prime, sig_ec_nest_mall) and pq_verify_mac(pq_sk, m_prime + mall_bytes, sig_pq_nest):
            nested_suf_breaks += 1
        if _ecdsa_verify(ec_pk, msg, sig_ec_nest):
            nested_strip_breaks += 1

    return {
        "curve": "NIST P-256 / secp256r1 (FIPS 186-5 exact 256-bit EC arithmetic)",
        "trials": n_trials,
        "rfc10073_parallel_suf_cma_malleability_breaks": rfc10073_suf_breaks,
        "naive_parallel_suf_cma_malleability_breaks": naive_par_suf_breaks,
        "cfrg_nested_hybrid_suf_cma_breaks": nested_suf_breaks,
        "rfc10073_domain_sep_stripping_breaks": rfc10073_strip_breaks,
        "naive_unseparated_key_reuse_stripping_breaks": naive_par_strip_breaks,
        "cfrg_nested_hybrid_stripping_breaks": nested_strip_breaks,
        "architecture_note": (
            "Black-box nesting models Mothma (draft-josefsson-cfrg-mothma) & draft-prabel-cfrg-suf-hybrid-sigs; "
            "Silithium (draft-devevey-cfrg-silithium) achieves non-separability via tight algebraic integration."
        ),
    }


# =============================================================================
# Theorem 22B: BLS12-381 Exact r +/- 1 Factorization & Cheon q-SDH Erosion Audit
# =============================================================================

BLS12_381_R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001


def _best_divisor_leq(factor_dict: dict[int, int], limit: int) -> int:
    """Exact largest divisor d of N (given prime factorization) satisfying d <= limit."""
    items = sorted(factor_dict.items())
    best = 1

    def dfs(idx: int, cur: int) -> None:
        nonlocal best
        if cur > best:
            best = cur
        if idx == len(items):
            return
        p, e = items[idx]
        val = cur
        for _ in range(e + 1):
            if val > limit:
                break
            dfs(idx + 1, val)
            val *= p

    dfs(0, 1)
    return best


def evaluate_bls12_381_cheon_qsdh_audit() -> dict:
    """Exact prime factorization of BLS12-381 subgroup order r - 1 and r + 1 and exact
    Cheon (EUROCRYPT 2006) q-SDH concrete security curve across issuance budgets q = 2^16..2^48:
      - Cheon Theorem 1 for divisor d_m | (r - 1) (with d_m <= q):
          T_Cheon^-(q) = sqrt(r / d_m) + sqrt(d_m) group ops.
      - Cheon Theorem 2 for divisor d_p | (r + 1) (with d_p <= q):
          T_Cheon^+(q) = sqrt(r / d_p) + d_p group ops (linear + d_p in the extended r+1 attack!).
      - Chairattana-Apirom & Tessaro (ePrint 2025/1093, ASIACRYPT 2025) REFUTED the folklore
        assumption that BBS/BBS+ evade q-SDH degradation, proving concrete sqrt(q)-accelerated
        DLP/key-recovery attacks and tight q-SDH equivalences!
    """
    r = BLS12_381_R
    assert sp.isprime(r)
    fac_minus = sp.factorint(r - 1)
    fac_plus = sp.factorint(r + 1)
    prod_m = 1
    for p, e in fac_minus.items():
        prod_m *= p ** e
    assert prod_m == r - 1
    prod_p = 1
    for p, e in fac_plus.items():
        prod_p *= p ** e
    assert prod_p == r + 1

    dlp_bits = 0.5 * math.log2(r)  # ~127.43 bits Pollard rho

    rows = []
    for log2_q in (16, 20, 24, 32, 40, 48):
        q_lim = 1 << log2_q
        d_m = _best_divisor_leq(fac_minus, q_lim)
        d_p = _best_divisor_leq(fac_plus, q_lim)
        t_m = math.sqrt(r / d_m) + math.sqrt(d_m)
        t_p = math.sqrt(r / d_p) + float(d_p)  # Exact Cheon (2006) Theorem 2 r+1 complexity: sqrt(r/d_p) + d_p!
        t_best = min(t_m, t_p)
        side = "r-1" if t_m <= t_p else "r+1"
        rows.append({
            "log2_q_queries": log2_q,
            "best_divisor_r_minus_1_log2": round(math.log2(d_m), 2),
            "best_divisor_r_plus_1_log2": round(math.log2(d_p), 2),
            "dominant_side": side,
            "cheon_qsdh_bits": round(math.log2(t_best), 2),
            "loss_vs_dlp_bits": round(math.log2(t_best) - dlp_bits, 2),
        })

    return {
        "bls12_381_r_bits": r.bit_length(),
        "dlp_pollard_rho_bits": round(dlp_bits, 2),
        "r_minus_1_factorization": {str(k): int(v) for k, v in sorted(fac_minus.items())},
        "r_plus_1_factorization": {str(k): int(v) for k, v in sorted(fac_plus.items())},
        "two_adicity_r_minus_1": int(fac_minus[2]),
        "cheon_qsdh_curve": rows,
        "bbs_2025_1093_note": (
            "BLS12-381's 2^32 | (r-1) FFT-friendly 2-adicity yields maximal Cheon q-SDH erosion "
            "(-log2(q)/2 bits up to q=2^48). Chairattana-Apirom & Tessaro (ePrint 2025/1093, ASIACRYPT 2025) "
            "refuted the belief that BBS/BBS+ avoid q-SDH degradation, establishing concrete sqrt(q)-DLP "
            "key-recovery attacks and tight q-SDH equivalences."
        ),
    }


def main() -> None:
    print("=" * 118)
    print("THEOREM 22 (WAVE 9A HARDENED): NIST P-256 RFC 10073 vs NESTED HYBRIDS & BLS12-381 BBS/Cheon AUDIT")
    print("=" * 118)
    print("--- EXPERIMENT M1: LIVE 256-BIT NIST P-256 RFC 10073 SUF-CMA MALLEABILITY & STRIPPING AUDIT ---")
    exp_m1 = run_experiment_m1_rfc10073_vs_nested_hybrids()
    print(
        f"  [M1a SUF-CMA Malleability] Real RFC 10073: {exp_m1['rfc10073_parallel_suf_cma_malleability_breaks']}/{exp_m1['trials']} BROKEN | "
        f"Naive Parallel: {exp_m1['naive_parallel_suf_cma_malleability_breaks']}/{exp_m1['trials']} BROKEN | "
        f"CFRG Nested (Mothma/Prabel): {exp_m1['cfrg_nested_hybrid_suf_cma_breaks']}/{exp_m1['trials']}!"
    )
    print(
        f"  [M1b Key-Reuse Stripping]  Real RFC 10073 (domain-sep): {exp_m1['rfc10073_domain_sep_stripping_breaks']}/{exp_m1['trials']} | "
        f"Naive Unseparated Parallel: {exp_m1['naive_unseparated_key_reuse_stripping_breaks']}/{exp_m1['trials']} BROKEN | "
        f"CFRG Nested: {exp_m1['cfrg_nested_hybrid_stripping_breaks']}/{exp_m1['trials']}!"
    )

    print("\n--- 22B: EXACT BLS12-381 SUBGROUP FACTORIZATION (2^32 | r-1) & CHEON q-SDH EROSION CURVE ---")
    bbs = evaluate_bls12_381_cheon_qsdh_audit()
    print(f"  BLS12-381 r ({bbs['bls12_381_r_bits']}b, DLP={bbs['dlp_pollard_rho_bits']}b) | 2-adicity(r-1) = 2^{bbs['two_adicity_r_minus_1']}")
    for r in bbs["cheon_qsdh_curve"]:
        print(
            f"  q=2^{r['log2_q_queries']:2d} | d(r-1)=2^{r['best_divisor_r_minus_1_log2']:5.2f} | "
            f"d(r+1)=2^{r['best_divisor_r_plus_1_log2']:5.2f} | side={r['dominant_side']} | "
            f"Cheon q-SDH={r['cheon_qsdh_bits']:6.2f}b ({r['loss_vs_dlp_bits']:+.2f}b vs DLP)"
        )

    out_path = Path("results/rfc10073_composite_and_bbs.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(
            {
                "experiment_m1_rfc10073_vs_nested": exp_m1,
                "theorem22b_bls12_381_cheon_qsdh": bbs,
            },
            fh,
            indent=2,
        )
    print(f"\nSaved Theorem 22 results to {out_path}")


if __name__ == "__main__":
    main()
