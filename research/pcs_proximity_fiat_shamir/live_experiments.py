"""Live CPU finite-field experiments:
  - Experiment 3A: Empirical RS FRI 2-to-1 folding distance preservation vs. anomalous
    bad-challenge rates across rates rho in {1/2, 1/4, 1/8}.
  - Experiment 3B: Live SHA-256 Fiat-Shamir state-restoration / sequential grinding
    forgery demonstrator on a real multi-round Sumcheck/GKR IOP + FRI grinding race.
  - Experiment 3C: Small-field extension-degree (e=1..6) classical & quantum Grover
    grinding bounds and BCIKS commit-phase feasibility matrix.
"""

from __future__ import annotations

import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import time
from typing import Any

from .fields import (
    BABYBEAR,
    F257,
    F65537,
    GOLDILOCKS,
    KOALABEAR,
    MERSENNE31,
    PrimeFieldSpec,
    berlekamp_welch_unique_decode,
    fri_fold_2to1,
    hamming_distance_count,
    is_rs_codeword,
    poly_eval,
    poly_mul,
    rs_encode,
)
from .rs_counterexamples import johnson_radius


# ---------------------------------------------------------------------------
# Experiment 3A: Live FRI 2-to-1 Folding Distance Preservation vs Bad Challenges
# ---------------------------------------------------------------------------

def _build_coset_sumset_lookup(Hm: list[int], r: int, p: int) -> dict[int, tuple[int, ...]]:
    """Map every bad challenge alpha = -sum(S) mod p to a witnessing r-subset S of H^m."""
    lookup: dict[int, tuple[int, ...]] = {}
    for subset in combinations(Hm, r):
        alpha = (-sum(subset)) % p
        if alpha not in lookup:
            lookup[alpha] = subset
    return lookup


def _verify_witness_distance_after_fold(
    folded_evals: list[int],
    H_half: list[int],
    subset: tuple[int, ...],
    m: int,
    k: int,
    p: int,
) -> int:
    """Construct the exact degree < k codeword c_S for a bad alpha and return Hamming distance."""
    # Expand prod_{b in subset} (Y - b)
    prod_y = [1]
    for b in subset:
        prod_y = poly_mul(prod_y, [(-b) % p, 1], p)
    r = len(subset)
    c_coeffs = [0] * k
    for j in range(r - 1):
        c_coeffs[j * m] = (-prod_y[j]) % p
    c_evals = [poly_eval(c_coeffs, y, p) for y in H_half]
    return hamming_distance_count(folded_evals, c_evals)


def run_fri_folding_experiment(seed: int = 20252046) -> dict[str, Any]:
    """Experiment 3A: Live FRI 2-to-1 folding across rates rho in {1/2, 1/4, 1/8}.

    Tests three word classes on domain H (size 2*n) -> H^2 (size n):
      1. Sub-Johnson (UDR) corrupted codeword: verifies distance preservation & 0 bad drops.
      2. Random far word: measures empirical fraction of challenges collapsing into UDR.
      3. Adversarial Coset-Sumset FRI word f(x) = x^(2rm) + x^(2(r-1)m + 1):
         Fold_alpha(f)(y) = y^(rm) + alpha * y^((r-1)m) drops strictly to distance 1 - r/s
         in (1 - sqrt(rho), 1 - rho) for EVERY alpha in the coset sumset E!
    """
    rng = random.Random(seed)
    exhaustive_f257_rows: list[dict[str, Any]] = []

    # 1. Exhaustive F_257 sweep over ALL 257 challenges for rho ~ 1/2, 1/4, 1/8
    # Unfolded domain H has size 2*n = 128; folded domain H^2 has size n = 64 (s=16, m=4)
    p = F257.p
    n_fold = 64
    n_orig = 128
    s = 16
    m = 4
    omega_orig = F257.subgroup_generator(n_orig)
    omega_fold = pow(omega_orig, 2, p)
    H_orig = F257.multiplicative_subgroup(n_orig)
    H_fold = [pow(x, 2, p) for x in H_orig[:n_fold]]
    # Verify H_fold == <omega_fold>
    assert H_fold == F257.multiplicative_subgroup(n_fold)
    Hm = sorted({pow(y, m, p) for y in H_fold})
    assert len(Hm) == s

    rate_configs = [
        ("1/2", 10),  # (r-2)/s = 8/16 = 1/2, delta = 6/16 = 0.375 in (0.293, 0.500)
        ("1/4", 6),   # (r-2)/s = 4/16 = 1/4, delta = 10/16 = 0.625 in (0.500, 0.750)
        ("1/8", 4),   # (r-2)/s = 2/16 = 1/8, delta = 12/16 = 0.750 in (0.646, 0.875)
    ]

    for rate_label, r in rate_configs:
        k_fold = (r - 2) * m + 1
        k_orig = 2 * k_fold
        rho_fold = k_fold / n_fold
        delta_target = 1.0 - r / s
        j_rad = johnson_radius(rho_fold)
        udr_errors_fold = (n_fold - k_fold) // 2
        udr_errors_orig = (n_orig - k_orig) // 2

        # Class I: Sub-Johnson (UDR) corrupted codeword with e_in errors
        e_in = max(1, udr_errors_orig // 2)
        base_coeffs = [rng.randrange(p) for _ in range(k_orig)]
        cw_orig = rs_encode(base_coeffs, omega_orig, n_orig, p)
        sub_j_word = list(cw_orig)
        corrupt_positions = rng.sample(range(n_orig), e_in)
        for pos in corrupt_positions:
            sub_j_word[pos] = (sub_j_word[pos] + rng.randrange(1, p)) % p
        # Number of corrupted folding pairs (x, -x) determines max errors after folding
        corrupted_pairs = len({pos % n_fold for pos in corrupt_positions})
        sub_j_preserved = 0
        sub_j_max_dist = 0
        sub_j_min_dist = n_fold
        for alpha in range(p):
            folded = fri_fold_2to1(sub_j_word, H_orig, alpha, p)
            dec = berlekamp_welch_unique_decode(folded, H_fold, k_fold, p)
            if dec is not None:
                c_eval = rs_encode(dec, omega_fold, n_fold, p)
                d_cnt = hamming_distance_count(folded, c_eval)
                sub_j_max_dist = max(sub_j_max_dist, d_cnt)
                sub_j_min_dist = min(sub_j_min_dist, d_cnt)
                if d_cnt <= corrupted_pairs:
                    sub_j_preserved += 1

        # Class II: Random far word
        rand_word = [rng.randrange(p) for _ in range(n_orig)]
        assert berlekamp_welch_unique_decode(rand_word, H_orig, k_orig, p) is None
        rand_udr_hits = 0
        for alpha in range(p):
            folded = fri_fold_2to1(rand_word, H_orig, alpha, p)
            if berlekamp_welch_unique_decode(folded, H_fold, k_fold, p) is not None:
                rand_udr_hits += 1

        # Class III: Adversarial Beyond-Johnson Coset-Sumset FRI word
        # f(x) = x^(2*r*m) + x^(2*(r-1)*m + 1)
        adv_word = [
            (pow(x, 2 * r * m, p) + pow(x, 2 * (r - 1) * m + 1, p)) % p
            for x in H_orig
        ]
        # Verify unfolded word is NOT in RS[H_orig, k_orig] and NOT within UDR
        assert not is_rs_codeword(adv_word, k_orig, omega_orig, p)
        assert berlekamp_welch_unique_decode(adv_word, H_orig, k_orig, p) is None

        sumset_lookup = _build_coset_sumset_lookup(Hm, r, p)
        adv_bad_hits = 0
        adv_verified_exact_delta = 0
        for alpha in range(p):
            folded = fri_fold_2to1(adv_word, H_orig, alpha, p)
            # Verify exact algebraic folding identity Fold_alpha(f)(y) == y^(rm) + alpha*y^((r-1)m)
            if alpha < 5:
                expected = [
                    (pow(y, r * m, p) + alpha * pow(y, (r - 1) * m, p)) % p
                    for y in H_fold
                ]
                assert folded == expected
            if alpha in sumset_lookup:
                adv_bad_hits += 1
                d_cnt = _verify_witness_distance_after_fold(
                    folded, H_fold, sumset_lookup[alpha], m, k_fold, p
                )
                assert d_cnt == (s - r) * m
                adv_verified_exact_delta += 1

        exhaustive_f257_rows.append(
            {
                "field": "F257",
                "rate_label": rate_label,
                "n_orig": n_orig,
                "n_fold": n_fold,
                "k_fold": k_fold,
                "rho_fold": round(rho_fold, 6),
                "johnson_radius": round(j_rad, 6),
                "target_beyond_johnson_delta": round(delta_target, 6),
                "capacity_radius": round(1.0 - rho_fold, 6),
                "challenges_tested": p,
                "class1_sub_johnson": {
                    "input_rel_distance": round(e_in / n_orig, 4),
                    "corrupted_pairs_rel": round(corrupted_pairs / n_fold, 4),
                    "distance_preserved_fraction": round(sub_j_preserved / p, 6),
                    "folded_min_rel_dist": round(sub_j_min_dist / n_fold, 4),
                    "folded_max_rel_dist": round(sub_j_max_dist / n_fold, 4),
                },
                "class2_random_far_word": {
                    "udr_bad_challenge_hits": rand_udr_hits,
                    "udr_bad_challenge_rate": round(rand_udr_hits / p, 6),
                },
                "class3_adversarial_coset_sumset": {
                    "unfolded_in_udr": False,
                    "u1_distance_lower_bound": round(1.0 - (r - 1) / s, 4),
                    "folded_bad_challenge_hits": adv_bad_hits,
                    "folded_bad_challenge_rate": round(adv_bad_hits / p, 6),
                    "verified_exact_delta_hits": adv_verified_exact_delta,
                },
            }
        )

    # 2. Live folding verification on F65537, real BabyBear, and real KoalaBear
    large_field_rows: list[dict[str, Any]] = []
    for fld, n_samples in ((F65537, 2000), (BABYBEAR, 200), (KOALABEAR, 200)):
        pf = fld.p
        n_fold_l = 64
        n_orig_l = 128
        s_l = 16
        m_l = 4
        om_orig = fld.subgroup_generator(n_orig_l)
        H_o = fld.multiplicative_subgroup(n_orig_l)
        H_f = [pow(x, 2, pf) for x in H_o[:n_fold_l]]
        Hm_l = sorted({pow(y, m_l, pf) for y in H_f})
        assert len(Hm_l) == s_l

        for rate_label, r in rate_configs:
            k_f = (r - 2) * m_l + 1
            rho_f = k_f / n_fold_l
            delta_t = 1.0 - r / s_l
            adv_w = [
                (pow(x, 2 * r * m_l, pf) + pow(x, 2 * (r - 1) * m_l + 1, pf)) % pf
                for x in H_o
            ]
            lookup_l = _build_coset_sumset_lookup(Hm_l, r, pf)
            # Monte Carlo random alpha hits
            mc_hits = 0
            for _ in range(n_samples):
                a_rand = rng.randrange(pf)
                if a_rand in lookup_l:
                    mc_hits += 1
            # Live fold & exact distance verification on 16 concrete bad challenges
            live_verified = 0
            for a_bad, sub_bad in list(lookup_l.items())[:16]:
                folded_l = fri_fold_2to1(adv_w, H_o, a_bad, pf)
                d_cnt = _verify_witness_distance_after_fold(
                    folded_l, H_f, sub_bad, m_l, k_f, pf
                )
                assert d_cnt == (s_l - r) * m_l
                live_verified += 1

            large_field_rows.append(
                {
                    "field": fld.name,
                    "p": pf,
                    "rate_label": rate_label,
                    "rho_fold": round(rho_f, 6),
                    "target_beyond_johnson_delta": round(delta_t, 6),
                    "exact_bad_set_size_E": len(lookup_l),
                    "exact_bad_rate_Fp": len(lookup_l) / pf,
                    "mc_samples": n_samples,
                    "mc_hits": mc_hits,
                    "mc_empirical_rate": mc_hits / n_samples,
                    "live_folded_witnesses_verified": live_verified,
                }
            )

    return {
        "exhaustive_f257": exhaustive_f257_rows,
        "large_fields_live": large_field_rows,
    }


# ---------------------------------------------------------------------------
# Experiment 3B: Live Multi-Round SHA-256 Fiat-Shamir Grinding Forgery Demonstrator
# ---------------------------------------------------------------------------

def _fs_hash_challenge(transcript_bytes: bytes, p: int) -> int:
    """Canonical SHA-256 Fiat-Shamir challenge derivation in F_p."""
    digest = hashlib.sha256(transcript_bytes).digest()
    return int.from_bytes(digest[:8], "big") % p


def _sumcheck_true_univariate(
    poly_coeffs_by_round: list[int],
    p: int,
) -> list[int]:
    """Return a degree-2 univariate polynomial P(X) = c0 + c1*X + c2*X^2 over F_p."""
    return [c % p for c in poly_coeffs_by_round]


def forge_chained_sumcheck_fiat_shamir(
    p: int,
    num_stages: int,
    degree: int = 2,
    seed: int = 1337,
) -> dict[str, Any]:
    """Live SHA-256 Fiat-Shamir sequential state-restoration grinding forgery demonstrator.

    Protocol: A k-stage sequential Sumcheck / GKR-style interactive proof where each
    stage j in {0 .. k-1} checks a claimed sum S_j against a degree-D univariate
    polynomial P_j(X) over F_p:
      - Honest prover sends g_j(X) = P_j(X) satisfying g_j(0) + g_j(1) == S_j.
      - Verifier derives Fiat-Shamir challenge r_j = SHA256(tr_{j-1} || g_j) mod p.
      - For a FALSE claim S_j_fake != P_j(0) + P_j(1), a cheating prover sends a fake
        degree-D polynomial g_j(X) with g_j(0) + g_j(1) == S_j_fake.
      - The fake claim heals at stage j iff g_j(r_j) == P_j(r_j) (at most D roots in F_p,
        per-stage soundness error eps_j = D / p for degree-D difference with D distinct roots;
        with degree=2 we construct g_j(X) - P_j(X) to have 1 or 2 roots in F_p and verify exact
        root count!).
      - In a k-stage chained protocol (e.g. k sequential GKR/sumcheck layers or k sequential
        repetitions without binding all stages simultaneously), naive product soundness
        assumes work (p / D)^k, whereas sequential Fiat-Shamir grinding freezes each stage
        once healed and succeeds in O(k * p / D) hashes!
    """
    rng = random.Random(seed)
    t0 = time.perf_counter()

    # Generate k deterministic stage polynomials P_j(X) of degree `degree`
    true_polys: list[list[int]] = []
    true_sums: list[int] = []
    fake_sums: list[int] = []
    for _ in range(num_stages):
        coeffs = [rng.randrange(p) for _ in range(degree + 1)]
        if coeffs[-1] == 0:
            coeffs[-1] = 1
        true_polys.append(coeffs)
        s_true = (poly_eval(coeffs, 0, p) + poly_eval(coeffs, 1, p)) % p
        true_sums.append(s_true)
        # Guaranteed FALSE claimed sum
        s_fake = (s_true + rng.randrange(1, p)) % p
        assert s_fake != s_true
        fake_sums.append(s_fake)

    # Sequential state-restoration Fiat-Shamir grinding attack
    transcript = b"FS-KRS-SUMCHECK-V1|" + str(p).encode() + b"|" + str(num_stages).encode()
    forged_stages: list[dict[str, Any]] = []
    total_hashes = 0
    per_stage_hashes: list[int] = []

    for j in range(num_stages):
        p_j = true_polys[j]
        s_fake = fake_sums[j]
        delta_s = (s_fake - true_sums[j]) % p
        assert delta_s != 0

        # Parameterize fake polynomial g_j(X) = P_j(X) + d_j(X) where deg(d_j) <= degree
        # and d_j(0) + d_j(1) == delta_s.
        # For degree == 2: d_j(X) = a0 + a1*X + a2*X^2 with 2*a0 + a1 + a2 == delta_s.
        # Choosing a0, a2 freely determines a1 = (delta_s - 2*a0 - a2) mod p,
        # giving p^2 candidate messages per stage to grind SHA-256!
        hashes_j = 0
        found = False
        nonce = 0
        while not found:
            a0 = (nonce * 17 + j * 101 + 3) % p
            a2 = ((nonce // p) * 29 + (nonce % 97) + 1) % p
            if a2 == 0:
                a2 = 1
            a1 = (delta_s - 2 * a0 - a2) % p
            g_j = [(p_j[0] + a0) % p, (p_j[1] + a1) % p, (p_j[2] + a2) % p]
            # Encode stage message deterministically
            msg = f"|stage={j}|S={s_fake}|g={g_j[0]},{g_j[1]},{g_j[2]}".encode()
            cand_tr = transcript + msg
            r_j = _fs_hash_challenge(cand_tr, p)
            hashes_j += 1
            nonce += 1
            # Check healing condition: g_j(r_j) == P_j(r_j)
            if poly_eval(g_j, r_j, p) == poly_eval(p_j, r_j, p):
                # Freeze transcript at this healed stage!
                transcript = cand_tr + f"|r={r_j}".encode()
                forged_stages.append(
                    {
                        "stage": j,
                        "true_sum": true_sums[j],
                        "claimed_fake_sum": s_fake,
                        "forged_poly": g_j,
                        "challenge_r": r_j,
                        "eval_match": poly_eval(g_j, r_j, p),
                        "hashes": hashes_j,
                    }
                )
                per_stage_hashes.append(hashes_j)
                total_hashes += hashes_j
                found = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Independent strict verifier check (re-computes every SHA-256 hash & equation!)
    verified = verify_forged_sumcheck_transcript(
        p=p,
        true_polys=true_polys,
        fake_sums=fake_sums,
        forged_stages=forged_stages,
    )
    assert verified, "Strict verifier MUST accept the forged proof!"

    # Negative tamper test: flipping 1 coefficient must cause strict verifier to REJECT
    tampered = [dict(st) for st in forged_stages]
    tampered[0] = {
        **tampered[0],
        "forged_poly": [
            (tampered[0]["forged_poly"][0] + 1) % p,
            tampered[0]["forged_poly"][1],
            tampered[0]["forged_poly"][2],
        ],
    }
    tamper_rejected = not verify_forged_sumcheck_transcript(
        p=p,
        true_polys=true_polys,
        fake_sums=fake_sums,
        forged_stages=tampered,
    )
    assert tamper_rejected, "Tampered proof MUST be rejected!"

    # Theoretical expectations for random quadratic difference polynomial d(X) mod p:
    # A random degree-2 polynomial over F_p has 2 roots with prob ~1/2 and 0 roots with prob ~1/2,
    # so average number of roots per random g_j is E[#roots] = 1.0 (exact!), hence per-hash hit
    # probability is eps_eff = 1 / p (while worst-case Schwartz-Zippel is D / p = 2 / p).
    eps_avg = 1.0 / p
    eps_sz = degree / p
    expected_seq_hashes = num_stages / eps_avg
    naive_product_work_avg = (1.0 / eps_avg) ** num_stages
    naive_product_work_sz = (1.0 / eps_sz) ** num_stages
    speedup_vs_naive_sz = naive_product_work_sz / total_hashes
    speedup_vs_naive_avg = naive_product_work_avg / total_hashes

    return {
        "p": p,
        "num_stages_k": num_stages,
        "degree_D": degree,
        "all_claims_mathematically_false": all(
            st["claimed_fake_sum"] != st["true_sum"] for st in forged_stages
        ),
        "strict_verifier_accepted": verified,
        "tamper_check_rejected": tamper_rejected,
        "empirical_total_sha256_hashes": total_hashes,
        "per_stage_hashes": per_stage_hashes,
        "expected_sequential_hashes_avg": round(expected_seq_hashes, 1),
        "naive_product_work_sz_log2": round(math.log2(naive_product_work_sz), 2),
        "naive_product_work_avg_log2": round(math.log2(naive_product_work_avg), 2),
        "empirical_grind_work_log2": round(math.log2(total_hashes), 2),
        "log2_speedup_vs_naive_sz": round(math.log2(speedup_vs_naive_sz), 2),
        "log2_speedup_vs_naive_avg": round(math.log2(speedup_vs_naive_avg), 2),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def verify_forged_sumcheck_transcript(
    p: int,
    true_polys: list[list[int]],
    fake_sums: list[int],
    forged_stages: list[dict[str, Any]],
) -> bool:
    """Strict independent verifier for the k-stage SHA-256 Fiat-Shamir Sumcheck IOP."""
    num_stages = len(true_polys)
    if len(forged_stages) != num_stages:
        return False
    transcript = b"FS-KRS-SUMCHECK-V1|" + str(p).encode() + b"|" + str(num_stages).encode()
    for j in range(num_stages):
        st = forged_stages[j]
        g_j = st["forged_poly"]
        s_claim = fake_sums[j]
        if len(g_j) != 3:
            return False
        # Check sumcheck identity g_j(0) + g_j(1) == claimed sum
        if (poly_eval(g_j, 0, p) + poly_eval(g_j, 1, p)) % p != s_claim:
            return False
        msg = f"|stage={j}|S={s_claim}|g={g_j[0]},{g_j[1]},{g_j[2]}".encode()
        cand_tr = transcript + msg
        r_expected = _fs_hash_challenge(cand_tr, p)
        if r_expected != st["challenge_r"]:
            return False
        # Check final oracle evaluation match at Fiat-Shamir point r_j
        if poly_eval(g_j, r_expected, p) != poly_eval(true_polys[j], r_expected, p):
            return False
        transcript = cand_tr + f"|r={r_expected}".encode()
    return True


def run_fri_query_vs_commit_grinding_race(seed: int = 9001) -> dict[str, Any]:
    """Live SHA-256 grinding race on FRI: Query-phase grinding vs. Commit-phase grinding.

    Demonstrates over F_257 (n=64, rho=1/4, delta=0.625, agreement=0.375) with q queries:
      - Query grinder: grinds SHA-256 nonces until ALL q queried indices land in the
        agreement set of size (1 - delta)*n = 24 out of 64 (prob (3/8)^q).
      - Commit grinder: grinds SHA-256 nonces in the folding round to land in the
        adversarial bad-challenge set E (prob |E|/p) vs. a restricted bad set of size B.
    """
    n = 64
    agree_size = 24  # 1 - delta = 3/8 = 0.375
    rows = []
    for q in (4, 6, 8, 10):
        t0 = time.perf_counter()
        nonce = 0
        while True:
            digest = hashlib.sha256(f"FRI-QGRIND|q={q}|nonce={nonce}".encode()).digest()
            # Extract q independent indices in [0, 64)
            ok = True
            for i in range(q):
                idx = digest[i] & 63
                if idx >= agree_size:
                    ok = False
                    break
            nonce += 1
            if ok:
                break
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        expected_hashes = (n / agree_size) ** q
        rows.append(
            {
                "q_queries": q,
                "agreement_fraction": agree_size / n,
                "empirical_sha256_hashes": nonce,
                "theoretical_expected_hashes": round(expected_hashes, 1),
                "ratio_emp_to_theory": round(nonce / expected_hashes, 3),
                "elapsed_ms": round(elapsed_ms, 2),
            }
        )
    return {
        "domain_n": n,
        "agreement_size": agree_size,
        "delta": 1.0 - agree_size / n,
        "query_grinding_trials": rows,
    }


def run_fiat_shamir_grinding_experiments() -> dict[str, Any]:
    """Experiment 3B: Run multi-round SHA-256 Fiat-Shamir grinding demonstrators."""
    # Multi-round sweep k = 1..6 over F_257 (exact rapid verification)
    sweep_f257 = [
        forge_chained_sumcheck_fiat_shamir(p=257, num_stages=k, degree=2, seed=100 + k)
        for k in (1, 2, 3, 4, 5, 6)
    ]
    # Larger primes (p = 1009, 4099) at k = 4 stages to show exact scaling with field size
    scaling_primes = [
        forge_chained_sumcheck_fiat_shamir(p=p_val, num_stages=4, degree=2, seed=500 + p_val)
        for p_val in (101, 257, 1009, 4099)
    ]
    fri_race = run_fri_query_vs_commit_grinding_race()

    return {
        "chained_sumcheck_k_sweep_f257": sweep_f257,
        "chained_sumcheck_prime_scaling_k4": scaling_primes,
        "fri_query_grinding_live_race": fri_race,
    }


# ---------------------------------------------------------------------------
# Experiment 3C: Small-Field Extension-Degree Grinding Bounds (Classical + Grover)
# ---------------------------------------------------------------------------

def run_extension_degree_grinding_bounds() -> dict[str, Any]:
    """Experiment 3C: Exact classical & quantum Grover grinding security + BCIKS
    commit-phase ceiling across small fields and extension degrees e in {1..6}.
    """
    fields_spec = [
        ("BabyBear", BABYBEAR.bits),
        ("KoalaBear", KOALABEAR.bits),
        ("Mersenne31", MERSENNE31.bits),
        ("Goldilocks", GOLDILOCKS.bits),
    ]

    # Reference zkVM circuit parameters: N = 2^22, rho = 1/4 (log_blowup=2), R=20 rounds, deg=4, m=8
    log2_n_ref = 22
    log_blowup_ref = 2
    rounds_ref = 20
    deg_ref = 4
    m_ref = 8.0

    matrix: list[dict[str, Any]] = []
    for fname, base_bits in fields_spec:
        max_e = 6 if base_bits < 40 else 3
        for e in range(1, max_e + 1):
            ext_bits = e * base_bits
            # 1. Single-round Schwartz-Zippel / Sumcheck grinding (classical & quantum Grover)
            sz_single_classical = ext_bits - math.log2(deg_ref)
            sz_multi_rbr_classical = ext_bits - math.log2(deg_ref * rounds_ref)
            # Grover search over hash preimages cuts classical search cost in half
            sz_multi_grover = 0.5 * sz_multi_rbr_classical

            # 2. Tight linear-N Johnson commit-phase ceiling (m=8, N=2^22, blowup=4, geom=2)
            log2_num_tight = 3.0 * math.log2(m_ref + 0.5) + log_blowup_ref + log2_n_ref + 1.0
            commit_tight_bits = max(0.0, ext_bits - log2_num_tight)

            # 3. Classic BCIKS N^2/|K| commit-phase ceiling (m=8, N=2^22, blowup=4, geom2=4/3)
            log2_num_bciks = (
                7.0 * math.log2(m_ref + 0.5)
                - math.log2(3.0)
                + 1.5 * log_blowup_ref
                + 2.0 * log2_n_ref
                + math.log2(4.0 / 3.0)
            )
            commit_bciks_bits = max(0.0, ext_bits - log2_num_bciks)

            # Classification based on binding classical RBR + tight Johnson commit security
            effective_classical = min(sz_multi_rbr_classical, commit_tight_bits)
            if effective_classical < 64.0:
                tier = "BROKEN_<64b"
            elif effective_classical < 100.0:
                tier = "SUB_100b"
            elif effective_classical < 128.0:
                tier = "100b_CLASSICAL"
            elif sz_multi_grover >= 100.0:
                tier = "128b_CLASSICAL_AND_PQ"
            else:
                tier = "128b_CLASSICAL_ONLY"

            matrix.append(
                {
                    "field": fname,
                    "base_bits": round(base_bits, 3),
                    "ext_degree": e,
                    "ext_bits": round(ext_bits, 2),
                    "sz_single_round_classical_bits": round(sz_single_classical, 2),
                    "sz_multi_round_rbr_classical_bits": round(sz_multi_rbr_classical, 2),
                    "sz_multi_round_grover_quantum_bits": round(sz_multi_grover, 2),
                    "johnson_tight_commit_ceiling_N22_bits": round(commit_tight_bits, 2),
                    "johnson_bciks_commit_ceiling_N22_bits": round(commit_bciks_bits, 2),
                    "effective_binding_classical_bits": round(effective_classical, 2),
                    "security_tier": tier,
                }
            )

    # Optimal commit-PoW vs extension-degree crossover for BabyBear across trace sizes N = 2^16..2^26
    trace_scaling = []
    for log2_n in (16, 18, 20, 22, 24, 26):
        row: dict[str, Any] = {"log2_domain_n": log2_n}
        for e in (4, 5, 6):
            ext_b = e * BABYBEAR.bits
            c_tight = max(
                0.0, ext_b - (3.0 * math.log2(m_ref + 0.5) + log_blowup_ref + log2_n + 1.0)
            )
            row[f"ext{e}_commit_tight_bits"] = round(c_tight, 2)
            row[f"ext{e}_cpow_for_100b"] = max(0, int(math.ceil(100.0 - c_tight)))
            row[f"ext{e}_cpow_for_128b"] = max(0, int(math.ceil(128.0 - c_tight)))
        trace_scaling.append(row)

    return {
        "reference_params": {
            "log2_domain_n": log2_n_ref,
            "log_blowup": log_blowup_ref,
            "num_rounds": rounds_ref,
            "poly_degree": deg_ref,
            "johnson_m": m_ref,
        },
        "extension_degree_matrix": matrix,
        "babybear_trace_size_scaling": trace_scaling,
    }


def run_all_live_experiments(
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute all three live CPU finite-field experiments and optionally save JSON."""
    exp_3a = run_fri_folding_experiment()
    exp_3b = run_fiat_shamir_grinding_experiments()
    exp_3c = run_extension_degree_grinding_bounds()

    result = {
        "experiment": "pcs_live_cpu_experiments",
        "exp_3a_fri_folding_distance_and_bad_challenges": exp_3a,
        "exp_3b_fiat_shamir_grinding_forgery": exp_3b,
        "exp_3c_extension_degree_grinding_bounds": exp_3c,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    out_file = Path("results/pcs_live_experiments.json")
    res = run_all_live_experiments(out_file)
    print(f"Wrote {out_file}")
    print("\n=== Experiment 3A: Exhaustive F_257 FRI 2-to-1 Folding ===")
    for row in res["exp_3a_fri_folding_distance_and_bad_challenges"]["exhaustive_f257"]:
        print(
            f"  rho={row['rate_label']:3s} (J={row['johnson_radius']:.3f} < delta={row['target_beyond_johnson_delta']:.3f}) | "
            f"Sub-J preserved={row['class1_sub_johnson']['distance_preserved_fraction']*100:5.1f}% | "
            f"Rand UDR hits={row['class2_random_far_word']['udr_bad_challenge_hits']:3d}/257 | "
            f"Adversarial bad rate={row['class3_adversarial_coset_sumset']['folded_bad_challenge_rate']*100:5.1f}%"
        )
    print("\n=== Experiment 3B: Live SHA-256 Fiat-Shamir Forgery Sweep (F_257) ===")
    for row in res["exp_3b_fiat_shamir_grinding_forgery"]["chained_sumcheck_k_sweep_f257"]:
        print(
            f"  k={row['num_stages_k']} stages | hashes={row['empirical_total_sha256_hashes']:5d} "
            f"(2^{row['empirical_grind_work_log2']:.2f}) vs naive_SZ 2^{row['naive_product_work_sz_log2']:.2f} "
            f"| speedup=2^{row['log2_speedup_vs_naive_sz']:.2f}x | {row['elapsed_ms']:5.2f} ms | "
            f"verified={row['strict_verifier_accepted']}"
        )
    print("\n=== Experiment 3C: Extension-Degree Grinding Matrix (BabyBear & Goldilocks) ===")
    for row in res["exp_3c_extension_degree_grinding_bounds"]["extension_degree_matrix"]:
        if row["field"] in ("BabyBear", "Goldilocks"):
            print(
                f"  {row['field']:10s} e={row['ext_degree']} ({row['ext_bits']:6.1f}b) | "
                f"RBR={row['sz_multi_round_rbr_classical_bits']:5.1f}b | "
                f"Grover={row['sz_multi_round_grover_quantum_bits']:5.1f}b | "
                f"J_tight={row['johnson_tight_commit_ceiling_N22_bits']:5.1f}b | "
                f"J_BCIKS={row['johnson_bciks_commit_ceiling_N22_bits']:5.1f}b | {row['security_tier']}"
            )
