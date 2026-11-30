"""Constructive Reed-Solomon proximity-gap, list-decodability, correlated agreement (CA),
and mutual correlated agreement (MCA / WHIR) counterexamples beyond the Johnson bound.

Implements and verifies live on real deployed ZK fields (BabyBear, KoalaBear,
Mersenne31 Circle Group, Goldilocks) and exhaustive small prime fields (F_257, F_65537):
  1. Theorem 1A: Coset-Vanishing Monomial List Explosion beyond 1 - sqrt(rho).
  2. Theorem 1B: Coset-Sumset Correlated Agreement & WHIR MCA Counterexample.
  3. Theorem 1C: Diamond-Gruen / Crites-Stewart q-ary Hamming-Ball Volume Capacity Wall.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Any

from .fields import (
    BABYBEAR,
    DEPLOYED_FIELDS,
    F257,
    F65537,
    GOLDILOCKS,
    KOALABEAR,
    MERSENNE31,
    PrimeFieldSpec,
    fp2_add,
    fp2_mul,
    fp2_pow,
    fp2_sub,
    hamming_distance_count,
    is_rs_codeword,
    m31_circle_subgroup,
    poly_deg,
    poly_eval,
    poly_eval_fp2,
    poly_mul,
    poly_mul_fp2,
)


def binary_entropy(x: float) -> float:
    """Exact binary Shannon entropy H_2(x) in bits."""
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)


def johnson_radius(rho: float) -> float:
    return 1.0 - math.sqrt(rho)


def unique_decoding_radius(rho: float) -> float:
    return 0.5 * (1.0 - rho)


def capacity_radius(rho: float) -> float:
    return 1.0 - rho


def johnson_list_size_bound(rho: float, delta: float) -> float:
    """Exact Cauchy-Schwarz Johnson list-size upper bound L <= (1-delta-rho)/((1-delta)^2 - rho).

    Returns math.inf at or beyond the Johnson radius delta >= 1 - sqrt(rho).
    """
    denom = (1.0 - delta) ** 2 - rho
    if denom <= 0.0:
        return math.inf
    return (1.0 - delta - rho) / denom


def _expand_monic_coset_product_fp(betas: tuple[int, ...], p: int) -> list[int]:
    """Expand prod_{b in betas} (Y - b) over F_p in powers of Y = X^m."""
    poly = [1]
    for b in betas:
        poly = poly_mul(poly, [(-b) % p, 1], p)
    return poly


def _expand_monic_coset_product_fp2(
    betas: tuple[tuple[int, int], ...], p: int
) -> list[tuple[int, int]]:
    """Expand prod_{b in betas} (Y - b) over F_{p^2} in powers of Y = X^m."""
    poly: list[tuple[int, int]] = [(1, 0)]
    for b in betas:
        neg_b = ((-b[0]) % p, (-b[1]) % p)
        poly = poly_mul_fp2(poly, [neg_b, (1, 0)], p)
    return poly


def verify_coset_vanishing_list_explosion(
    field: PrimeFieldSpec,
    s: int,
    m: int,
    r: int,
    max_verify_codewords: int = 256,
) -> dict[str, Any]:
    """Theorem 1A: Constructive Coset-Vanishing Monomial List Explosion over F_p.

    Domain: multiplicative subgroup H of order n = s * m in F_p^*.
    Code:   RS[F_p, H, k] with k = (r - 1) * m + 1, rate rho = k / n.
    Word:   u(x) = x^(r * m) on H.
    Radius: delta = 1 - r / s  (strictly in (1 - sqrt(rho), 1 - rho) when s > r^2 / (r - 1)).
    List:   For EVERY r-subset S of H^m,
              c_S(X) = X^(r*m) - prod_{b in S} (X^m - b)
            has deg(c_S) <= (r - 1)*m < k and agrees with u on all r*m points of union_{b in S} coset(b).
    """
    n = s * m
    k = (r - 1) * m + 1
    rho = k / n
    delta = 1.0 - r / s
    j_rad = johnson_radius(rho)
    cap_rad = capacity_radius(rho)
    eta = cap_rad - delta  # exact gap below capacity

    assert delta > j_rad, f"Expected delta={delta:.4f} > Johnson={j_rad:.4f}"
    assert delta < cap_rad, f"Expected delta={delta:.4f} < capacity={cap_rad:.4f}"

    p = field.p
    omega = field.subgroup_generator(n)
    H = field.multiplicative_subgroup(n)
    # Quotient subgroup H^m = {x^m : x in H} has exact order s
    Hm = sorted({pow(x, m, p) for x in H})
    assert len(Hm) == s

    u_evals = [pow(x, r * m, p) for x in H]
    assert not is_rs_codeword(u_evals, k, omega, p), "u must not be a codeword"

    total_subsets = math.comb(s, r)
    verified_count = 0
    seen_codewords: set[tuple[int, ...]] = set()
    min_dist_seen = 1.0
    max_dist_seen = 0.0

    # Verify exact membership, distinctness, and Hamming distance on up to max_verify_codewords subsets
    for subset in combinations(Hm, r):
        if verified_count >= max_verify_codewords:
            break
        prod_y = _expand_monic_coset_product_fp(subset, p)
        # c_S(X) = X^(r*m) - prod_y(X^m): cancel leading X^(r*m) term
        assert len(prod_y) == r + 1 and prod_y[r] == 1
        c_coeffs = [0] * k
        for j in range(r):
            c_coeffs[j * m] = (-prod_y[j]) % p
        assert poly_deg(c_coeffs, p) <= (r - 1) * m < k

        c_evals = [poly_eval(c_coeffs, x, p) for x in H]
        assert is_rs_codeword(c_evals, k, omega, p)
        dist_cnt = hamming_distance_count(u_evals, c_evals)
        # Must agree on at least r*m points, so distance <= (s - r)*m
        assert dist_cnt == (s - r) * m, (
            f"Expected exact distance {(s - r) * m}, got {dist_cnt}"
        )
        rel_d = dist_cnt / n
        min_dist_seen = min(min_dist_seen, rel_d)
        max_dist_seen = max(max_dist_seen, rel_d)
        seen_codewords.add(tuple(c_coeffs))
        verified_count += 1

    assert len(seen_codewords) == verified_count, "Constructed codewords must be pairwise distinct"

    return {
        "field": field.name,
        "p": p,
        "p_bits": round(field.bits, 3),
        "n": n,
        "s": s,
        "m": m,
        "r": r,
        "k": k,
        "rho": round(rho, 6),
        "johnson_radius": round(j_rad, 6),
        "delta": round(delta, 6),
        "capacity_radius": round(cap_rad, 6),
        "gap_below_capacity_eta": round(eta, 6),
        "beyond_johnson_margin": round(delta - j_rad, 6),
        "exact_constructed_list_size": total_subsets,
        "log2_list_size": round(math.log2(total_subsets), 4),
        "verified_distinct_codewords": verified_count,
        "verified_exact_rel_distance": round(min_dist_seen, 6),
        "all_distances_exact": (min_dist_seen == max_dist_seen == delta),
    }


def verify_m31_circle_list_explosion(
    s: int, m: int, r: int, max_verify_codewords: int = 128
) -> dict[str, Any]:
    """Theorem 1A lifted to the Mersenne31 Circle Group C(F_{M31}) subset F_{p^2}^*."""
    p = MERSENNE31.p
    n = s * m
    k = (r - 1) * m + 1
    rho = k / n
    delta = 1.0 - r / s
    j_rad = johnson_radius(rho)
    cap_rad = capacity_radius(rho)

    assert delta > j_rad and delta < cap_rad

    H = m31_circle_subgroup(n)
    # Quotient subgroup H^m in C(F_{M31}) of exact order s
    Hm_set = {fp2_pow(pt, m, p) for pt in H}
    assert len(Hm_set) == s
    Hm = sorted(Hm_set)

    u_evals = [fp2_pow(pt, r * m, p) for pt in H]
    total_subsets = math.comb(s, r)
    verified = 0
    seen: set[tuple[tuple[int, int], ...]] = set()

    for subset in combinations(Hm, r):
        if verified >= max_verify_codewords:
            break
        prod_y = _expand_monic_coset_product_fp2(subset, p)
        assert len(prod_y) == r + 1 and prod_y[r] == (1, 0)
        # c_S(Z) = Z^(r*m) - prod_y(Z^m) as a polynomial of degree <= (r-1)*m in Z = x + i*y
        c_y = [((-c[0]) % p, (-c[1]) % p) for c in prod_y[:r]]
        # Evaluate c_S(pt) = sum_{j=0}^{r-1} c_y[j] * (pt^m)^j
        dist_cnt = 0
        for pt, u_val in zip(H, u_evals):
            y_pt = fp2_pow(pt, m, p)
            c_val = poly_eval_fp2(c_y, y_pt, p)
            if c_val != u_val:
                dist_cnt += 1
        assert dist_cnt == (s - r) * m
        seen.add(tuple(c_y))
        verified += 1

    assert len(seen) == verified
    return {
        "field": "Mersenne31_CircleGroup_Fp2",
        "p": p,
        "circle_group_order": 1 << 31,
        "n": n,
        "s": s,
        "m": m,
        "r": r,
        "k": k,
        "rho": round(rho, 6),
        "johnson_radius": round(j_rad, 6),
        "delta": round(delta, 6),
        "capacity_radius": round(cap_rad, 6),
        "gap_below_capacity_eta": round(cap_rad - delta, 6),
        "beyond_johnson_margin": round(delta - j_rad, 6),
        "exact_constructed_list_size": total_subsets,
        "log2_list_size": round(math.log2(total_subsets), 4),
        "verified_distinct_codewords": verified,
        "verified_exact_rel_distance": round(delta, 6),
    }


def verify_coset_sumset_correlated_agreement_counterexample(
    field: PrimeFieldSpec,
    s: int,
    m: int,
    r: int,
    sample_verify_bad_alphas: int = 32,
) -> dict[str, Any]:
    """Theorem 1B: Exact Coset-Sumset Counterexample to Correlated Agreement & WHIR MCA.

    Code:   RS[F_p, H, k] with n = s*m, k = (r - 2)*m + 1, rate rho = k/n ~ (r - 2)/s.
    Words:  u_0(x) = x^(r*m), u_1(x) = x^((r - 1)*m) on H.
    Radius: delta = 1 - r/s in (1 - sqrt(rho), 1 - rho).
    Proof:
      1. u_1 has degree (r-1)*m, so for ANY codeword c_1 of degree <= (r-2)*m,
         u_1 - c_1 is monic of degree (r-1)*m and has <= (r-1)*m roots in H.
         Hence delta(u_1, RS) >= 1 - (r-1)/s > 1 - r/s = delta.
         Therefore (u_0, u_1) has ZERO correlated agreement at radius delta!
      2. Yet for EVERY r-subset S = {b_1, ..., b_r} of H^m, setting
           alpha_S = -sum(S) mod p
         makes u_0(x) + alpha_S * u_1(x) agree with the degree <= (r-2)*m codeword
           c_S(X) = X^(r*m) + alpha_S * X^((r-1)*m) - prod_{b in S} (X^m - b)
         on ALL r*m points of union_{b in S} coset(b), giving distance <= delta!
    """
    n = s * m
    k = (r - 2) * m + 1
    rho = k / n
    delta = 1.0 - r / s
    j_rad = johnson_radius(rho)
    cap_rad = capacity_radius(rho)
    eta = cap_rad - delta

    assert k >= 1
    assert delta > j_rad, f"Expected delta={delta:.4f} > Johnson={j_rad:.4f}"
    assert delta < cap_rad, f"Expected delta={delta:.4f} < capacity={cap_rad:.4f}"

    p = field.p
    omega = field.subgroup_generator(n)
    H = field.multiplicative_subgroup(n)
    Hm = sorted({pow(x, m, p) for x in H})
    assert len(Hm) == s

    u0 = [pow(x, r * m, p) for x in H]
    u1 = [pow(x, (r - 1) * m, p) for x in H]

    # Enumerate ALL r-subsets of H^m to compute exact sumset E and list multiplicity
    total_subsets = math.comb(s, r)
    alpha_counts: Counter[int] = Counter()
    alpha_example_subset: dict[int, tuple[int, ...]] = {}
    for subset in combinations(Hm, r):
        alpha = (-sum(subset)) % p
        alpha_counts[alpha] += 1
        if alpha not in alpha_example_subset:
            alpha_example_subset[alpha] = subset

    num_bad_alphas = len(alpha_counts)
    max_multiplicity = max(alpha_counts.values())
    mean_multiplicity = total_subsets / num_bad_alphas

    # Live-verify sample_verify_bad_alphas distinct bad challenges on the full domain H
    verified_alphas = 0
    for alpha, subset in list(alpha_example_subset.items())[:sample_verify_bad_alphas]:
        prod_y = _expand_monic_coset_product_fp(subset, p)
        # Verify leading two coefficients match X^(rm) + alpha X^((r-1)m)
        assert prod_y[r] == 1
        assert prod_y[r - 1] == alpha
        c_coeffs = [0] * k
        for j in range(r - 1):
            c_coeffs[j * m] = (-prod_y[j]) % p
        assert poly_deg(c_coeffs, p) <= (r - 2) * m < k
        c_evals = [poly_eval(c_coeffs, x, p) for x in H]
        assert is_rs_codeword(c_evals, k, omega, p)
        w_alpha = [(a + alpha * b) % p for a, b in zip(u0, u1)]
        dist_cnt = hamming_distance_count(w_alpha, c_evals)
        assert dist_cnt == (s - r) * m
        verified_alphas += 1

    # Compute bad-challenge probability over F_p and subfield-trapped rate over F_{p^2}, F_{p^4}
    bad_frac_fp = num_bad_alphas / p
    log2_bad_frac_fp = math.log2(num_bad_alphas) - field.bits
    log2_bad_frac_fp2 = math.log2(num_bad_alphas) - 2.0 * field.bits
    log2_bad_frac_fp4 = math.log2(num_bad_alphas) - 4.0 * field.bits

    return {
        "field": field.name,
        "p": p,
        "p_bits": round(field.bits, 3),
        "n": n,
        "s": s,
        "m": m,
        "r": r,
        "k": k,
        "rho": round(rho, 6),
        "johnson_radius": round(j_rad, 6),
        "delta": round(delta, 6),
        "capacity_radius": round(cap_rad, 6),
        "gap_below_capacity_eta": round(eta, 6),
        "u1_min_distance_lower_bound": round(1.0 - (r - 1) / s, 6),
        "correlated_agreement_exists": False,
        "total_r_subsets": total_subsets,
        "exact_distinct_bad_alphas_in_Fp": num_bad_alphas,
        "bad_challenge_fraction_in_Fp": round(bad_frac_fp, 8),
        "log2_bad_prob_Fp": round(log2_bad_frac_fp, 3),
        "log2_bad_prob_Fp2_subfield_trapped": round(log2_bad_frac_fp2, 3),
        "log2_bad_prob_Fp4_subfield_trapped": round(log2_bad_frac_fp4, 3),
        "max_list_multiplicity_per_bad_alpha": max_multiplicity,
        "mean_list_multiplicity_per_bad_alpha": round(mean_multiplicity, 3),
        "verified_bad_alphas_live": verified_alphas,
    }


def compute_volume_packing_capacity_wall() -> list[dict[str, Any]]:
    """Theorem 1C: Exact Diamond-Gruen (2025/2010) / Crites-Stewart (2025/2046)
    q-ary Hamming-ball volume capacity wall across deployed fields and rates.

    Volume ratio of union of radius-delta balls around all q^k RS codewords:
        V(n, k, delta, q) ~ C(n, delta*n) * q^(-((1 - rho) - delta) * n)
                          ~ 2^(n * (H_2(delta) - eta * log2(q))).
    Thus whenever eta = (1 - rho) - delta < H_2(rho) / log2(q),
    the Hamming balls cover the ambient space exponentially many times (no small-list CA).
    """
    field_configs = [
        ("BabyBear_base", BABYBEAR.bits),
        ("BabyBear_ext2", 2 * BABYBEAR.bits),
        ("BabyBear_ext4", 4 * BABYBEAR.bits),
        ("KoalaBear_base", KOALABEAR.bits),
        ("KoalaBear_ext4", 4 * KOALABEAR.bits),
        ("Mersenne31_base", MERSENNE31.bits),
        ("Mersenne31_ext2", 2 * MERSENNE31.bits),
        ("Mersenne31_ext4", 4 * MERSENNE31.bits),
        ("Goldilocks_base", GOLDILOCKS.bits),
        ("Goldilocks_ext2", 2 * GOLDILOCKS.bits),
        ("Stark252_base", DEPLOYED_FIELDS["Stark252"].bits),
        ("Binary_F2_16", 16.0),
        ("Binary_F2_128", 128.0),
    ]
    rows: list[dict[str, Any]] = []
    for fname, q_bits in field_configs:
        for rho in (0.5, 0.25, 0.125, 0.0625):
            h2 = binary_entropy(rho)
            eta_wall = h2 / q_bits
            delta_cap = 1.0 - rho
            delta_eff_wall = delta_cap - eta_wall
            delta_j = johnson_radius(rho)
            rows.append(
                {
                    "field_config": fname,
                    "log2_q": round(q_bits, 3),
                    "rho": rho,
                    "H2_rho": round(h2, 6),
                    "johnson_radius": round(delta_j, 6),
                    "nominal_capacity": round(delta_cap, 6),
                    "volume_wall_eta_cap": round(eta_wall, 6),
                    "effective_qary_capacity_delta": round(delta_eff_wall, 6),
                    "johnson_to_eff_cap_gap": round(delta_eff_wall - delta_j, 6),
                }
            )
    return rows


def run_all_rs_counterexamples(
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all constructive RS proximity-gap counterexamples and optionally save JSON."""
    # 1. Theorem 1A: Coset-vanishing list explosions across fields & rates
    list_explosions = [
        verify_coset_vanishing_list_explosion(F257, s=8, m=8, r=2),
        verify_coset_vanishing_list_explosion(F257, s=16, m=4, r=3),
        verify_coset_vanishing_list_explosion(F257, s=16, m=4, r=5),
        verify_coset_vanishing_list_explosion(F257, s=16, m=4, r=9),
        verify_coset_vanishing_list_explosion(BABYBEAR, s=16, m=16, r=3),
        verify_coset_vanishing_list_explosion(BABYBEAR, s=16, m=16, r=5),
        verify_coset_vanishing_list_explosion(BABYBEAR, s=16, m=16, r=9),
        verify_coset_vanishing_list_explosion(BABYBEAR, s=32, m=8, r=9),
        verify_coset_vanishing_list_explosion(KOALABEAR, s=16, m=16, r=5),
        verify_coset_vanishing_list_explosion(KOALABEAR, s=32, m=8, r=5),
        verify_coset_vanishing_list_explosion(GOLDILOCKS, s=16, m=16, r=5),
        verify_coset_vanishing_list_explosion(GOLDILOCKS, s=32, m=8, r=9),
        verify_m31_circle_list_explosion(s=16, m=16, r=3),
        verify_m31_circle_list_explosion(s=16, m=16, r=5),
        verify_m31_circle_list_explosion(s=16, m=16, r=9),
    ]

    # 2. Theorem 1B: Coset-sumset correlated agreement & WHIR MCA counterexamples
    # Across exact rates rho ~ 1/8 (s=16,r=4), rho ~ 1/4 (s=16,r=6), rho ~ 1/2 (s=16,r=10)
    ca_counterexamples = [
        # Exhaustive small prime F_257 (nearly 100% bad challenges in F_257!)
        verify_coset_sumset_correlated_agreement_counterexample(F257, s=16, m=4, r=4),
        verify_coset_sumset_correlated_agreement_counterexample(F257, s=16, m=4, r=6),
        verify_coset_sumset_correlated_agreement_counterexample(F257, s=16, m=4, r=10),
        # Medium prime F_65537
        verify_coset_sumset_correlated_agreement_counterexample(F65537, s=16, m=8, r=4),
        verify_coset_sumset_correlated_agreement_counterexample(F65537, s=16, m=8, r=6),
        verify_coset_sumset_correlated_agreement_counterexample(F65537, s=16, m=8, r=10),
        # Real deployed primes: BabyBear, KoalaBear, Goldilocks
        verify_coset_sumset_correlated_agreement_counterexample(BABYBEAR, s=16, m=16, r=4),
        verify_coset_sumset_correlated_agreement_counterexample(BABYBEAR, s=16, m=16, r=6),
        verify_coset_sumset_correlated_agreement_counterexample(BABYBEAR, s=16, m=16, r=10),
        verify_coset_sumset_correlated_agreement_counterexample(KOALABEAR, s=16, m=16, r=6),
        verify_coset_sumset_correlated_agreement_counterexample(GOLDILOCKS, s=16, m=16, r=6),
    ]

    # 3. Scaling curve of list size L(s) = C(s, r) vs gap eta ~ 1/s at fixed rate rho = 1/4
    scaling_curve = []
    for s in (8, 12, 16, 20, 24, 32, 48, 64, 96, 128):
        r = s // 4 + 1  # so (r-1)/s = 1/4 exact rate
        eta = 1.0 / s
        delta = 1.0 - r / s
        L = math.comb(s, r)
        scaling_curve.append(
            {
                "s": s,
                "r": r,
                "rho_asymp": 0.25,
                "delta": round(delta, 6),
                "eta_asymp": round(eta, 6),
                "johnson_radius": 0.5,
                "beyond_johnson": delta > 0.5,
                "log2_list_size": round(math.log2(L), 3),
                "H2_over_eta_asymptotic": round(binary_entropy(0.25) / eta, 3),
            }
        )

    # 4. Theorem 1C: Diamond-Gruen / Crites-Stewart q-ary volume-packing capacity wall
    volume_wall = compute_volume_packing_capacity_wall()

    result = {
        "experiment": "rs_proximity_gap_counterexamples",
        "theorem_1a_coset_vanishing_list_explosions": list_explosions,
        "theorem_1b_coset_sumset_correlated_agreement_counterexamples": ca_counterexamples,
        "list_size_exponential_scaling_rho_quarter": scaling_curve,
        "theorem_1c_qary_volume_packing_capacity_wall": volume_wall,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")

    return result


if __name__ == "__main__":
    out_file = Path("results/pcs_rs_counterexamples.json")
    res = run_all_rs_counterexamples(out_file)
    print(f"Wrote {out_file}")
    print("\n=== Theorem 1A: Coset-Vanishing List Explosions (Sample) ===")
    for row in res["theorem_1a_coset_vanishing_list_explosions"]:
        print(
            f"  {row['field']:26s} n={row['n']:3d} rho={row['rho']:.4f} "
            f"J={row['johnson_radius']:.4f} < delta={row['delta']:.4f} < cap={row['capacity_radius']:.4f} "
            f"| L={row['exact_constructed_list_size']:,} (2^{row['log2_list_size']:.2f})"
        )
    print("\n=== Theorem 1B: Coset-Sumset Correlated Agreement Counterexamples ===")
    for row in res["theorem_1b_coset_sumset_correlated_agreement_counterexamples"]:
        print(
            f"  {row['field']:11s} rho={row['rho']:.4f} delta={row['delta']:.4f} "
            f"|E|={row['exact_distinct_bad_alphas_in_Fp']:5d} "
            f"(Fp frac={row['bad_challenge_fraction_in_Fp']:.4f}, "
            f"Fp4 log2={row['log2_bad_prob_Fp4_subfield_trapped']:.1f}b) "
            f"max_mult={row['max_list_multiplicity_per_bad_alpha']}"
        )
