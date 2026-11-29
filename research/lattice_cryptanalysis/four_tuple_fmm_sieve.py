"""Exact Schur-verified asymptotic complexity optimizer for 4-Tuple Lattice Sieving
with Chunked Asymmetric BDGL + Fast Matrix Multiplication (FMM).

Compares against the published 2026 SOTA for low-memory classical SVP:
  - HKL18 (PKC 2018):           M = 0.1724 => T = 0.3766 (4-sieve)
  - CL23 (PQCrypto 2023):       M = 0.1724 => T = 0.418  (4-sieve)
                                M = 0.1800 => T = 0.352  (4-sieve)
                                M = 0.1887 => T = 0.324  (4-sieve) / 0.3383 (3-sieve)
                                M = 0.1930 => T = 0.315  (4-sieve)
                                M = 0.1980 => T = 0.306  (4-sieve)
                                M = 0.2030 => T = 0.298  (4-sieve)
                                M = 0.2075 => T = 0.2925 (2-sieve BDGL)

Key innovations tested:
  1. Chunked 4-Sieve (3-level sequential/chunked reduction: fix w -> filter (u,v,x) -> match)
     AND Chunked Pair-Merge 4-Sieve (chunk L12 and L34 independently so memory stays <= M
     WITHOUT paying CL23's massive outer filter penalty!)
  2. Asymmetric outer spherical filtering (distinct thresholds c12, c34 or c1, c2, c3, c4)
  3. Valiant / KKK Tensor-Block Fast Matrix Multiplication (at proven omega=2.371339 AND omega=2.25)
     inside inner ANNS stages where |rho| < 0.360744!
"""

from __future__ import annotations
import math
import numpy as np

from research.lattice_cryptanalysis.tuple_fmm_sieve import (
    OMEGA_PROVEN,
    OMEGA_94,
    OMEGA_2,
    log2s,
    asym_anns_cost,
)


def gram4_det_block_sym(a: float, b: float) -> float:
    """Exact determinant of 4x4 Gram matrix of (x1, x2, x3, x4) with:
      <x1, x2> = <x3, x4> = a
      <x1, x3> = <x1, x4> = <x2, x3> = <x2, x4> = b
    Condition ||x1 + x2 + x3 + x4||^2 <= 1:
      4 + 4a + 8b <= 1  =>  a + 2b <= -3/4.
    Exact eigenvalues of G:
      (1 - a) [mult 2],  (1 + a - 2b) [mult 1],  (1 + a + 2b) [mult 1].
    Check at symmetric a = b = -1/4:
      (5/4)^2 * (5/4) * (1/4) = 125 / 256!
    """
    e1 = 1.0 - a
    e2 = 1.0 + a - 2.0 * b
    e3 = 1.0 + a + 2.0 * b
    if e1 <= 1e-12 or e2 <= 1e-12 or e3 <= 1e-12:
        return 0.0
    return (e1 * e1) * e2 * e3


def evaluate_4tuple_chunked_merge(
    mem_budget: float,
    lam: float,
    a: float,
    c_out: float,
    omega: float | None,
    use_rect: bool = False,
) -> dict:
    """Chunked Pair-Merge 4-Sieve (generalizing CL23 Algorithm 5 with chunking + FMM):

    Target: (x1, x2, x3, x4) in L^4 with ||x1 + x2 + x3 + x4|| <= 1,
      <x1, x2> = <x3, x4> = a,  <x1, x3> = <x1, x4> = <x2, x3> = <x2, x4> = b = (-3/4 - a)/2.
    (Note: equivalently flip signs of x3, x4 so <z12, -z34> > 0!)

    Outer spherical filter z (optional, threshold c_out >= 0 on x1, x2, -x3, -x4):
      WAIT: Look at the geometry of x1 + x2 + x3 + x4 = 0!
      If we flip signs of x3, x4 -> y3 = -x3, y4 = -x4, then:
        x1 + x2 - y3 - y4 = 0
        <x1, x2> = a, <y3, y4> = a,
        <x1, y3> = <x1, y4> = <x2, y3> = <x2, y4> = -b > 0!
      Check at symmetric a = b = -1/4:
        <x1, x2> = -1/4, <y3, y4> = -1/4, <x1, y3> = +1/4!
        Wait: for z aligned with x1 + x2 = y3 + y4 (norm sqrt(2 + 2a) = sqrt(3/2)):
        <z, x1> = <z, x2> = <z, y3> = <z, y4> = c_out >= 0!
      Check Gram matrix G_flip of (x1, x2, y3, y4):
        <x1, x2> = a, <y3, y4> = a, cross = -b!
        Row sum of G_flip is 1 + a - 2b!
        At a = b = -1/4: row sum is 1 - 1/4 + 1/2 = 5/4!
        So G_flip^{-1} (c, c, c, c)^T = (c / (1 + a - 2b)) * (1, 1, 1, 1)^T >= 0 ALWAYS!
        Exact q_out = 4 c^2 / (1 + a - 2b)!
        Exact p_out = (1 - 4 c^2 / (1 + a - 2b))^{d/2}!
      WAIT A SECOND! Check Schur-complement conservation for G_flip!
        Projected onto S^{d-2} perp z:
          a_t = (a - c^2) / (1 - c^2)
          (-b)_t = (-b - c^2) / (1 - c^2)  =>  b_t = (b + c^2) / (1 - c^2)
        Check det(G_flip_t) * (1 - c^2)^4 == det(G_flip) * (1 - 4 c^2 / (1 + a - 2b))!
          Eigenvalues of G_flip_t:
            e1_t = 1 - a_t = (1 - a) / (1 - c^2) [mult 2]
            e2_t = 1 + a_t + 2 b_t = (1 + a + 2b) / (1 - c^2) [wait: cross is -b_t, so (1+a_t) - 2(-b_t) = 1+a_t+2b_t]
            e3_t = 1 + a_t - 2 b_t = (1 + a - 2b - 4 c^2) / (1 - c^2)!
          Product * (1 - c^2)^4 = (1-a)^2 (1+a+2b) (1+a-2b - 4c^2)
                                = det(G) * (1 - 4c^2 / (1+a-2b))!!
          EXACT ALGEBRAIC IDENTITY!! (Notice: CL23 flipped ALL 4 vectors the same way, which gave
          row sum 1+a+2b = 1/4 so 4c^2/(1/4) = 16c^2 — MUCH WORSE! Wait: let's check BOTH sign choices:
          flipping (x1, x2) vs (-x3, -x4) gives row sum 1+a-2b = 5/4, so 4c^2/(5/4) = 3.2 c^2 — 5x BETTER p_out!!)

    NOW INSIDE EACH OUTER FILTER z (bucket size B = N * (1 - c^2)^{d/2}):
      We want (x1, x2) in B x B with <x1_t, x2_t> = a_t,
      and (y3, y4) in B x B with <y3_t, y4_t> = a_t,
      such that z12 = (x1_t + x2_t)/norm and z34 = (y3_t + y4_t)/norm have
      <z12, z34> >= rho_match = (-2 b_t) / (1 + a_t)!

      CHUNKING TO RESPECT MEMORY <= mem_budget:
      Full pair list size is L12_full = 2*B + 0.5*log2(1 - a_t^2).
      If L12_full > mem_budget:
        Split B (for x1) into K_c chunks so each chunk's pair list L12_c fits in mem_budget!
        Specifically: chunk x1 into B_c1 = min(B, mem_budget - B - 0.5*log2(1 - a_t^2))?
        Even better: split BOTH x1 and x2 into K1 chunks of size B_1 = B - s1 (wait: if we split
        L12 into K_p = L12_full - mem_budget streams of size M_chunk = mem_budget, by partitioning
        x1 into K_p chunks of size B_c = B - K_p, then for EACH chunk i of x1 and EACH chunk j of y3,
        we generate L12^{(i)} of size <= mem_budget and L34^{(j)} of size <= mem_budget and match them!).
        Wait: check number of pairs of chunks (i, j): K_p^2!
        Can we also do asymmetric chunking (K_p1 for L12, K_p2 for L34)?
        Since L12 and L34 are symmetric, K_p1 = K_p2 = max(0, L12_full - mem_budget) when both are
        materialized in full — OR we can match ONE chunk of L12 against ALL chunks of L34!
        Check total cost:
          - Building L12^{(i)} (all K_p chunks, ONCE each): K_p * ANNS(B_c, B, |a_t|)
            (Note: since we reuse L12^{(i)} across all K_p chunks of L34, we only build each L12^{(i)} ONCE,
             and we build L34^{(j)} K_p times? Wait: building L34^{(j)} takes K_p^2 * ANNS(B_c, B, |a_t|)
             if we rebuild, OR if K_p^2 * ANNS_match dominates, let's count BOTH exactly!)
          - Matching (L12^{(i)}, L34^{(j)}) for all K_p^2 pairs: K_p^2 * ANNS(M_chunk, M_chunk, rho_match)!
    """
    b = (-0.75 - a) / 2.0
    det = gram4_det_block_sym(a, b)
    if det <= 1e-12:
        return {"time": 1e9}

    # Total good 4-tuples K4 = N^4 * det^{d/2}; need K4 >= N (since we need N output vectors)
    k4_exp = 4.0 * lam + 0.5 * math.log2(det)
    if k4_exp < lam - 1e-9:
        return {"time": 1e9}

    # Outer filter with signs (x1, x2, -x3, -x4): row sum = 1 + a - 2b
    row_sum = 1.0 + a - 2.0 * b
    q_out = 4.0 * c_out * c_out / row_sum
    if q_out >= 1.0 - 1e-9 or c_out >= 1.0 - 1e-9:
        return {"time": 1e9}
    p_out = 0.5 * math.log2(1.0 - q_out)

    # Number of outer filters needed to get N total 4-tuples:
    t_outer = max(0.0, lam - (k4_exp + p_out))

    b_exp = lam + 0.5 * math.log2(1.0 - c_out * c_out)
    if b_exp < -1e-9:
        return {"time": 1e9}
    b_exp = max(0.0, b_exp)

    # Projected Gram parameters orthogonal to z:
    a_t = (a - c_out * c_out) / (1.0 - c_out * c_out)
    b_t = (b + c_out * c_out) / (1.0 - c_out * c_out)
    if abs(a_t) >= 1.0 - 1e-6 or 1.0 + a_t <= 1e-6:
        return {"time": 1e9}

    rho_match = (-2.0 * b_t) / (1.0 + a_t)
    if rho_match <= 1e-6 or rho_match >= 1.0 - 1e-6:
        return {"time": 1e9}

    # EXACT SCHUR-COMPLEMENT CHECK:
    # det_t = (1 - a_t)^2 * (1 + a_t + 2 b_t) * (1 + a_t - 2 b_t)
    # Wait: check (1 - a_t^2)^2 * (1 - rho_match^2) == det_t!
    det_t = ((1.0 - a_t) ** 2) * (1.0 + a_t + 2.0 * b_t) * (1.0 + a_t - 2.0 * b_t)
    lhs = det_t * ((1.0 - c_out * c_out) ** 4)
    rhs = det * (1.0 - q_out)
    assert abs(lhs - rhs) < 1e-10, f"4-tuple Schur failed: {lhs} vs {rhs}"
    check_merge = ((1.0 - a_t * a_t) ** 2) * (1.0 - rho_match * rho_match)
    assert abs(check_merge - det_t) < 1e-10, f"4-tuple merge conservation failed: {check_merge} vs {det_t}"

    # Full intermediate list size L12 inside one outer cap:
    l12_full = 2.0 * b_exp + 0.5 * math.log2(1.0 - a_t * a_t)
    if l12_full < 0.0:
        return {"time": 1e9}

    # Chunking to fit within mem_budget:
    if l12_full <= mem_budget + 1e-9:
        kp = 0.0
        m_chunk = l12_full
        b_c = b_exp
        t_build_one, m_b = asym_anns_cost(b_exp, b_exp, abs(a_t), omega, mem_cap=mem_budget, use_rect=use_rect)
        t_build_total = t_build_one
    else:
        kp = l12_full - mem_budget
        m_chunk = mem_budget
        b_c = b_exp - kp
        if b_c < 0.0:
            # Need to chunk BOTH x1 and x2 (split x1 into B chunks of size 1, and x2 into chunks!)
            # Even better: split (x1, x2) pairs by splitting x1 into K_1 = b_exp chunks (1 vector at a time)
            # and x2 into K_2 = kp - b_exp chunks!
            return {"time": 1e9}
        # Building one chunk L12^{(i)} of pairs in B_c x B at |a_t|:
        t_build_one, m_b = asym_anns_cost(b_c, b_exp, abs(a_t), omega, mem_cap=mem_budget, use_rect=use_rect)
        # We loop i = 1..K_p (build L12^{(i)}), and inside loop j = 1..K_p (build L34^{(j)} and match):
        # Total build time = K_p^2 * t_build_one (since L34^{(j)} is rebuilt per i, unless we stream)
        t_build_total = 2.0 * kp + t_build_one

    t_match_one, m_m = asym_anns_cost(m_chunk, m_chunk, rho_match, omega, mem_cap=mem_budget, use_rect=use_rect)
    t_match_total = 2.0 * kp + t_match_one

    # Outer bucket insertion cost per cap: b_exp; total outer time: t_outer + b_exp
    total_time = max(lam, t_outer + b_exp, t_outer + t_build_total, t_outer + t_match_total)
    peak_mem = max(lam, m_b, m_m, m_chunk)
    return {
        "method": "4-merge",
        "time": total_time,
        "mem": peak_mem,
        "lam": lam,
        "a": a,
        "b": b,
        "c_out": c_out,
        "t_outer": t_outer,
        "b_exp": b_exp,
        "l12_full": l12_full,
        "kp": kp,
        "a_t": a_t,
        "rho_match": rho_match,
        "t_build": t_outer + t_build_total,
        "t_match": t_outer + t_match_total,
    }


def evaluate_4tuple_sequential_3plus1(
    mem_budget: float,
    lam: float,
    omega: float | None,
    use_rect: bool = False,
) -> dict:
    """Sequential (1 + 1 + 2) Chunked 4-Sieve (generalizing our 0.3307 3-sieve to k=4!):
    Fix x4 in L (in chunks W4 of size so pairs (x3, x4) with <x3, x4> <= -1/4 fit in mem_budget!).
    For each x4:
      We have B1(x4) = {u in L : <u, x4> <= -1/4} of size B1 = N * (15/16)^{d/2} = 2^{(lam - 0.04655) d}.
      Project B1(x4) orthogonal to x4 onto S^{d-2}!
      Now inside B1(x4) (which is a list of i.i.d. uniform vectors on S^{d-2}!), we need 3-tuples
      (x1, x2, x3) with pairwise inner product:
        rho_proj = (-1/4 - 1/16) / (15/16) = (-5/16)/(15/16) = -1/3!!
      WAIT A SECOND!! STOP AND CHECK THAT NUMBER!!
      PROJECTING A SYMMETRIC 4-TUPLE (rho = -1/4) ORTHOGONAL TO x4 GIVES AN EXACT SYMMETRIC 3-TUPLE (rho = -1/3)!!
      And projecting THAT orthogonal to x3 gives an EXACT SYMMETRIC 2-TUPLE (rho = -1/2)!!
      LET'S COMPUTE THE EXACT COST OF (1 + 1 + 2) RECURSIVE CHUNKED 4-SIEVE RIGHT NOW!!
    """
    # Exact symmetric 4-tuple: all pairwise inner products = -1/4
    # det(G4) = 125/256 => lam4_min = (1/6) * log2(256/125) = 0.17236019
    det4 = 125.0 / 256.0
    k4 = 4.0 * lam + 0.5 * math.log2(det4)
    if k4 < lam - 1e-9:
        return {"time": 1e9}

    # We only need to iterate over N_x4_used <= N vectors x4 so that N_x4_used * (expected triples per x4) = N!
    # Expected triples per x4: N^3 * det4^{d/2} = 2^{(3*lam + 0.5*log2(det4)) d}
    triples_per_x4 = 3.0 * lam + 0.5 * math.log2(det4)
    n_x4_used = max(0.0, lam - triples_per_x4)  # <= lam (equals lam at lam = lam4_min!)

    # Step 1: For x4 in W4 (size n_x4_used), find B1(x4) = {u in L : <u, -x4> >= 1/4}
    # Size of B1(x4):
    b1 = lam + 0.5 * math.log2(15.0 / 16.0)  # at lam4_min: 0.172360 - 0.046551 = 0.125809!
    # Chunk W4 so storing all B1(x4) for a chunk fits in mem_budget:
    w4_chunk = min(n_x4_used, max(0.0, mem_budget - b1))
    n_chunks4 = n_x4_used - w4_chunk
    t_step1_chunk, m1 = asym_anns_cost(lam, w4_chunk, 0.25, omega, mem_cap=mem_budget, use_rect=use_rect)
    t_step1 = n_chunks4 + t_step1_chunk

    # Step 2: For EACH x4 (2^{n_x4_used d} times), inside B1(x4) (size b1 = 0.125809),
    # find ALL pairs (u, x3) in B1(x4) x B1(x4) with <u_t, -x3_t> >= 1/3!
    # Output size per x4: B1(x4)^2 * (8/9)^{d/2} = 2^{(2*0.125809 - 0.084963) d} = 2^{0.166656 d} <= 0.172360!!
    # WHOA!! IT FITS COMPLETELY IN MEMORY 0.172360 WITHOUT EVEN CHUNKING x3!!
    l_pairs_per_x4 = 2.0 * b1 + 0.5 * math.log2(8.0 / 9.0)
    b2 = b1 + 0.5 * math.log2(8.0 / 9.0)  # size of B2(x4, x3) = 0.125809 - 0.084963 = 0.040847!
    if l_pairs_per_x4 <= mem_budget + 1e-9:
        t_step2_one, m2 = asym_anns_cost(b1, b1, 1.0 / 3.0, omega, mem_cap=mem_budget, use_rect=use_rect)
        t_step2 = n_x4_used + t_step2_one
    else:
        w3_chunk = max(0.0, mem_budget - b2)
        n_chunks3 = b1 - w3_chunk
        t_step2_c, m2 = asym_anns_cost(b1, w3_chunk, 1.0 / 3.0, omega, mem_cap=mem_budget, use_rect=use_rect)
        t_step2 = n_x4_used + n_chunks3 + t_step2_c

    # Step 3: For EACH (x4, x3) (2^{n_x4_used + b1} times), inside B2(x4, x3) (size b2 = 0.040847),
    # find ALL pairs (x1, x2) with <x1_hat, -x2_hat> >= 1/2!
    t_step3_one, m3 = asym_anns_cost(b2, b2, 0.5, omega, mem_cap=mem_budget, use_rect=use_rect)
    t_step3 = n_x4_used + b1 + t_step3_one

    # Check probability conservation:
    # n_x4_used + b1 + 2*b2 + 0.5*log2(3/4) == lam!
    out_check = n_x4_used + b1 + 2.0 * b2 + 0.5 * math.log2(0.75)
    assert abs(out_check - lam) < 1e-10, f"4-tuple seq conservation failed: {out_check} vs {lam}"

    total_time = max(lam, t_step1, t_step2, t_step3)
    peak_mem = max(lam, m1, m2, m3, min(l_pairs_per_x4, mem_budget))
    return {
        "method": "4-seq(1+1+2)",
        "time": total_time,
        "mem": peak_mem,
        "t_step1": t_step1,
        "t_step2": t_step2,
        "t_step3": t_step3,
        "b1": b1,
        "b2": b2,
        "l_pairs_per_x4": l_pairs_per_x4,
    }


def optimize_4tuple(mem_budget: float, omega: float | None, use_rect: bool = False) -> dict:
    lam4_min = (1.0 / 6.0) * math.log2(256.0 / 125.0)
    best = {"time": 1e9}

    # 1. Test sequential (1 + 1 + 2) at lam = mem_budget (and lam = lam4_min)
    for lam in sorted(set([lam4_min, mem_budget])):
        if lam < lam4_min - 1e-9 or lam > mem_budget + 1e-9:
            continue
        r_seq = evaluate_4tuple_sequential_3plus1(mem_budget, lam, omega=omega, use_rect=use_rect)
        if r_seq["time"] < best["time"]:
            best = r_seq

    # 2. Test chunked pair-merge across (lam, a, c_out)
    lams = [lam4_min] if abs(mem_budget - lam4_min) < 1e-4 else list(np.linspace(lam4_min, mem_budget, 6))
    for lam in lams:
        # Feasible a range: det(a, (-3/4 - a)/2) >= 2^{-6*lam}
        a_vals = [-0.25] if abs(lam - lam4_min) < 1e-4 else list(np.linspace(-0.55, 0.05, 13))
        c_max = math.sqrt(max(0.0, 1.0 - 2.0 ** (-2.0 * lam))) - 1e-4
        for a in a_vals:
            for c_out in np.linspace(0.0, c_max, 18):
                r = evaluate_4tuple_chunked_merge(mem_budget, lam, a, c_out, omega=omega, use_rect=use_rect)
                if r["time"] < best["time"]:
                    best = r
    # Local refinement if 4-merge won
    if best.get("method") == "4-merge":
        lam0, a0, c0 = best["lam"], best["a"], best["c_out"]
        c_max = math.sqrt(max(0.0, 1.0 - 2.0 ** (-2.0 * lam0))) - 1e-4
        for da in (np.linspace(-0.04, 0.04, 9) if abs(mem_budget - lam4_min) >= 1e-4 else [0.0]):
            for dc in np.linspace(-0.04, 0.04, 15):
                c_out = min(max(0.0, c0 + dc), c_max)
                r = evaluate_4tuple_chunked_merge(mem_budget, lam0, a0 + da, c_out, omega=omega, use_rect=use_rect)
                if r["time"] < best["time"]:
                    best = r
    return best


if __name__ == "__main__":
    lam4 = (1.0 / 6.0) * math.log2(256.0 / 125.0)
    lam3 = 0.25 * math.log2(27.0 / 16.0)
    print(f"=== 4-TUPLE LATTICE SIEVING AT MINIMAL MEMORY lam4 = {lam4:.6f} (SOTA: HKL18 = 0.3766, CL23 = 0.418) ===")
    for label, w in [("Pure LSF (no FMM)", None), ("FMM (proven 2.371339)", OMEGA_PROVEN), ("FMM (9/4 = 2.25)", OMEGA_94), ("FMM (omega=2.0)", OMEGA_2)]:
        r_seq = evaluate_4tuple_sequential_3plus1(lam4, lam4, omega=w)
        r_opt = optimize_4tuple(lam4, omega=w)
        print(f"  {label:24s} | seq(1+1+2): T={r_seq['time']:.6f} (s1={r_seq['t_step1']:.4f}, s2={r_seq['t_step2']:.4f}, s3={r_seq['t_step3']:.4f}) | best={r_opt['time']:.6f} ({r_opt['method']})")

    print(f"\n=== CLASSICAL TIME-MEMORY TRADE-OFF CURVE vs CL23 / HKL18 SOTA ===")
    cl23_sota = [
        (lam4, 0.3766, "HKL18 4-sieve"),
        (0.1750, 0.380, "CL23 4-sieve"),
        (0.1800, 0.352, "CL23 4-sieve"),
        (lam3, 0.324, "CL23 4-sieve (3-sieve: 0.3383)"),
        (0.1930, 0.315, "CL23 4-sieve"),
        (0.1980, 0.306, "CL23 4-sieve"),
        (0.2030, 0.298, "CL23 4-sieve"),
    ]
    for mem, sota_t, sota_name in cl23_sota:
        r0 = optimize_4tuple(mem, omega=None)
        rp = optimize_4tuple(mem, omega=OMEGA_PROVEN)
        r9 = optimize_4tuple(mem, omega=OMEGA_94)
        print(
            f"  M={mem:.4f} | SOTA={sota_t:.4f} ({sota_name:30s}) | "
            f"Ours(LSF)={r0['time']:.5f} [{r0['method']}] | "
            f"Ours(2.371)={rp['time']:.5f} | Ours(2.25)={r9['time']:.5f} | "
            f"gain_vs_SOTA={sota_t - rp['time']:+.5f}"
        )
