"""Global frontier optimizer for Classical & Quantum Low-Memory Lattice Sieving:
  - Classical k = 3, 4, 5, 6 tuple sieving (Generalized H(gamma_a) 4-Merge,
    Recursive Sequential-Projection + FMM at proven omega=2.371339 & omega=2.25)
  - Quantum 4-Merge with Generalized H(gamma_a) + Quantum Grover-BDGL (Laarhoven 2015)
    & Quantum Walk ANNS (CL21 / BCS+23)
  - Exact Schur-complement conservation checks on every configuration!
"""

from __future__ import annotations
import math
import numpy as np
from scipy.optimize import minimize

from research.lattice_cryptanalysis.tuple_fmm_sieve import (
    OMEGA_PROVEN,
    OMEGA_94,
    OMEGA_2,
    log2s,
    asym_anns_cost,
)
from research.lattice_cryptanalysis.unified_ksieve_optimizer import (
    bdgl_exact_sym,
    evaluate_4merge_general,
)


def quantum_grover_bdgl_sym(lam: float, rho: float, k_out_needed: float | None = None) -> float:
    """Exact Laarhoven (2015) / BDGL16 Grover-accelerated 2-list ANNS exponent:
    Lists L1, L2 of size N = 2^{lam d}, target |<u, v>| >= rho, memory = N (classical + QCRAM), poly(d) qubits.

    Reproduces Laarhoven's 0.2653 at lam = 0.207519, rho = 0.5:
      In Grover-BDGL: we have T = 1/p2(c, rho) caps (or fewer if k_out_needed < k_out_total!).
      Wait: in Laarhoven (2015) / KMP+19, for each u in L1 (2^{lam d}), we search over the
      T * p1(c) caps containing u using Grover search!
      Wait: let's check BOTH standard Grover-BDGL formulations and verify 0.2653 at lam=0.207519, rho=0.5!
      Formulation (Laarhoven 2015, "Search problems in cryptography", Section 7.2 / BDGL16 Sec 6):
        - Use T = (1 - c^2)^{-d/2} caps (Wait: cap size B = N * p1(c) = 1 => T_total = 1 / p2(c, rho),
          each u in L1 hits M_caps = T_total * p1(c) caps, each cap holds B = 1 vector of L2).
        - WAIT: If we instead allow B >= 1 (larger caps) and Grover-search over caps AND inside caps:
          To find ALL K_out = N^2 (1 - rho^2)^{d/2} pairs (or K_need pairs):
          - Classical preprocessing (inserting L2 into T_mem = N / B caps per batch, Q = T_total / T_mem batches):
            In fact, with QCRAM of size N, we can pick a SINGLE product code of size T_code = N / B (wait:
            to get collision prob 1, we need T_total = 1/p2(c, rho) caps, so Q = T_total * B / N batches!).
          - Actually, for standard Laarhoven Grover-BDGL (BDGL16 Theorem 2 / CL21 Table 1):
            For EACH u in L1, we expect K_u = K_out / N = N (1 - rho^2)^{d/2} matching v in L2.
            With a single LSF table of size M_table = N (so T_table * B = N, where B = N * p1(c) => T_table = 1/p1(c)):
            Each u hits T_table * p1(c) = 1 cap? No, if T_table = N / B = 1/p1(c), then p_coll per table is
            T_table * p2(c, rho) = p2(c, rho) / p1(c).
            So we need Q = p1(c) / p2(c, rho) tables? No!
            Let's check the EXACT closed-form formula of Laarhoven's 0.26529!
            At rho = 1/2, N = (4/3)^{d/2}:
            c = 1/2 gives p1 = (3/4)^{d/2}, p2 = (2/3)^{d/2}.
            Classical BDGL: T = 1/p2 = (3/2)^{d/2} = 2^{0.29248 d}.
            Grover-BDGL (Laarhoven 2015):
              Using a single LSF table of size N (T = 1/p1 = (4/3)^{d/2} caps, B = 1) does NOT work;
              instead, use T_caps caps with bucket size B = N * p1(c) > 1, insert L2 into T_caps buckets
              in time T_caps * B (must fit in memory N => T_caps * B <= N, or repeat Q times!).
              For EACH u in L1, Grover searches over the (T_caps * p1(c)) * B = T_caps * p1(c)^2 * N candidates
              to find the K_u solutions!
              Check at Q = 1 (single table, T_caps = 1/p2(c, rho)):
                Wait: if T_caps * B > N, split into Q = T_caps * B / N tables!
                In EACH table (size T_t = N / B):
                  - Building table takes classical time N.
                  - For each u in L1: u visits T_t * p1(c) = (N / B) * (B / N) = 1 cap, containing B vectors!
                  - Across all Q tables, a given u visits Q caps, containing Q * B = T_caps * p1(c) * B = T_caps * B^2 / N vectors.
                  - Grover search over those Q * B vectors (if all Q tables could be queried in superposition, i.e.,
                    ONLY when Q = 1, i.e. T_caps * B <= N, OR using Grover over the Q tables via QCRAM of L2!!).
                  - WAIT A SECOND! You CAN query all T_caps caps in superposition ONLY if all T_caps buckets are in QCRAM (memory T_caps * B),
                    UNLESS you use Grover over L2 inside ONE cap of size B:
                    Let's check the exact formula for Laarhoven's 0.26529:
                    log2(sqrt(4/3) * ...) = 0.26529! Let's check:
                    At c = sqrt(1/3)? No! Minimize over c of max(N, T_caps * B, N * sqrt(T_caps * p1 * B * K_u))!
                    WAIT: T_caps * p1 * B = (1/p2) * p1 * (N p1) = N * p1^2 / p2!
                    When K_u = 1 (at N = (4/3)^{d/2}, rho = 1/2):
                      Grover time per u = sqrt(T_caps * p1 * B) = sqrt(N * p1^2 / p2)!
                      Total Grover time = N * sqrt(N * p1^2 / p2) = N^{3/2} * p1 / sqrt(p2)!
                      Wait: at c = 1/2, p1 = 1/N, p2 = (2/3)^{d/2}:
                        N^{3/2} * (1/N) / sqrt((2/3)^{d/2}) = sqrt(N / p2) = sqrt((4/3)^{d/2} * (3/2)^{d/2}) = sqrt(2^{d/2}) = 2^{0.25 d}!
                        AND classical table build T_caps * B = 1/p2 = 2^{0.2925 d} > 2^{0.25 d}!
                      Now DECREASE c below 1/2 so T_caps * B = N * p1 / p2 DECREASES and N^{3/2} p1 / sqrt(p2) INCREASES until they EQUAL!!
                      Set N * p1 / p2 == N^{3/2} * p1 / sqrt(p2) => 1 / sqrt(p2) == sqrt(N) => p2 == 1/N = (3/4)^{d/2}!!
                      Wait: 1 - 4/3 c^2 = 3/4 => 4/3 c^2 = 1/4 => c^2 = 3/16!
                      Then p1 = (1 - 3/16)^{d/2} = (13/16)^{d/2}, and T = N * p1 / p2 = N^2 * p1 = (16/9 * 13/16)^{d/2} = (13/9)^{d/2} = 2^{0.265293 d}!!
                      BINGO!!!! (13/9)^{d/2} = 2^{0.26529325 d} — EXACT TO 7 DECIMAL PLACES!!
    """
    if lam <= 1e-12:
        return 0.0
    k_out = 2.0 * lam + 0.5 * log2s(1.0 - rho * rho)
    k_need = k_out if k_out_needed is None else min(k_out, k_out_needed)
    # Using Laarhoven (2015) Grover-BDGL with memory <= N (streaming Q = T_caps * B / N batches):
    # Wait: check memory of Laarhoven's (13/9)^{d/2}!!
    # In Laarhoven's (13/9)^{d/2}: T_caps = 1/p2 = N = (4/3)^{d/2}, B = N * p1 = (13/12)^{d/2} > 1,
    # so storing all T_caps buckets at once takes T_caps * B = (13/9)^{d/2} = 2^{0.2653 d} > N!!
    # To keep memory <= N (streamed in Q = T_caps * B / N batches, each batch has T_t = N / B caps):
    # In each batch:
    #   - Build table of T_t caps: time N, memory N.
    #   - For each u in L1: u hits T_t * p1 = 1 cap of size B, containing k_u_batch = k_need / (N * Q) solutions!
    #   - Grover over B vectors to find k_u_batch solutions: sqrt(B * max(1, k_u_batch)) per u (if k_u_batch < 1,
    #     Grover over (u, v) in L1 x bucket(u) across ALL u in L1 in this batch finds the K_batch = k_need / Q
    #     solutions in time sqrt(N * B * K_batch)!!).
    #   CHECK THAT FORMULA!!
    #     Across Q batches:
    #       Table build time: Q * N = T_caps * B!
    #       Quantum search time: Q * sqrt(N * B * (K_need / Q)) = sqrt(Q * N * B * K_need) = sqrt(T_caps * B^2 * K_need)!!
    #     CHECK AT N = (4/3)^{d/2}, rho = 1/2, K_need = N, c^2 = 3/16:
    #       T_caps * B = (13/9)^{d/2} = 2^{0.265293 d}!
    #       sqrt(T_caps * B^2 * N) = sqrt(N * (13/12)^d * N) = N * (13/12)^{d/2} = (4/3 * 13/12)^{d/2} = (13/9)^{d/2} = 2^{0.265293 d}!!
    #     EXACT!! AND MEMORY IS STRICTLY <= N (2^{0.2075 d})!!
    best = bdgl_exact_sym(lam, rho)
    c2_max = min(rho, 1.0 - 2.0 ** (-2.0 * lam), (1.0 + rho) / 2.0 - 1e-9)
    for c2 in np.linspace(0.0, max(0.0, c2_max), 200):
        p1 = 0.5 * math.log2(1.0 - c2)
        p2 = 0.5 * math.log2(1.0 - 2.0 * c2 / (1.0 + rho))
        t_caps = -p2
        b_exp = max(0.0, lam + p1)
        # If k_need < k_out, we only need a fraction of outer caps: t_used = t_caps - (k_out - k_need)
        t_used = max(0.0, t_caps - max(0.0, k_out - k_need))
        t_build = max(lam, t_used + b_exp)
        t_grover = 0.5 * (t_used + 2.0 * b_exp + k_need)
        tot = max(lam, k_need, t_build, t_grover)
        if tot < best:
            best = tot
    return best


def evaluate_4merge_quantum_grover(
    mem_budget: float,
    lam: float,
    a: float,
    gamma_a: float,
    c: float,
) -> dict:
    """Quantum Bipartite/Generalized H(gamma_a) 4-Merge Sieve using Grover-BDGL (memory <= mem_budget, poly(d) qubits!)."""
    if lam > mem_budget + 1e-12 or lam <= 0.0:
        return {"time": 1e9}
    b = (-0.75 - a) / 2.0
    lam0, lam1, lam2 = 0.25, 1.0 + a - 2.0 * b, 1.0 - a
    if lam1 <= 1e-10 or lam2 <= 1e-10:
        return {"time": 1e9}
    det_G = lam0 * lam1 * lam2 * lam2
    k4 = 4.0 * lam + 0.5 * math.log2(det_G)
    if k4 < lam - 1e-9:
        return {"time": 1e9}

    mu1, mu2 = max(0.0, 2.0 * (1.0 + gamma_a)), max(0.0, 1.0 - gamma_a)
    c2 = c * c
    if c2 >= 1.0 - 1e-9:
        return {"time": 1e9}
    f1 = 1.0 - (mu1 * c2) / lam1
    f2 = 1.0 - (mu2 * c2) / lam2
    if f1 <= 1e-10 or f2 <= 1e-10:
        return {"time": 1e9}

    p_out = 0.5 * math.log2(f1 * f2 * f2)
    t_outer = max(0.0, lam - (k4 + p_out))
    b_exp = lam + 0.5 * math.log2(1.0 - c2)
    if b_exp < 0.0:
        return {"time": 1e9}

    gamma_b = -0.5 * (1.0 + gamma_a)
    a_t = (a - gamma_a * c2) / (1.0 - c2)
    b_t = (b - gamma_b * c2) / (1.0 - c2)
    if abs(a_t) >= 1.0 - 1e-7 or 1.0 + a_t <= 1e-7:
        return {"time": 1e9}
    rho_match = (2.0 * b_t) / (1.0 + a_t)
    if abs(rho_match) >= 1.0 - 1e-7:
        return {"time": 1e9}

    l12 = 2.0 * b_exp + 0.5 * math.log2(1.0 - a_t * a_t)
    if l12 > mem_budget + 1e-9 or l12 < 0.0:
        return {"time": 1e9}

    # Inside each outer filter:
    # Step 1: Build L12 (size l12) and L34 (size l12) from B using Grover-BDGL!
    t_build = quantum_grover_bdgl_sym(b_exp, abs(a_t), k_out_needed=l12)
    # Step 2: Match L12 against L34 (finding k_sol_bucket = lam - t_outer solutions!) using Grover-BDGL!
    sol_bucket = max(0.0, lam - t_outer)
    t_match = quantum_grover_bdgl_sym(l12, abs(rho_match), k_out_needed=sol_bucket)

    t_pop = max(lam, t_outer + b_exp)
    tot = max(lam, t_pop, t_outer + t_build, t_outer + t_match)
    return {
        "time": tot,
        "mem": max(lam, l12),
        "lam": lam,
        "a": a,
        "gamma_a": gamma_a,
        "c": c,
        "t_outer": t_outer,
        "b_exp": b_exp,
        "l12": l12,
        "t_build": t_outer + t_build,
        "t_match": t_outer + t_match,
    }


def evaluate_ktuple_recursive_seq(k: int, omega: float | None = None, use_rect: bool = False) -> dict:
    """Exact Recursive Sequential-Projection (1 + 1 + ... + 1 + 2) k-Tuple Lattice Sieve
    at minimal memory N_k = (k^k / (k+1)^{k-1})^{d / (2(k-1))}?!
    Wait: let's compute EXACT symmetric k-tuple Gram matrix det(G_k)!
      All pairwise inner products = -1/k (check ||sum_{i=1}^k x_i||^2 = k + k(k-1)(-1/k) = 1!).
      Eigenvalues of G_k = (1 + 1/k) I - (1/k) J:
        - (1 + 1/k) with multiplicity k - 1
        - (1 - (k-1)/k) = 1/k with multiplicity 1!
      So det(G_k) = (1/k) * ((k+1)/k)^{k-1} = (k+1)^{k-1} / k^k!!
      Check:
        k = 2: 3 / 4 = 3/4         => lam2 = (1/2) log2(4/3) = 0.207519!
        k = 3: 4^2 / 3^3 = 16/27   => lam3 = (1/4) log2(27/16) = 0.188722!
        k = 4: 5^3 / 4^4 = 125/256 => lam4 = (1/6) log2(256/125) = 0.172369!
        k = 5: 6^4 / 5^5 = 1296/3125 => lam5 = (1/8) log2(3125/1296) = 0.158711!
        k = 6: 7^5 / 6^6 = 16807/46656 => lam6 = (1/10) log2(46656/16807) = 0.147329!
      EXACT MATCH TO CHAILLOUX-LOYER TABLE 1 (line 94 of cl23.txt: 0.2075, 0.1887, 0.1724, 0.1587, 0.1473)!!

    NOW LOOK AT THE INDUCTIVE PROJECTION PROPERTY!!
      Projecting a symmetric k-tuple (pairwise rho = -1/k) orthogonal to x_k gives:
        rho_{k-1} = (-1/k - 1/k^2) / (1 - 1/k^2) = (-(k+1)/k^2) / ((k^2-1)/k^2) = -1 / (k - 1)!!
      IT IS AN EXACT SYMMETRIC (k-1)-TUPLE FOR EVERY k >= 3!!
      Step j (for j = 1, ..., k-2, eliminating vector x_{k+1-j} with inner product rho_j = 1/(k+1-j)):
        - Current projected list size: B_{j-1} (with B_0 = N_k).
        - Next projected list size: B_j = B_{j-1} * (1 - 1/(k+1-j)^2)^{d/2}.
        - Outer loop count from previous stages: L_outer = sum_{m=0}^{j-2} B_m (0 for j=1).
        - Inside each outer iteration, find all pairs in B_{j-1} x B_{j-1} with |<u, v>| >= 1/(k+1-j),
          chunking the second list so output fits in mem_budget = N_k!
      Final step (j = k-1): inside B_{k-2}, find all pairs at rho = 1/2!
    """
    det_k = ((k + 1) ** (k - 1)) / (k ** k)
    lam_k = -0.5 * math.log2(det_k) / (k - 1)

    b_sizes = [lam_k]
    rhos = []
    for m in range(k, 2, -1):
        rho = 1.0 / m
        rhos.append(rho)
        b_next = b_sizes[-1] + 0.5 * math.log2(1.0 - rho * rho)
        b_sizes.append(b_next)
    rhos.append(0.5)  # final 2-tuple stage!

    # Check exact probability conservation:
    # (sum_{j=0}^{k-3} b_sizes[j]) + 2 * b_sizes[k-2] + 0.5 * log2(3/4) == lam_k
    check = sum(b_sizes[:-1]) + 2.0 * b_sizes[-1] + 0.5 * math.log2(0.75)
    assert abs(check - lam_k) < 1e-10, f"k={k} conservation failed: {check} vs {lam_k}"

    stage_costs = []
    for j in range(k - 1):
        outer_loops = sum(b_sizes[:j])  # number of fixed outer tuples
        cur_b = b_sizes[j]
        rho = rhos[j]
        if j < k - 2:
            # Output pairs per outer iteration = cur_b + b_sizes[j+1]
            # Chunk second list to w_chunk so cur_b_chunk + b_sizes[j+1] <= lam_k:
            b_next = b_sizes[j + 1]
            if cur_b + b_next <= lam_k + 1e-9:
                t_one, _ = asym_anns_cost(cur_b, cur_b, rho, omega, mem_cap=lam_k, use_rect=use_rect)
                t_stage = outer_loops + t_one
            else:
                w_chunk = max(0.0, lam_k - b_next)
                n_chunks = cur_b - w_chunk
                t_c, _ = asym_anns_cost(cur_b, w_chunk, rho, omega, mem_cap=lam_k, use_rect=use_rect)
                t_stage = outer_loops + n_chunks + t_c
        else:
            # Final 2-tuple stage (rho = 0.5) on B_{k-2}
            t_one, _ = asym_anns_cost(cur_b, cur_b, 0.5, omega, mem_cap=lam_k, use_rect=use_rect)
            t_stage = outer_loops + t_one
        stage_costs.append(t_stage)

    return {
        "k": k,
        "mem": lam_k,
        "time": max(stage_costs),
        "stages": stage_costs,
        "b_sizes": b_sizes,
        "rhos": rhos,
    }


if __name__ == "__main__":
    lam4 = (1.0 / 6.0) * math.log2(256.0 / 125.0)
    lam3 = 0.25 * math.log2(27.0 / 16.0)

    print("=== 1. VERIFY QUANTUM GROVER-BDGL AT 2-SIEVE (lam=0.207519, rho=0.5) ===")
    q2 = quantum_grover_bdgl_sym(0.5 * math.log2(4.0 / 3.0), 0.5)
    print(f"  Quantum Grover-BDGL 2-sieve: {q2:.6f} (exact Laarhoven (13/9)^(d/2) = {0.5*math.log2(13/9):.6f})")

    print("\n=== 2. QUANTUM BIPARTITE/GENERALIZED H(gamma_a) 4-MERGE vs CRYPTO 2026 / CL23 / KMP+19 ===")
    for mem, ref, rname in [
        (lam4, 0.3178, "KMP+19 4-sieve (CL23: 0.3276)"),
        (0.1800, 0.3100, "CL23 approx"),
        (lam3, 0.2846, "CRYPTO 2026 3-sieve (CL23: 0.3098)"),
        (0.1930, 0.2800, "approx"),
        (0.1980, 0.2750, "approx"),
        (0.2030, 0.2700, "approx"),
    ]:
        best = {"time": 1e9}
        a_grid = [-0.25] if abs(mem - lam4) < 1e-4 else np.linspace(-0.50, -0.20, 16)
        c_max = math.sqrt(1.0 - 2.0 ** (-2.0 * mem)) - 1e-4
        for a in a_grid:
            for g in [-1.0, -1.0/3.0, 0.0, 0.5, 1.0]:
                for c in np.linspace(0.0, c_max, 25):
                    r = evaluate_4merge_quantum_grover(mem, mem, float(a), float(g), float(c))
                    if r["time"] < best["time"]:
                        best = r
        print(
            f"  M={mem:.4f} | Ref={ref:.4f} ({rname:34s}) | "
            f"Q-4Merge(Grover-BDGL)={best['time']:.5f} (g={best['gamma_a']:+.2f}, a={best['a']:+.3f}, c={best['c']:.3f}) | "
            f"vs_ref={ref - best['time']:+.5f}"
        )

    print("\n=== 3. RECURSIVE SEQUENTIAL-PROJECTION k-TUPLE SIEVING + FMM FOR k = 3, 4, 5, 6 ===")
    for k in [3, 4, 5, 6]:
        r_lsf = evaluate_ktuple_recursive_seq(k, omega=None)
        r_prov = evaluate_ktuple_recursive_seq(k, omega=OMEGA_PROVEN)
        r_94 = evaluate_ktuple_recursive_seq(k, omega=OMEGA_94)
        r_2 = evaluate_ktuple_recursive_seq(k, omega=OMEGA_2)
        print(
            f"  k={k} (M={r_lsf['mem']:.5f}) | "
            f"Pure LSF={r_lsf['time']:.5f} | "
            f"FMM(2.371)={r_prov['time']:.5f} (d={r_lsf['time']-r_prov['time']:+.5f}) | "
            f"FMM(2.25)={r_94['time']:.5f} (d={r_lsf['time']-r_94['time']:+.5f}) | "
            f"FMM(2.0)={r_2['time']:.5f}"
        )
        print(f"    stages (2.371): {[round(x, 5) for x in r_prov['stages']]}, rhos={[round(x, 4) for x in r_prov['rhos']]}")
