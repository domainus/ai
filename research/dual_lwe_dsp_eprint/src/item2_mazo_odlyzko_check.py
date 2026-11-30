#!/usr/bin/env python3
r"""
Item 2 (Analytical & Exact-Rational Verification):
1. Exhaustive ZERO-FLOAT proof check of the Finite-q Prime-q Rank-Stratification Theorem:
     E_{A ~ Unif(Z_q^{m x n})}[ T_r^Z(Lambda_q^perp(A) cap R*B^m \ {0}) ]
       = sum_{d=0}^{r-1} q^{-n*d} * N_{r,d}^{(q)}(R, m)
   by exhaustively enumerating ALL q^{m*n} matrices A in Z_q^{m x n} on q=5, m=3, n=1 (125 matrices),
   for r = 2, 3, 4 (exact rational match to ZERO error!).
2. Exact numerical verification of the corrected m-dimensional Mazo-Odlyzko Z^m Poisson bound
   vs. the flawed 1D smoothing threshold on ML-KEM-512/768/1024 (q = 3329) and small q.
"""

from fractions import Fraction
from itertools import product
import math

# ============================================================================
# 1. EXHAUSTIVE EXACT-RATIONAL PROOF CHECK OF FINITE-q RANK-STRATIFICATION
# ============================================================================
q = 5
m = 3
n = 1
R2 = 2  # integer ball in Z^3 of norm^2 <= 2 (18 nonzero integer vectors: 6 of norm 1, 12 of norm sqrt(2))

# All nonzero integer points in Z^3 with ||v||^2 <= R2
B_pts = [
    v for v in product(range(-2, 3), repeat=m)
    if 0 < sum(x * x for x in v) <= R2
]
B_set = set(B_pts)

def rank_mod_q(vecs, q):
    """Exact rank over F_q of a list of integer vectors."""
    if not vecs:
        return 0
    M = [[x % q for x in v] for v in vecs]
    rows, cols = len(M), len(M[0])
    rk = 0
    for col in range(cols):
        piv = None
        for r in range(rk, rows):
            if M[r][col] % q != 0:
                piv = r
                break
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        inv = pow(M[rk][col], -1, q)
        for c in range(col, cols):
            M[rk][c] = (M[rk][c] * inv) % q
        for r in range(rows):
            if r != rk and M[r][col] != 0:
                fac = M[r][col]
                for c in range(col, cols):
                    M[r][c] = (M[r][c] - fac * M[rk][c]) % q
        rk += 1
    return rk

# Direct exhaustive average over ALL q^(m*n) = 125 matrices A in Z_5^{3 x 1}
total_A = q ** (m * n)
sum_T2 = 0
sum_T3 = 0
sum_T4 = 0
for a_col in product(range(q), repeat=m):
    # Lambda_q^perp(A) cap R*B^m \ {0}
    W = [v for v in B_pts if sum(a_col[i] * v[i] for i in range(m)) % q == 0]
    W_set = set(W)
    sum_T2 += len(W)
    pair_cnt = {}
    for v1 in W:
        for v2 in W:
            s = (v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2])
            pair_cnt[s] = pair_cnt.get(s, 0) + 1
    for v3 in W:
        neg = (-v3[0], -v3[1], -v3[2])
        sum_T3 += pair_cnt.get(neg, 0)
    sum_T4 += sum(c * c for c in pair_cnt.values())

E_T2_direct = Fraction(sum_T2, total_A)
E_T3_direct = Fraction(sum_T3, total_A)
E_T4_direct = Fraction(sum_T4, total_A)

# Rank-stratification RHS: sum_{d=0}^{r-1} q^{-n*d} * N_{r,d}^{(q)}(R, m)
# r = 2: v1 in B_pts, v2 = -v1 in B_pts
N2 = {0: 0, 1: 0}
for v1 in B_pts:
    d = rank_mod_q([v1], q)
    N2[d] += 1
E_T2_thm = sum(Fraction(N2[d], q ** (n * d)) for d in N2)

# r = 3: (v1, v2) in B_pts^2 with -(v1+v2) in B_pts
N3 = {0: 0, 1: 0, 2: 0}
for v1 in B_pts:
    for v2 in B_pts:
        v3 = (-v1[0] - v2[0], -v1[1] - v2[1], -v1[2] - v2[2])
        if v3 in B_set:
            d = rank_mod_q([v1, v2], q)
            N3[d] += 1
E_T3_thm = sum(Fraction(N3[d], q ** (n * d)) for d in N3)

# r = 4: (v1, v2, v3) in B_pts^3 with -(v1+v2+v3) in B_pts
N4 = {0: 0, 1: 0, 2: 0, 3: 0}
for v1 in B_pts:
    for v2 in B_pts:
        for v3 in B_pts:
            v4 = (-v1[0] - v2[0] - v3[0], -v1[1] - v2[1] - v3[1], -v1[2] - v2[2] - v3[2])
            if v4 in B_set:
                d = rank_mod_q([v1, v2, v3], q)
                N4[d] += 1
E_T4_thm = sum(Fraction(N4[d], q ** (n * d)) for d in N4)

assert E_T2_direct == E_T2_thm, f"T2 mismatch: {E_T2_direct} vs {E_T2_thm}"
assert E_T3_direct == E_T3_thm, f"T3 mismatch: {E_T3_direct} vs {E_T3_thm}"
assert E_T4_direct == E_T4_thm, f"T4 mismatch: {E_T4_direct} vs {E_T4_thm}"

print("=== 1. EXHAUSTIVE EXACT-RATIONAL RANK-STRATIFICATION VERIFICATION (q=5, m=3, n=1, all 125 matrices A) ===")
print(f"  |B_Z(R)| = {len(B_pts)} (R^2 = {R2} < q^2 = {q*q} => N_{{r,0}} = 0 verified: {N2[0]==0 and N3[0]==0 and N4[0]==0})")
print(f"  r=2: N_2 = {N2} => E[T_2^Z] = {E_T2_direct} == {E_T2_thm} [EXACT!]")
print(f"  r=3: N_3 = {N3} => E[T_3^Z] = {E_T3_direct} == {E_T3_thm} [EXACT!]")
print(f"  r=4: N_4 = {N4} => E[T_4^Z] = {E_T4_direct} == {E_T4_thm} [EXACT!]")

# ============================================================================
# 2. CORRECTED m-DIMENSIONAL MAZO-ODLYZKO POISSON BOUND VS 1D THRESHOLD
# ============================================================================
print("\n=== 2. CORRECTED m-DIMENSIONAL MAZO-ODLYZKO Z^m POISSON EXCESS CHECK ===")
c_sieve = 0.5 * math.log2(4.0 / 3.0)
print(f"  BDGL list-size exponent c = {c_sieve:.6f}, 2^c = {2**c_sieve:.6f}")
print(f"  {'Regime':<34} | {'m':>4} | {'q^(n/m)':>8} | {'alpha=R^2/m':>11} | {'Mazo-Odlyzko (1+2e^-2pi^2 a)^m - 1':>34}")
print("  " + "-" * 102)
for label, m_dim, q_pow in [
    ("Flawed 1D threshold sqrt(e)/2^c", 400, math.sqrt(math.e) / (2 ** c_sieve)),
    ("Corrected m-D threshold (eps=1e-6)", 400, math.sqrt(math.e * math.log(2 * 400 / 1e-6)) / (math.sqrt(math.pi) * (2 ** c_sieve))),
    ("Small q=17 (n/m=1/2, m=400)", 400, math.sqrt(17.0)),
    ("ML-KEM q=3329 (n/m=1/2, m=400)", 400, math.sqrt(3329.0)),
    ("ML-KEM q=3329 (n/m=1/2, m=870)", 870, math.sqrt(3329.0)),
]:
    alpha = ((2 ** (2 * c_sieve)) * (q_pow ** 2)) / (2.0 * math.pi * math.e)
    expo = -2.0 * (math.pi ** 2) * alpha
    if expo < -700:
        excess_str = f"~ 2*{m_dim}*e^({expo:.1f}) < 10^{int((math.log(2*m_dim) + expo)/math.log(10))}"
    else:
        log_tot = m_dim * math.log1p(2.0 * math.exp(expo))
        if log_tot > 20:
            excess_str = f"exp({log_tot:.2f}) = {math.exp(log_tot):.2e} (BLOWUP!)"
        else:
            excess_str = f"{math.expm1(log_tot):.4e}"
    print(f"  {label:<34} | {m_dim:>4} | {q_pow:>8.3f} | {alpha:>11.4f} | {excess_str:>34}")
