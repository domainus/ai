#!/usr/bin/env python3
"""
Item 3 (Part 1 - 100% Zero-Float Exact Rational Verification of FIPS 203 Compression Biases,
Compress_1 Asymmetry, Kurtosis kappa_4 = -eta/4, and Small-kn Exact Fraction Convolution Cross-Check).
"""

from fractions import Fraction
import math

Q = 3329

def compress_d(x, d):
    """Exact FIPS 203 Compress_d(x) = floor((2^d / q) * x + 1/2) mod 2^d."""
    return ((x * (1 << (d + 1)) + Q) // (2 * Q)) % (1 << d)

def decompress_d(y, d):
    """Exact FIPS 203 Decompress_d(y) = floor((q / 2^d) * y + 1/2)."""
    return (y * 2 * Q + (1 << d)) // (1 << (d + 1))

def center_mod_q(x):
    x %= Q
    return x - Q if x > Q // 2 else x

def exact_psi_d(d):
    """Exact rational PMF of c_d = (Decompress_d(Compress_d(x)) - x) mod+- q for x ~ Unif(Z_q)."""
    pmf = {}
    for x in range(Q):
        y = compress_d(x, d)
        xd = decompress_d(y, d)
        err = center_mod_q(xd - x)
        pmf[err] = pmf.get(err, Fraction(0)) + Fraction(1, Q)
    assert sum(pmf.values()) == Fraction(1)
    return pmf

def exact_cbd(eta):
    """Exact rational PMF of CBD_eta on {-eta..eta}."""
    denom = 4 ** eta
    return {v: Fraction(math.comb(2 * eta, eta + v), denom) for v in range(-eta, eta + 1)}

print("=== 1. EXACT FIPS 203 Compress_1 DECODING FAILURE SETS (q = 3329) ===")
fail_m0 = [d for d in range(-1664, 1665) if compress_d(d % Q, 1) != 0]
d1_1 = decompress_d(1, 1)
fail_m1 = [d for d in range(-1664, 1665) if compress_d((d1_1 + d) % Q, 1) != 1]
ok_m0 = [d for d in range(-1664, 1665) if compress_d(d % Q, 1) == 0]
ok_m1 = [d for d in range(-1664, 1665) if compress_d((d1_1 + d) % Q, 1) == 1]
print(f"  Decompress_1(0) = {decompress_d(0, 1)}, Decompress_1(1) = {d1_1}")
print(f"  m=0 safe interval: [{min(ok_m0)}, {max(ok_m0)}] (size {len(ok_m0)}) => fails iff |Delta| >= 833")
print(f"  m=1 safe interval: [{min(ok_m1)}, {max(ok_m1)}] (size {len(ok_m1)}) => fails iff Delta >= +832 or Delta <= -833")
assert min(ok_m0) == -832 and max(ok_m0) == 832
assert min(ok_m1) == -832 and max(ok_m1) == 831

print("\n=== 2. EXACT RATIONAL COMPRESSION BIAS & VARIANCE FOR ALL FIPS 203 d in {1, 4, 5, 10, 11} ===")
print(f"  {'d':>2} | {'Exact E[c_d]':>14} | {'Formula':>14} | {'Float E[c_d]':>12} | {'Exact Var(c_d)':>22} | {'Float Var':>10} | {'Support'}")
print("  " + "-" * 98)
for d in [1, 4, 5, 10, 11]:
    pmf = exact_psi_d(d)
    mean = sum(k * p for k, p in pmf.items())
    var = sum((k - mean) ** 2 * p for k, p in pmf.items())
    # Check DeepCoder's formula: (1/q) * floor((q + 2^d) / 2^(d+1))? Let's test exact sign & value!
    formula = Fraction((Q + (1 << d)) // (1 << (d + 1)), Q)
    match_str = "EXACT" if mean == formula else f"diff={mean-formula}"
    print(f"  {d:>2} | {str(mean):>14} | {str(formula):>14} | {float(mean):>+12.6f} | {str(var):>22} | {float(var):>10.4f} | [{min(pmf)}, {max(pmf)}] ({match_str})")

print("\n=== 3. EXACT RATIONAL CBD_eta MOMENTS & PLATYKURTIC EXCESS KURTOSIS ===")
for eta in [2, 3]:
    pmf = exact_cbd(eta)
    m2 = sum(k * k * p for k, p in pmf.items())
    m4 = sum((k ** 4) * p for k, p in pmf.items())
    kappa4 = m4 - 3 * m2 * m2
    var_sq = m4 - m2 * m2
    assert kappa4 == Fraction(-eta, 4)
    assert var_sq == Fraction(eta * (2 * eta - 1), 4)
    print(f"  CBD_{eta}: Var(X) = {m2}, E[X^4] = {m4}, kappa_4 = {kappa4} < 0 (platykurtic!), Var(X^2) = {var_sq}")

print("\n=== 4. BIT-FOR-BIT SMALL-kn EXACT FRACTION CONVOLUTION REFERENCE (kn = 4, 8, 16) ===")
def convolve_exact(a, b):
    out = {}
    for k1, p1 in a.items():
        for k2, p2 in b.items():
            k = k1 + k2
            out[k] = out.get(k, Fraction(0)) + p1 * p2
    return out

def product_dist(a, b):
    out = {}
    for k1, p1 in a.items():
        for k2, p2 in b.items():
            k = k1 * k2
            out[k] = out.get(k, Fraction(0)) + p1 * p2
    return out

def poly_pow_exact(d, exp):
    res = {0: Fraction(1)}
    base = dict(d)
    while exp > 0:
        if exp & 1:
            res = convolve_exact(res, base)
        base = convolve_exact(base, base)
        exp >>= 1
    return res

# Exact ML-KEM-512 single-coordinate pair distribution: e*r - s*(e1 + c_10)
cbd3 = exact_cbd(3)
cbd2 = exact_cbd(2)
psi10 = exact_psi_d(10)
psi4 = exact_psi_d(4)
e1_cu = convolve_exact(cbd2, psi10)
neg_s_e1cu = product_dist({-k: p for k, p in cbd3.items()}, e1_cu)
er = product_dist(cbd3, cbd3)
e2_cv = convolve_exact(cbd2, psi4)

for kn in [4, 8, 16]:
    # Exact convolution of er^kn * neg_s_e1cu^kn * e2_cv
    dist = convolve_exact(convolve_exact(poly_pow_exact(er, kn), poly_pow_exact(neg_s_e1cu, kn)), e2_cv)
    assert sum(dist.values()) == Fraction(1)
    # Tail probability P(Delta >= 120) and P(Delta <= -120)
    p_pos = sum(p for k, p in dist.items() if k >= 120)
    p_neg = sum(p for k, p in dist.items() if k <= -120)
    print(f"  kn={kn:>2} (exact Fraction): P(Delta>=120) = {float(p_pos):.12e}, P(Delta<=-120) = {float(p_neg):.12e}, ratio = {float(p_pos/p_neg):.8f}")
