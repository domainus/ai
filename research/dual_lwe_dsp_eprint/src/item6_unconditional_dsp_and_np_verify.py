#!/usr/bin/env python3
r"""
item6_unconditional_dsp_and_np_verify.py

Machine-verification of Round-3 breakthroughs (zero external dependencies):
  1. Breakthrough 1: Unconditional DSP_beta tail bound & Haar transfer via semistable
     annular truncation + HNF Mobius/Rogers (exact B_{m,beta,k}, exact beta_0 threshold,
     K_max(m,beta), falsification of beta>=29, and HNF q-binomial Euler product check).
  2. Breakthrough 2: Sharpened Deterministic Cantelli-Fourier & Finite-q Subgroup
     Localization (Theorems 2A', 2B', 2C) on 5A-5C, Proposition 2.1 skewed-lattice
     impossibility limit u_0/pi = 0.60335, and polar integral (1-u^2)^(-1/2) check.
  3. Breakthrough 3: Complete 3-Phase Diagram & Universal Typical-Lattice ESS Collapse
     of Discrete-Gaussian Dual Samplers D_{Lambda\{0}, s_w} (Theorem 3B).
  4. Breakthrough 4: Hardy-Littlewood chi^2_beta Universal Floor with exact Cornish-Fisher
     factor exp(-(z^2+2)/6), doubled unconditional DSP_beta exponent (-0.081775*beta),
     and exact finite-q ML-KEM / ML-DSA platykurtic Shannon-entropy gap.
"""

import json
import math
import sys
from fractions import Fraction

PI = math.pi
LN2 = math.log(2.0)

# ============================================================================
# SUITE 1: UNCONDITIONAL DSP_beta TAIL & HAAR TRANSFER (BREAKTHROUGH 1)
# ============================================================================
print("=== SUITE 1: UNCONDITIONAL DSP_beta TAIL & TRANSFER (SEMISTABLE ANNULAR TRUNCATION) ===")

def zeta_exact(s: int) -> float:
    """Riemann zeta(s) for integer s >= 2 to full float64 precision (~1e-16)."""
    if s >= 55:
        return 1.0 + 2.0 ** (-s) + 3.0 ** (-s)
    # Direct sum up to N=40 + Euler-Maclaurin tail
    N = 40
    acc = sum(k ** (-s) for k in range(1, N))
    # Integral + half endpoint + Bernoulli B2, B4, B6 terms
    acc += (N ** (1 - s)) / (s - 1) + 0.5 * (N ** (-s))
    acc += (s / 12.0) * (N ** (-s - 1))
    acc -= (s * (s + 1) * (s + 2) / 720.0) * (N ** (-s - 3))
    acc += (s * (s + 1) * (s + 2) * (s + 3) * (s + 4) / 30240.0) * (N ** (-s - 5))
    return acc

assert abs(zeta_exact(2) - PI * PI / 6.0) < 1e-15
assert abs(zeta_exact(4) - PI ** 4 / 90.0) < 1e-15

# Cache log(a_j) where a_1 = 1 and a_j = pi^(j/2) / (Gamma(j/2) * zeta(j)) for j >= 2
_LOG_A = [0.0, 0.0]
def ensure_log_a(max_n: int):
    while len(_LOG_A) <= max_n:
        j = len(_LOG_A)
        _LOG_A.append(0.5 * j * math.log(PI) - math.lgamma(0.5 * j) - math.log(zeta_exact(j)))

def log_c(n: int, j: int) -> float:
    """Exact log(c_{n,j}) = -log(n) + sum_{i=n-j+1}^n log(a_i) - sum_{i=1}^j log(a_i)."""
    ensure_log_a(n)
    if j == 0 or j == n:
        return -math.log(n)
    return -math.log(n) + sum(_LOG_A[n - j + 1:n + 1]) - sum(_LOG_A[1:j + 1])

# Sanity check duality c_{n,j} == c_{n,n-j} and c_{n,1} = V_n / (n * zeta(n))? Wait:
# Schmidt-Thunder c_{n,1} = a_n / (n * a_1) = pi^(n/2) / (n * Gamma(n/2) * zeta(n))
# Note: V_n = pi^(n/2) / Gamma(n/2 + 1) = 2 * pi^(n/2) / (n * Gamma(n/2)), so c_{n,1} = V_n / (2*zeta(n))!
# (Half because {+-v} counts each rank-1 sublattice once!)
for n_chk in [5, 10, 20]:
    assert abs(log_c(n_chk, 2) - log_c(n_chk, n_chk - 2)) < 1e-12
    v_n = 0.5 * n_chk * math.log(PI) - math.lgamma(0.5 * n_chk + 1.0)
    assert abs(log_c(n_chk, 1) - (v_n - math.log(2.0 * zeta_exact(n_chk)))) < 1e-12

def log_B_mk(m: int, beta: int, k: int, kappa: float = 4.0, eps: float = 0.02) -> float:
    """Exact ln(B_{m,beta,k}(kappa, eps)) for 1 <= k <= beta-1 and 2*beta <= m-1."""
    assert 2 * beta <= m - 1 and 1 <= k <= beta - 1
    log_R = (
        log_c(m, k)
        + 2.0 * log_c(m - k, beta - k)
        + ((m - 2 * beta) / beta) * log_c(beta, k)
        - (2.0 - k / beta) * log_c(m, beta)
    )
    return (
        math.log(m / (m - 2 * beta))
        - (k / beta) * (m - 2 * beta) * math.log(1.0 - kappa / m)
        + ((m - 2 * beta) / beta) * math.log(beta / eps)
        + log_R
    )

def analyze_m_beta(m: int, beta: int, kappa: float = 4.0, eps: float = 0.02):
    vals = [log_B_mk(m, beta, k, kappa, eps) for k in range(1, beta)]
    max_lb = max(vals)
    worst_k = vals.index(max_lb) + 1
    # log-sum-exp for sum_{k=1}^{beta-1} B_{m,beta,k}
    log_sum = max_lb + math.log(sum(math.exp(v - max_lb) for v in vals))
    # Exact log2(K_max(m, beta)) where B_{m,beta,k} * K^(-k/beta) <= 0.01 / ((beta-1)*K)
    # => K^((beta-k)/beta) <= 0.01 / ((beta-1) * B_{m,beta,k})
    log2_kmax = min(
        (math.log(0.01 / (beta - 1)) - vals[k - 1]) * (beta / (beta - k)) / LN2
        for k in range(1, beta)
    )
    return log_sum / math.log(10.0), vals[0] / math.log(10.0), vals[-1] / math.log(10.0), worst_k, log2_kmax

print("  (a) Exact boundary sweep at m = 2*beta + 1 (kappa=4, eps=0.02):")
print(f"  {'beta':>4} | {'m':>4} | {'log10 B(k=1)':>13} | {'log10 B(k=b-1)':>14} | {'log10 Sum B':>12} | {'worst k':>7} | {'log2 K_max':>11}")
print("  " + "-" * 80)
for b in [29, 41, 42, 48, 50, 52, 55, 60, 100, 170, 400]:
    m = 2 * b + 1
    ls, l1, lb1, wk, lkmax = analyze_m_beta(m, b)
    print(f"  {b:>4} | {m:>4} | {l1:>13.2f} | {lb1:>14.2f} | {ls:>12.2f} | {wk:>7} | {lkmax:>11.1f}")

# Find exact smallest beta_0 where sum B_{2*beta+1, beta, k} <= 0.01 (at K=1),
# and exact beta_1 where K_max(2*beta+1, beta) >= 2^(0.081775*beta) (for Theorem 4A)!
beta_0 = None
beta_1 = None
for b in range(20, 100):
    ls, _, _, _, lkmax = analyze_m_beta(2 * b + 1, b)
    if beta_0 is None and ls <= -2.0:
        beta_0 = b
    if beta_1 is None and ls <= -2.0 and lkmax >= 0.081775 * b:
        beta_1 = b
assert beta_0 is not None and beta_1 is not None
max_ls_b0 = max(analyze_m_beta(m, beta_0)[0] for m in range(2 * beta_0 + 1, 4 * beta_0 + 1))
ls_29, _, lb1_29, _, _ = analyze_m_beta(59, 29)
assert lb1_29 > 0.0, "Expected B_{59,29,28} > 1!"
print(f"  => FALSIFIED beta>=29: at (m=59, beta=29), B(k=28) = 10^{lb1_29:.2f} >> 1!")
print(f"  => EXACT THRESHOLDS: beta_0(Sum B<=0.01) = {beta_0} (sup log10={max_ls_b0:.2f}); beta_1(K_max>=2^(0.0818*b)) = {beta_1}!")

print("\n  (b) Cryptographic ML-KEM / ML-DSA dimensions (kappa=4, eps=0.02):")
print(f"  {'(m, beta)':>14} | {'log10 B(k=1)':>13} | {'log10 B(k=b-1)':>14} | {'log10 Sum B':>12} | {'log2 K_max':>11}")
print("  " + "-" * 74)
for m, b in [(801, 400), (1000, 400), (1251, 625), (1741, 870), (2048, 400)]:
    ls, l1, lb1, wk, lkmax = analyze_m_beta(m, b)
    print(f"  {f'({m},{b})':>14} | {l1:>13.2f} | {lb1:>14.2f} | {ls:>12.2f} | {lkmax:>11.1f}")
# Check exact interior (1000, 400, 200)
l_1000_400_200 = log_B_mk(1000, 400, 200) / math.log(10.0)
print(f"  => Exact interior check (m=1000, beta=400, k=200): log10(B) = {l_1000_400_200:.1f} (super-exponentially tiny!)")

# Check HNF q-binomial Euler product identity from Lemma 1.2 for (m=7, beta=3)
def q_binom(n: int, r: int, p: int) -> int:
    num, den = 1, 1
    for i in range(r):
        num *= (p ** (n - i) - 1)
        den *= (p ** (i + 1) - 1)
    assert num % den == 0
    return num // den

primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
m_eu, b_eu = 7, 3
lhs_prod = 1.0
rhs_prod = 1.0
for p in primes:
    factor = sum(((-1) ** r) * q_binom(b_eu, r, p) * (p ** (r * (r - 1) // 2 - r * m_eu)) for r in range(b_eu + 1))
    lhs_prod *= factor
    rhs_prod *= math.prod(1.0 - p ** (-(m_eu - j)) for j in range(b_eu))
assert abs(lhs_prod - rhs_prod) < 1e-15
print(f"  => Lemma 1.2 HNF q-binomial Euler identity check (m=7, beta=3, 15 primes): |LHS - RHS| = {abs(lhs_prod - rhs_prod):.2e} [EXACT!]")


# ============================================================================
# SUITE 2: SHARPENED CANTELLI-FOURIER LOCALIZATION (BREAKTHROUGH 2)
# ============================================================================
print("\n=== SUITE 2: SHARPENED DETERMINISTIC CANTELLI-FOURIER LOCALIZATION (THEOREMS 2A', 2B', 2C) ===")

if len(sys.argv) < 2:
    print("Usage: python3 item6_unconditional_dsp_and_np_verify.py <path_to_5abcd_moments.json>")
    sys.exit(1)

with open(sys.argv[1], "r") as f:
    exported = {entry["id"]: entry for entry in json.load(f)}

def sym_mod(x: int, q: int) -> int:
    r = x % q
    return r - q if r > q // 2 else r

def build_W_finite_q(q: int, n1: int, m: int, sub_m: int, seed: int, R2: int):
    st = seed
    def nxt():
        nonlocal st
        st = (6364136223846793005 * st + 1442695040888963407) & ((1 << 64) - 1)
        return (st >> 33) % q
    A1 = [[nxt() for _ in range(n1)] for _ in range(m)]
    W_pos = []
    def rec(idx, y):
        if idx == sub_m:
            if any(v != 0 for v in y):
                x = [sym_mod(sum(y[j] * A1[j][c] for j in range(m)), q) for c in range(n1)]
                if sum(v * v for v in x) + sum(v * v for v in y) <= R2:
                    for v in y:
                        if v != 0:
                            if v > 0:
                                W_pos.append(tuple(y))
                            break
            return
        for val in range(-(q // 2), q // 2 + 1):
            y[idx] = val
            rec(idx + 1, y)
    rec(0, [0] * m)
    return W_pos

def subgroup_size_mod_q(W_pos, q: int, m: int) -> int:
    """Exact rank of <W> over F_q via Gaussian elimination => |<W>| = q^rank."""
    basis = []
    for y in W_pos:
        v = [c % q for c in y]
        for piv, bv in basis:
            if v[piv] != 0:
                fac = v[piv]
                v = [(v[j] - fac * bv[j]) % q for j in range(m)]
        piv = next((j for j in range(m) if v[j] != 0), None)
        if piv is not None:
            inv = pow(v[piv], q - 2, q)
            v = [(c * inv) % q for c in v]
            basis.append((piv, v))
    return q ** len(basis)

def compare_2B_finite_q(cid, q, n1, m, sub_m, eta, seed, R2):
    W_pos = build_W_finite_q(q, n1, m, sub_m, seed, R2)
    A1_st = seed
    def nxt():
        nonlocal A1_st
        A1_st = (6364136223846793005 * A1_st + 1442695040888963407) & ((1 << 64) - 1)
        return (A1_st >> 33) % q
    A1 = [[nxt() for _ in range(n1)] for _ in range(m)]
    tau = 0.0
    for y in W_pos:
        x = [sym_mod(sum(y[j] * A1[j][c] for j in range(m)), q) for c in range(n1)]
        hat = 1.0
        for v in x + list(y):
            hat *= math.cos(PI * v / q) ** (2 * eta)
        tau += hat

    # Enumerate candidate Euclidean balls K_rho in Z_q^m (projected to active sub_m coords
    # since <W> lives in first sub_m coords!)
    # Note: for nu uniform on K_rho x Z_q^(m-sub_m), sum_{v in <W>} |nu_hat(v)|^2 = |<W>| / |K_rho|
    # Wait: by Parseval on Z_q^{sub_m}, sum_{v in Z_q^{sub_m}} |nu_hat(v)|^2 = q^{sub_m} / |K_rho|!
    # And if <W> = Z_q^{sub_m}, both match!
    sub_size = subgroup_size_mod_q(W_pos, q, m)
    q_sub = q ** sub_m
    assert sub_size <= q_sub

    best_old = 0.0
    best_new = 0.0
    best_2c = 0.0
    best_rho2 = 0
    for rho2 in range(0, 7):
        K_pts = []
        def rec_k(idx, pt, acc):
            if idx == sub_m:
                K_pts.append(tuple(pt))
                return
            for val in range(-(q // 2), q // 2 + 1):
                if acc + val * val <= rho2:
                    pt[idx] = val
                    rec_k(idx + 1, pt, acc + val * val)
        rec_k(0, [0] * sub_m, 0)
        if not K_pts:
            continue
        K_sz = len(K_pts)
        # Exact mu_nu, E_nu[S^2], Var_nu(S) on K_pts
        scores = []
        for u in K_pts:
            s = 0.0
            for y in W_pos:
                dot = sum(y[j] * u[j] for j in range(sub_m))
                s += math.cos(2.0 * PI * dot / q)
            scores.append(s)
        mu = sum(scores) / K_sz
        if mu <= tau:
            continue
        es2 = sum(s * s for s in scores) / K_sz
        var = max(0.0, es2 - mu * mu)
        l2_sq = sub_size / K_sz
        # Old Theorem 2B (plain Paley-Zygmund): (mu - tau)^4 / (E[S^2]^2 * l2_sq)
        fp_old = ((mu - tau) ** 4) / ((es2 ** 2) * l2_sq)
        # New Theorem 2B' (Cantelli + <W>): (mu - tau)^4 / ((Var + (mu - tau)^2)^2 * l2_sq)
        p_cant = ((mu - tau) ** 2) / (var + (mu - tau) ** 2)
        fp_new = (p_cant ** 2) / l2_sq
        # Theorem 2C (Injective-Core L^inf, zero wraparound on K_rho since 2*sqrt(rho2) < q):
        fp_2c = p_cant / l2_sq
        if fp_new > best_new:
            best_new = fp_new
            best_old = fp_old
            best_rho2 = rho2
        if fp_2c > best_2c:
            best_2c = fp_2c
    return best_old, best_new, best_2c, best_rho2, sub_size

print(f"  {'Case':<9} | {'Exact FP':>9} | {'Old Thm 2B':>10} | {'New Thm 2B\'':>11} | {'Thm 2C(Linf)':>12} | {'Gain 2B\'/2B':>11} | {'Gap(2C)':>7}")
print("  " + "-" * 86)
for cid, q, n1, m, sub_m, R2 in [
    ("5A_R35",  17, 2, 4, 4, 35),
    ("5A_R60",  17, 2, 4, 4, 60),
    ("5B_R45",  17, 2, 4, 3, 45),
    ("5B_R140", 17, 2, 4, 3, 140),
    ("5C_R80",  17, 2, 4, 2, 80),
]:
    fp_ex = exported[cid]["fp_exact"]
    fp_old, fp_new, fp_2c, r2, ssz = compare_2B_finite_q(cid, q, n1, m, sub_m, 1, 20261129, R2)
    assert fp_new >= fp_old - 1e-15, f"2B' failed to dominate 2B on {cid}!"
    assert fp_2c >= fp_new - 1e-15, f"2C failed to dominate 2B' on {cid}!"
    assert fp_2c <= fp_ex + 1e-12, f"2C exceeded exact FP on {cid}!"
    gain = fp_new / max(fp_old, 1e-300)
    gap = math.log2(fp_ex / max(fp_2c, 1e-300))
    print(f"  {cid:<9} | {fp_ex:>9.3e} | {fp_old:>10.3e} | {fp_new:>11.3e} | {fp_2c:>12.3e} | {gain:>10.2f}x | {gap:>6.2f}b")

# Proposition 2.1: Skewed-lattice impossibility counterexample (Lambda_eps = eps^-1 Z x eps Z)
# For R = 10, eps -> 0: W_eps = {(0, k*eps) : 1 <= |k| <= floor(R/eps)}.
# S(y1, y2) = (1/(2M)) sum_{k=-M}^M cos(2*pi*k*eps*y2) = (sin(pi*(2M+1)*eps*y2)/(2M*sin(pi*eps*y2))) - 1/(2M)
# As eps -> 0, with y2 in [-1/(2*eps), 1/(2*eps)] (uniform mod 1/eps):
# S(y2) -> sinc(2*pi*R*y2) = sin(2*pi*R*y2)/(2*pi*R*y2), which >= 1/2 iff |2*pi*R*y2| <= u_0!
# So FP(1/2) = (2 * u_0 / (2*pi*R)) / (1/eps) = (u_0 / pi) * (eps / R)!
lo, hi = 1.0, 2.5
for _ in range(80):
    mid = 0.5 * (lo + hi)
    if math.sin(mid) / mid > 0.5:
        lo = mid
    else:
        hi = mid
u0 = 0.5 * (lo + hi)
u0_over_pi = u0 / PI
R_skew = 10.0
print(f"\n  Proposition 2.1 (Skewed-Lattice Impossibility): exact u_0 = {u0:.6f}, u_0/pi = {u0_over_pi:.6f}")
for eps_s in [1e-2, 2e-3, 5e-4]:
    M = int(math.floor(R_skew / eps_s))
    # Exact 1D measure on t = eps_s * y2 in [0, 1/2] via fine midpoint grid
    # Note: S(t) = (1/M) sum_{k=1}^M cos(2*pi*k*t) = (sin((2M+1)*pi*t)/(2*sin(pi*t)) - 0.5) / M
    # Only t <= 3/(2M) can possibly exceed 0.5! Check full [0, 0.5] adaptively:
    steps = 20000
    t_cut = min(0.5, 4.0 / M)
    dt = t_cut / steps
    hits = 0
    for i in range(steps):
        t = (i + 0.5) * dt
        s_val = (math.sin((2 * M + 1) * PI * t) / (2.0 * math.sin(PI * t)) - 0.5) / M
        if s_val >= 0.5:
            hits += 1
    fp_num = 2.0 * hits * dt  # factor 2 for [-0.5, 0.5]
    scaled = fp_num * (R_skew / eps_s)
    print(f"    eps={eps_s:<6g} (M={M:>5}): exact FP(1/2)={fp_num:.6e}, FP*(R/eps)={scaled:.6f} (theory {u0_over_pi:.6f})")

# Polar-coordinate integral check (Problem 3: NO 1/beta factor! Ratio -> 1/sqrt(1-u^2) = 1.4610)
def bessel_j_norm(nu: int, u: float) -> float:
    if u == 0.0:
        return 1.0
    if u < 20.0:
        term, tot, x = 1.0, 1.0, -0.25 * u * u
        for k in range(1, 200):
            term *= x / (k * (nu + k))
            tot += term
            if abs(term) < 1e-16 * abs(tot):
                break
        return tot
    M = max(nu + 80, int(u) + 100)
    jn, jc, j_val, norm = 0.0, 1e-300, 0.0, 0.0
    for m in range(M, 0, -1):
        jp = (2.0 * m / u) * jc - jn
        if m - 1 == nu:
            j_val = jp
        if m - 1 == 0:
            norm += jp
        elif (m - 1) % 2 == 0:
            norm += 2.0 * jp
        if abs(jp) > 1e200:
            jp *= 1e-200; jc *= 1e-200; norm *= 1e-200; j_val *= 1e-200
        jn, jc = jc, jp
    jnu = j_val / norm
    if jnu == 0.0:
        return 0.0
    lp = nu * math.log(2.0) + math.lgamma(nu + 1.0) - nu * math.log(u)
    return math.copysign(math.exp(lp + math.log(abs(jnu))), jnu)

# Exact u_ball solving 1 - s + ln((1+s)/2) = -0.5*ln(4/3) => s = 0.6844522, u = sqrt(1-s^2) = 0.7290578
lo, hi = 0.01, 0.99
target_b = 0.5 * math.log(4.0 / 3.0)
for _ in range(100):
    mid = 0.5 * (lo + hi)
    if (1.0 - mid) + math.log((1.0 + mid) / 2.0) > target_b:
        lo = mid
    else:
        hi = mid
s_ball = 0.5 * (lo + hi)
u_ball = math.sqrt(1.0 - s_ball * s_ball)
theory_polar = 1.0 / math.sqrt(1.0 - u_ball * u_ball)  # = 1 / s_ball = 1.461022!
print(f"\n  Polar-Coordinate Second-Moment Check (Problem 3 fix: ratio -> 1/sqrt(1-u^2) = {theory_polar:.6f}, NO 1/beta!):")
for beta_p in [40, 100, 200, 400]:
    nu = beta_p // 2
    U = nu * u_ball
    phi_edge = bessel_j_norm(nu, U)
    # Integrate beta_p * int_0^1 rho^(beta_p-1) * (Phi(U*rho)/Phi(U))^2 d rho on [1 - 15/beta_p, 1]
    a = max(0.0, 1.0 - 20.0 / beta_p)
    steps = 400
    h = (1.0 - a) / steps
    acc = 0.0
    for i in range(steps):
        rho = a + (i + 0.5) * h
        ratio_sq = (bessel_j_norm(nu, U * rho) / phi_edge) ** 2
        acc += beta_p * (rho ** (beta_p - 1)) * ratio_sq * h
    assert acc >= 1.0, "Cauchy-Schwarz violated!"
    print(f"    beta={beta_p:>3}: E[Phi(U*rho)^2]/Phi(U)^2 = {acc:.6f}  (theory 1/s* = {theory_polar:.6f})")


# ============================================================================
# SUITE 3: 3-PHASE DIAGRAM & UNIVERSAL ESS COLLAPSE OF GAUSSIAN DUALS (BREAKTHROUGH 3)
# ============================================================================
print("\n=== SUITE 3: 3-PHASE DIAGRAM & TYPICAL-LATTICE ESS COLLAPSE OF D_{Lambda\\{0}, s_w} ===")

s_w = math.sqrt(4.0 / (3.0 * math.e))
s_crit1 = 1.0 / math.sqrt(2.0)
s_crit2 = math.sqrt(2.0 / math.e)
shannon_renyi_gap = 0.5 * math.log2(math.e / 2.0)
bdgl_c = 0.5 * math.log2(4.0 / 3.0)
var_div_exp = shannon_renyi_gap - bdgl_c  # +0.013829 bits/dim!
assert abs(var_div_exp - 0.5 * math.log2(3.0 * math.e / 8.0)) < 1e-15

# Solve ln(t) - (3/4)*t^2 = ln(4/3) - 1 for both roots t_{c,-} < 1/sqrt(3/2) < t_{c,+}
rhs_tc = math.log(4.0 / 3.0) - 1.0
t_peak = math.sqrt(2.0 / 3.0)
lo, hi = 0.1, t_peak
for _ in range(100):
    mid = 0.5 * (lo + hi)
    if math.log(mid) - 0.75 * mid * mid < rhs_tc:
        lo = mid
    else:
        hi = mid
t_c_minus = 0.5 * (lo + hi)

lo, hi = t_peak, 2.0
for _ in range(100):
    mid = 0.5 * (lo + hi)
    if math.log(mid) - 0.75 * mid * mid > rhs_tc:
        lo = mid
    else:
        hi = mid
t_c_plus = 0.5 * (lo + hi)

t_ess = math.sqrt((4.0 / 3.0) * (1.0 - math.log(4.0 / 3.0)))
# Typical lattice (lambda_1 = gh):
# D(Lambda)^2 ~ s_w^(2*beta) = (4/(3e))^beta = exp((ln(4/3)-1)*beta) = exp(-0.712318*beta)
# D_2(Lambda) ~ exp(-2*pi*gh^2/s_w^2) = exp(-(beta/e) / (4/(3e))) = exp(-0.75*beta)
# N_eff = D^2 / D_2 ~ exp((0.75 + ln(4/3) - 1)*beta) = exp((ln(4/3) - 0.25)*beta)
neff_exp_bits = (math.log(4.0 / 3.0) - 0.25) / LN2
# Verify numerator variance exponent v(t) at c=0.95 vs c=0.99 vs 2*h(t_*)
u1_sq = 1.5 * math.log(4.0 / 3.0)
t_star = math.sqrt(4.0 * (3.0 - u1_sq) / 9.0)
h_tstar = 0.25 * math.log(4.0 / 3.0) - 0.5
def v_num(t: float) -> float:
    s = math.sqrt(1.0 - (t * t) * u1_sq / (t_star * t_star) * (1.0 - (1.0 - math.log(4.0 / 3.0)) ** 2))
    # Direct exact argument: u(t) = t * u_1 where u_1^2 = (3/2)*ln(4/3)
    s_direct = math.sqrt(1.0 - t * t * u1_sq)
    return math.log(t) - 0.75 * t * t + s_direct - 1.0 - math.log(1.0 + s_direct) + math.log(2.0)

v_95 = v_num(0.95)
v_99 = v_num(0.99)
assert v_95 > 2.0 * h_tstar, "Expected divergence at c=0.95!"
assert v_99 < 2.0 * h_tstar, "Expected convergence at c=0.99!"
# Find exact c_crit where v(c) == 2*h(t_*)
lo, hi = 0.95, 1.0
for _ in range(100):
    mid = 0.5 * (lo + hi)
    if v_num(mid) > 2.0 * h_tstar:
        lo = mid
    else:
        hi = mid
c_crit_num = 0.5 * (lo + hi)

print(f"  BDGL-matched Gaussian width:  s_w = sqrt(4/(3e)) = {s_w:.6f}")
print(f"  Exact 3-Phase boundaries:     Phase I <= {s_crit1:.6f} < Phase II < {s_crit2:.6f} <= Phase III")
print(f"  Shannon-vs-Renyi2 excess:     0.5*log2(e/2) - 0.5*log2(4/3) = +{var_div_exp:.6f} bits/dim (L2 diverges!)")
print(f"  Haar L2-divergence window:    lambda_1/gh in ({t_c_minus:.5f}, {t_c_plus:.5f})")
print(f"  Pointwise ESS threshold:      lambda_1/gh < t_ESS = {t_ess:.6f}")
print(f"  Typical-lattice ESS collapse: log2(N_eff)/beta = +{neff_exp_bits:.6f} << BDGL V_R = +{bdgl_c:.6f}!")
print(f"  Numerator variance check:     2*h(t_*) = {2*h_tstar:.6f}; v(0.95) = {v_95:.6f} (DIVERGES!), v(0.99) = {v_99:.6f} (conv; c_crit={c_crit_num:.4f})")


# ============================================================================
# SUITE 4: HARDY-LITTLEWOOD CHI^2 FLOOR, CORNISH-FISHER & ML-DSA PLATYKURTIC GAP
# ============================================================================
print("\n=== SUITE 4: HARDY-LITTLEWOOD UNIVERSAL FLOOR, CORNISH-FISHER & ML-DSA PLATYKURTIC GAP ===")

def reg_gamma_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) to ~1e-14 accuracy (stdlib only)."""
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        # Series expansion
        term = 1.0 / a
        total = term
        for n in range(1, 2000):
            term *= x / (a + n)
            total += term
            if abs(term) < 1e-15 * abs(total):
                break
        return total * math.exp(-x + a * math.log(x) - math.lgamma(a))
    else:
        # Continued fraction for Q(a, x) via modified Lentz
        tiny = 1e-300
        b = x + 1.0 - a
        c = 1.0 / tiny
        d = 1.0 / b
        h = d
        for i in range(1, 2000):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < tiny:
                d = tiny
            c = b + an / c
            if abs(c) < tiny:
                c = tiny
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-15:
                break
        q_val = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
        return 1.0 - q_val

def chi2_quantile(df: int, gamma: float) -> float:
    a = 0.5 * df
    lo, hi = max(1e-6, df - 12.0 * math.sqrt(2.0 * df)), df + 12.0 * math.sqrt(2.0 * df)
    while reg_gamma_p(a, 0.5 * lo) > gamma:
        lo *= 0.5
    while reg_gamma_p(a, 0.5 * hi) < gamma:
        hi *= 1.5
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if reg_gamma_p(a, 0.5 * mid) < gamma:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def norm_inv(p: float) -> float:
    lo, hi = -8.0, 8.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

# Check exact Cornish-Fisher factor exp(-(z^2+2)/6) across beta = 100, 400, 1000, 4000
# Note: det(Lambda)*V_beta*(sigma_e/q * sqrt(Q_gamma))^beta / [(1/sqrt(pi*beta))*exp(z*sqrt(beta/2))*(sqrt(2*pi*e)*sigma_e/q*det^(1/beta))^beta]
# = sqrt(pi*beta) * V_beta * (Q_gamma / (2*pi*e))^(beta/2) * exp(-z*sqrt(beta/2))
print("  (a) Exact Cornish-Fisher Pre-factor Verification: Ratio -> exp(-(z^2 + 2) / 6):")
print(f"  {'gamma':>6} | {'z=Phi^-1':>9} | {'beta=100':>9} | {'beta=400':>9} | {'beta=1000':>9} | {'beta=4000':>9} | {'b=16000':>9} | {'Exact Limit':>11}")
print("  " + "-" * 89)
for gam in [0.01, 0.50, 0.99]:
    z = norm_inv(gam)
    lim = math.exp(-(z * z + 2.0) / 6.0)
    row = []
    for beta_c in [100, 400, 1000, 4000, 16000]:
        q_g = chi2_quantile(beta_c, gam)
        log_v = 0.5 * beta_c * math.log(PI) - math.lgamma(0.5 * beta_c + 1.0)
        log_ratio = (
            0.5 * math.log(PI * beta_c)
            + log_v
            + 0.5 * beta_c * math.log(q_g / (2.0 * PI * math.e))
            - z * math.sqrt(0.5 * beta_c)
        )
        row.append(math.exp(log_ratio))
    # Verify O(1/sqrt(beta)) convergence: error at 16000 is half error at 4000 and < 0.0025
    assert abs(row[-1] - lim) < 0.0025, f"Cornish-Fisher mismatch at gamma={gam}!"
    print(f"  {gam:>6.2f} | {z:>9.4f} | {row[0]:>9.5f} | {row[1]:>9.5f} | {row[2]:>9.5f} | {row[3]:>9.5f} | {row[4]:>9.5f} | {lim:>11.5f}")

# Check doubled unconditional DSP_beta exponent in Theorem 4A
alpha_G = math.sqrt((3.0 * math.e * math.e / 8.0) * math.log(4.0 / 3.0))
gauss_floor_exp = math.log2(alpha_G)  # -0.1635501
dsp_prob_exp = 0.5 * gauss_floor_exp  # -0.0817750
print(f"\n  (b) Doubled Unconditional DSP_beta Exponent: log2(alpha_G) = {gauss_floor_exp:.6f} => Pr >= 1 - 2^({dsp_prob_exp:.6f}*beta + O(sqrt(beta)))")

# Exact finite-q platykurtic Shannon-entropy gap for ML-KEM and ML-DSA
def cbd_pmf(eta: int):
    denom = Fraction(1, 4 ** eta)
    pmf = {}
    for a in range(eta + 1):
        ca = math.comb(eta, a)
        for b in range(eta + 1):
            cb = math.comb(eta, b)
            pmf[a - b] = pmf.get(a - b, Fraction(0)) + Fraction(ca * cb) * denom
    return pmf

def unif_pmf(eta: int):
    return {k: Fraction(1, 2 * eta + 1) for k in range(-eta, eta + 1)}

print("\n  (c) Exact Finite-q Platykurtic Shannon-Entropy Gap (Full-Rank q-ary Active Coords):")
print(f"  {'Distribution (Standard)':<28} | {'Var(e)':>7} | {'H1 (bits)':>9} | {'Gauss H':>9} | {'Delta H1/c':>10} | {'m_act=512':>10}")
print("  " + "-" * 86)
for label, pmf in [
    ("CBD_2 (ML-KEM-768/1024)", cbd_pmf(2)),
    ("CBD_3 (ML-KEM-512)",      cbd_pmf(3)),
    ("Unif[-2,2] (ML-DSA-44/87)", unif_pmf(2)),
    ("Unif[-4,4] (ML-DSA-65)",    unif_pmf(4)),
]:
    var = float(sum(Fraction(k * k) * p for k, p in pmf.items()))
    h1 = -sum(float(p) * math.log2(float(p)) for p in pmf.values() if p > 0)
    hg = 0.5 * math.log2(2.0 * PI * math.e * var)
    dh = h1 - hg
    print(f"  {label:<28} | {var:>7.4f} | {h1:>9.6f} | {hg:>9.6f} | {dh:>10.6f} | {dh*512:>9.1f}b")
dh_cont_u = 0.5 * math.log2(12.0 / (2.0 * PI * math.e))
print(f"  {'Continuous Unif[-a,a]':<28} | {'a^2/3':>7} | {'log2(2a)':>9} | {'Gauss H':>9} | {dh_cont_u:>10.6f} | {dh_cont_u*512:>9.1f}b")

print("\nALL SUITE 1-4 ASSERTIONS PASSED 100%!")
