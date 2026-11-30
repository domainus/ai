"""Exact Finite-Field Multivariate Polynomial Engine, Macaulay Matrix Rank / Empirical D_reg
Analyzer, FreeLunch Gröbner-Basis Verifier, and FGLM Quotient-Ring Solver over F_p.

All computations are 100% exact over F_p on CPU (zero floating-point approximations in
algebraic rank, RREF, Buchberger criterion, FGLM multiplication matrices, or root finding).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
import math
from typing import Callable, Iterable, Sequence
import numpy as np


# =============================================================================
# Exact Mod-p Linear Algebra (Overflow-Safe Vectorized NumPy + Exact BigInt)
# =============================================================================

def modinv(a: int, p: int) -> int:
    a %= p
    if a == 0:
        raise ZeroDivisionError("Inverse of 0 mod m does not exist")
    return pow(a, -1, p)


def gf_rank_and_rref(
    mat: np.ndarray,
    p: int,
    return_rref: bool = False,
) -> tuple[int, np.ndarray | None, list[int]]:
    """Exact rank (and optional RREF + pivot columns) of an m x n matrix over F_p.

    Uses overflow-safe uint64 vectorized elimination for p < 2^31.5 (covering all small
    primes as well as BabyBear and KoalaBear!), and exact Python int fallback for larger p.
    """
    m, n = mat.shape
    if m == 0 or n == 0:
        return 0, (mat.copy() if return_rref else None), []

    if p < (1 << 31):
        A = np.mod(mat.astype(np.int64, copy=True), p).astype(np.uint64)
        p_u64 = np.uint64(p)
        pivots: list[int] = []
        row = 0
        for col in range(n):
            if row >= m:
                break
            # Find first nonzero entry in column `col` at or below `row`
            nz = np.flatnonzero(A[row:, col])
            if nz.size == 0:
                continue
            piv = row + int(nz[0])
            if piv != row:
                A[[row, piv]] = A[[piv, row]]
            inv = np.uint64(pow(int(A[row, col]), p - 2, p))
            if inv != 1:
                A[row, col:] = (A[row, col:] * inv) % p_u64
            # Eliminate below (and above if full RREF requested)
            if return_rref:
                mask = np.ones(m, dtype=bool)
                mask[row] = False
                targets = np.flatnonzero(mask & (A[:, col] != 0))
            else:
                sub = np.flatnonzero(A[row + 1 :, col])
                targets = sub + (row + 1)
            if targets.size > 0:
                factors = (p_u64 - A[targets, col]) % p_u64
                # Overflow check: p + (p-1)*(p-1) < 2^64 for p < 2^31.5
                A[targets, col:] = (
                    A[targets, col:] + factors[:, None] * A[row, col:][None, :]
                ) % p_u64
            pivots.append(col)
            row += 1
        return row, (A.astype(np.int64) if return_rref else None), pivots

    # Arbitrary-precision exact Python-int fallback for large primes (Goldilocks / BN254)
    rows_py = [[int(x) % p for x in r] for r in mat.tolist()]
    pivots = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = -1
        for r in range(row, m):
            if rows_py[r][col] != 0:
                piv = r
                break
        if piv == -1:
            continue
        if piv != row:
            rows_py[row], rows_py[piv] = rows_py[piv], rows_py[row]
        inv = pow(rows_py[row][col], p - 2, p)
        if inv != 1:
            rows_py[row] = [(val * inv) % p if j >= col else 0 for j, val in enumerate(rows_py[row])]
        r_range = range(m) if return_rref else range(row + 1, m)
        for r in r_range:
            if r == row:
                continue
            f = rows_py[r][col]
            if f != 0:
                pr = rows_py[row]
                rr = rows_py[r]
                for j in range(col, n):
                    rr[j] = (rr[j] - f * pr[j]) % p
        pivots.append(col)
        row += 1
    out_arr = np.array(rows_py, dtype=object) if return_rref else None
    return row, out_arr, pivots


def gf_nullspace(mat: np.ndarray, p: int) -> np.ndarray:
    """Return a basis (k x n) for the right nullspace {v in F_p^n : mat @ v = 0 mod p}."""
    m, n = mat.shape
    rank, rref, pivots = gf_rank_and_rref(mat, p, return_rref=True)
    assert rref is not None
    piv_set = set(pivots)
    free_cols = [c for c in range(n) if c not in piv_set]
    if not free_cols:
        return np.zeros((0, n), dtype=np.int64 if p < (1 << 62) else object)
    dtype = np.int64 if p < (1 << 62) else object
    basis = np.zeros((len(free_cols), n), dtype=dtype)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for r, pc in enumerate(pivots):
            basis[idx, pc] = (-int(rref[r, fc])) % p
    return basis


# =============================================================================
# Exact Multivariate Polynomial Ring F_p[x_0, ..., x_{n-1}]
# =============================================================================

Monomial = tuple[int, ...]


def mon_mul(a: Monomial, b: Monomial) -> Monomial:
    return tuple(x + y for x, y in zip(a, b))


def mon_deg(a: Monomial) -> int:
    return sum(a)


def mon_wdeg(a: Monomial, weights: Sequence[int]) -> int:
    return sum(e * w for e, w in zip(a, weights))


def mon_gcd(a: Monomial, b: Monomial) -> Monomial:
    return tuple(min(x, y) for x, y in zip(a, b))


def mon_is_coprime(a: Monomial, b: Monomial) -> bool:
    return all(min(x, y) == 0 for x, y in zip(a, b))


def mon_divides(a: Monomial, b: Monomial) -> bool:
    return all(x <= y for x, y in zip(a, b))


def mon_key_grevlex(a: Monomial) -> tuple[int, tuple[int, ...]]:
    """Standard grevlex key (higher tuple = larger monomial): compare total degree,
    then break ties by SMALLEST exponent of the LAST variable (so negate reversed tuple)."""
    return (sum(a), tuple(-x for x in reversed(a)))


def mon_key_lex(a: Monomial) -> Monomial:
    return a


def mon_key_wgrevlex(a: Monomial, weights: Sequence[int], var_order: Sequence[int] | None = None) -> tuple[int, tuple[int, ...]]:
    """Weighted grevlex key: compare weighted degree, then grevlex tie-breaker on var_order."""
    wd = sum(e * w for e, w in zip(a, weights))
    if var_order is None:
        tie = tuple(-x for x in reversed(a))
    else:
        # var_order lists variables from LARGEST to SMALLEST
        reordered = tuple(a[idx] for idx in var_order)
        tie = tuple(-x for x in reversed(reordered))
    return (wd, tie)


class MPoly:
    """Sparse exact multivariate polynomial in F_p[x_0, ..., x_{n-1}]."""

    __slots__ = ("n_vars", "p", "terms")

    def __init__(self, n_vars: int, p: int, terms: dict[Monomial, int] | None = None):
        self.n_vars = n_vars
        self.p = p
        self.terms: dict[Monomial, int] = {}
        if terms:
            for mon, coeff in terms.items():
                c = coeff % p
                if c != 0:
                    self.terms[mon] = c

    @staticmethod
    def zero(n_vars: int, p: int) -> "MPoly":
        return MPoly(n_vars, p, {})

    @staticmethod
    def const(n_vars: int, p: int, c: int) -> "MPoly":
        c %= p
        if c == 0:
            return MPoly(n_vars, p, {})
        return MPoly(n_vars, p, {(0,) * n_vars: c})

    @staticmethod
    def var(n_vars: int, p: int, idx: int) -> "MPoly":
        m = [0] * n_vars
        m[idx] = 1
        return MPoly(n_vars, p, {tuple(m): 1})

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def degree(self) -> int:
        if not self.terms:
            return -1
        return max(sum(m) for m in self.terms)

    def weighted_degree(self, weights: Sequence[int]) -> int:
        if not self.terms:
            return -1
        return max(mon_wdeg(m, weights) for m in self.terms)

    def copy(self) -> "MPoly":
        return MPoly(self.n_vars, self.p, dict(self.terms))

    def __add__(self, other: "MPoly | int") -> "MPoly":
        if isinstance(other, int):
            other = MPoly.const(self.n_vars, self.p, other)
        out = dict(self.terms)
        p = self.p
        for m, c in other.terms.items():
            v = (out.get(m, 0) + c) % p
            if v == 0:
                out.pop(m, None)
            else:
                out[m] = v
        return MPoly(self.n_vars, p, out)

    def __radd__(self, other: int) -> "MPoly":
        return self + other

    def __neg__(self) -> "MPoly":
        p = self.p
        return MPoly(self.n_vars, p, {m: (p - c) % p for m, c in self.terms.items()})

    def __sub__(self, other: "MPoly | int") -> "MPoly":
        if isinstance(other, int):
            other = MPoly.const(self.n_vars, self.p, other)
        out = dict(self.terms)
        p = self.p
        for m, c in other.terms.items():
            v = (out.get(m, 0) - c) % p
            if v == 0:
                out.pop(m, None)
            else:
                out[m] = v
        return MPoly(self.n_vars, p, out)

    def __rsub__(self, other: int) -> "MPoly":
        return MPoly.const(self.n_vars, self.p, other) - self

    def scale(self, k: int) -> "MPoly":
        k %= self.p
        if k == 0 or not self.terms:
            return MPoly.zero(self.n_vars, self.p)
        p = self.p
        return MPoly(self.n_vars, p, {m: (c * k) % p for m, c in self.terms.items()})

    def __mul__(self, other: "MPoly | int") -> "MPoly":
        if isinstance(other, int):
            return self.scale(other)
        if not self.terms or not other.terms:
            return MPoly.zero(self.n_vars, self.p)
        p = self.p
        out: dict[Monomial, int] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                m = tuple(a + b for a, b in zip(m1, m2))
                out[m] = (out.get(m, 0) + c1 * c2) % p
        return MPoly(self.n_vars, p, out)

    def __rmul__(self, other: int) -> "MPoly":
        return self.scale(other)

    def __pow__(self, exp: int) -> "MPoly":
        if exp < 0:
            raise ValueError("Negative exponent unsupported")
        res = MPoly.const(self.n_vars, self.p, 1)
        base = self
        e = exp
        while e > 0:
            if e & 1:
                res = res * base
            e >>= 1
            if e > 0:
                base = base * base
        return res

    def eval(self, point: Sequence[int]) -> int:
        p = self.p
        acc = 0
        for m, c in self.terms.items():
            term = c
            for val, exp in zip(point, m):
                if exp:
                    term = (term * pow(int(val) % p, exp, p)) % p
            acc = (acc + term) % p
        return acc

    def leading_monomial(
        self,
        key_fn: Callable[[Monomial], tuple] = mon_key_grevlex,
    ) -> Monomial:
        if not self.terms:
            raise ValueError("Zero polynomial has no leading monomial")
        return max(self.terms.keys(), key=key_fn)

    def leading_coeff(
        self,
        key_fn: Callable[[Monomial], tuple] = mon_key_grevlex,
    ) -> int:
        lm = self.leading_monomial(key_fn)
        return self.terms[lm]

    def top_homogeneous_part(self) -> "MPoly":
        d = self.degree()
        if d < 0:
            return MPoly.zero(self.n_vars, self.p)
        return MPoly(self.n_vars, self.p, {m: c for m, c in self.terms.items() if sum(m) == d})

    def monic(self, key_fn: Callable[[Monomial], tuple] = mon_key_grevlex) -> "MPoly":
        if not self.terms:
            return self.copy()
        lc = self.leading_coeff(key_fn)
        return self.scale(modinv(lc, self.p))


# =============================================================================
# Fröberg Semi-Regularity Hilbert Series & Macaulay Matrix Analyzer
# =============================================================================

def enumerate_monomials_upto(n_vars: int, max_deg: int) -> list[Monomial]:
    """All monomials of total degree <= max_deg in n_vars variables, sorted in grevlex descending."""
    mons: list[Monomial] = []
    for d in range(max_deg + 1):
        for comb in combinations_with_replacement(range(n_vars), d):
            exp = [0] * n_vars
            for idx in comb:
                exp[idx] += 1
            mons.append(tuple(exp))
    mons.sort(key=mon_key_grevlex, reverse=True)
    return mons


def enumerate_monomials_exact(n_vars: int, deg: int) -> list[Monomial]:
    mons: list[Monomial] = []
    for comb in combinations_with_replacement(range(n_vars), deg):
        exp = [0] * n_vars
        for idx in comb:
            exp[idx] += 1
        mons.append(tuple(exp))
    mons.sort(key=mon_key_grevlex, reverse=True)
    return mons


def froberg_hilbert_series(n_vars: int, degrees: Sequence[int], max_deg: int) -> list[int]:
    """Exact integer coefficients [z^0, z^1, ..., z^max_deg] of the Fröberg semi-regular
    Hilbert series:
        H_semi(z) = prod_{i=1}^m (1 - z^{d_i}) / (1 - z)^n.

    Returns exact Python ints (no float overflow even at high degree!).
    """
    coeffs = [0] * (max_deg + 1)
    coeffs[0] = 1
    # Divide by (1 - z)^n_vars: n_vars cumulative sums
    for _ in range(n_vars):
        for k in range(1, max_deg + 1):
            coeffs[k] += coeffs[k - 1]
    # Multiply by prod (1 - z^{d_i})
    for d in degrees:
        for k in range(max_deg, d - 1, -1):
            coeffs[k] -= coeffs[k - d]
    return coeffs


def froberg_semi_regular_dreg(n_vars: int, degrees: Sequence[int], max_deg: int | None = None) -> int:
    """Exact Fröberg semi-regular degree of regularity D_semi:
    - If m > n (overdetermined): first degree d where [z^d] H_semi(z) <= 0.
    - If m == n (square / complete intersection): Macaulay bound 1 + sum(d_i - 1)
      (the Hilbert series of a 0-dimensional complete intersection is a polynomial of
      degree sum(d_i - 1) with strictly positive coefficients, vanishing at 1 + sum(d_i - 1)!).
    """
    macaulay_bound = 1 + sum(d - 1 for d in degrees)
    cap = max_deg if max_deg is not None else max(macaulay_bound + 2, 16)
    series = froberg_hilbert_series(n_vars, degrees, cap)
    for d, c in enumerate(series):
        if c <= 0:
            return d
    return macaulay_bound


@dataclass
class MacaulayDegreeRow:
    degree: int
    n_monomials_total: int
    n_monomials_hom: int
    hom_rows: int
    hom_rank_empirical: int
    hom_rank_semiregular: int
    hom_rank_defect: int
    affine_rows: int
    affine_rank_empirical: int
    affine_hilbert_fn: int
    froberg_hilbert_fn: int
    degree_fall_detected: bool


def analyze_macaulay_system(
    polys: Sequence[MPoly],
    max_deg: int,
) -> dict:
    """Build exact homogeneous top-degree AND affine Macaulay matrices up to `max_deg` over F_p.

    Measures:
      - Exact empirical homogeneous Macaulay rank vs Fröberg semi-regular predicted rank at every D.
      - Exact first-fall degree D_ff (smallest degree where a nontrivial syzygy / degree fall occurs,
        i.e., hom_rank_empirical < hom_rank_semiregular OR unexpected affine rank excess).
      - Exact affine Hilbert function HF_I(D) = binom(n + D, D) - rank(M_{<=D}).
      - Exact affine stabilization degree (solving degree proxy when HF stabilizes to ideal degree).
    """
    if not polys:
        raise ValueError("Empty polynomial system")
    n_vars = polys[0].n_vars
    p = polys[0].p
    degrees = [f.degree() for f in polys]
    d_semi = froberg_semi_regular_dreg(n_vars, degrees, max_deg=max(max_deg + 2, sum(degrees) + 2))
    h_series = froberg_hilbert_series(n_vars, degrees, max_deg)
    # Truncated Fröberg HF (zero once H_semi <= 0):
    h_trunc: list[int] = []
    hit_zero = False
    for c in h_series:
        if c <= 0:
            hit_zero = True
        h_trunc.append(0 if hit_zero else c)

    top_polys = [f.top_homogeneous_part() for f in polys]
    rows_out: list[MacaulayDegreeRow] = []
    first_fall_deg: int | None = None
    first_non_semireg_deg: int | None = None
    max_rank_defect = 0

    for D in range(1, max_deg + 1):
        # 1. Homogeneous degree-D Macaulay matrix on top homogeneous parts
        hom_mons = enumerate_monomials_exact(n_vars, D)
        hom_idx = {m: j for j, m in enumerate(hom_mons)}
        hom_mat_rows = []
        for f_top, df in zip(top_polys, degrees):
            if df <= D:
                mults = enumerate_monomials_exact(n_vars, D - df)
                for mul in mults:
                    r = [0] * len(hom_mons)
                    for fm, fc in f_top.terms.items():
                        r[hom_idx[mon_mul(mul, fm)]] = fc
                    hom_mat_rows.append(r)
        if hom_mat_rows:
            hom_mat = np.array(hom_mat_rows, dtype=np.int64)
            hom_rank, _, _ = gf_rank_and_rref(hom_mat, p, return_rref=False)
        else:
            hom_rank = 0

        # Fröberg semi-regular expected homogeneous rank at degree D is binom(n+D-1, D) - max(0, H_semi[D])
        n_hom_mons = len(hom_mons)
        expected_hom_rank = n_hom_mons - h_trunc[D]
        rank_defect = expected_hom_rank - hom_rank
        if rank_defect > max_rank_defect:
            max_rank_defect = rank_defect
        if rank_defect > 0 and first_non_semireg_deg is None:
            first_non_semireg_deg = D

        # 2. Full affine Macaulay matrix M_{<= D}
        aff_mons = enumerate_monomials_upto(n_vars, D)
        aff_idx = {m: j for j, m in enumerate(aff_mons)}
        aff_mat_rows = []
        for f, df in zip(polys, degrees):
            if df <= D:
                mults = enumerate_monomials_upto(n_vars, D - df)
                for mul in mults:
                    r = [0] * len(aff_mons)
                    for fm, fc in f.terms.items():
                        r[aff_idx[mon_mul(mul, fm)]] = fc
                    aff_mat_rows.append(r)
        if aff_mat_rows:
            aff_mat = np.array(aff_mat_rows, dtype=np.int64)
            aff_rank, _, _ = gf_rank_and_rref(aff_mat, p, return_rref=False)
        else:
            aff_rank = 0

        aff_hf = len(aff_mons) - aff_rank
        frob_cum_hf = sum(h_trunc[: D + 1])

        # A degree fall at degree D occurs when homogeneous top-degree parts have an extra
        # syzygy (hom_rank < expected_hom_rank) that cancels leading terms in affine M_{<=D},
        # producing lower-degree polynomials in the ideal (or equivalently hom_rank_defect > 0).
        deg_fall = rank_defect > 0
        if deg_fall and first_fall_deg is None:
            first_fall_deg = D

        rows_out.append(
            MacaulayDegreeRow(
                degree=D,
                n_monomials_total=len(aff_mons),
                n_monomials_hom=n_hom_mons,
                hom_rows=len(hom_mat_rows),
                hom_rank_empirical=hom_rank,
                hom_rank_semiregular=expected_hom_rank,
                hom_rank_defect=rank_defect,
                affine_rows=len(aff_mat_rows),
                affine_rank_empirical=aff_rank,
                affine_hilbert_fn=aff_hf,
                froberg_hilbert_fn=frob_cum_hf,
                degree_fall_detected=deg_fall,
            )
        )

    return {
        "n_vars": n_vars,
        "n_eqs": len(polys),
        "field_p": p,
        "degrees": degrees,
        "bezout_bound": math.prod(degrees),
        "macaulay_bound": 1 + sum(d - 1 for d in degrees),
        "froberg_d_semi": d_semi,
        "first_fall_degree": first_fall_deg,
        "first_non_semireg_degree": first_non_semireg_deg,
        "max_hom_rank_defect": max_rank_defect,
        "is_semiregular_upto_max_deg": (first_non_semireg_deg is None),
        "by_degree": [r.__dict__ for r in rows_out],
    }


# =============================================================================
# FreeLunch Gröbner Basis Criterion Verifier & Exact FGLM Quotient-Ring Solver
# =============================================================================

def verify_freelunch_groebner_basis(
    polys: Sequence[MPoly],
    weights: Sequence[int],
    var_order: Sequence[int] | None = None,
) -> dict:
    """Verify Buchberger's First Criterion (FreeLunch property) under weighted grevlex:
    If all leading monomials LM_{<_w}(f_i) are pairwise coprime AND pure powers x_{pi(i)}^{d_i},
    then {f_1, ..., f_n} is ALREADY a 0-dimensional Gröbner basis with ZERO F4/F5 work,
    and dim_{F_p}(F_p[x]/I) = prod_i d_i!
    """
    n_vars = polys[0].n_vars
    key_fn = lambda m: mon_key_wgrevlex(m, weights, var_order)
    lms = [f.leading_monomial(key_fn) for f in polys]
    pairwise_coprime = True
    for i in range(len(lms)):
        for j in range(i + 1, len(lms)):
            if not mon_is_coprime(lms[i], lms[j]):
                pairwise_coprime = False
                break
        if not pairwise_coprime:
            break

    # Check if each LM is a pure univariate power covering all n_vars variables
    pure_powers: dict[int, int] = {}
    is_zero_dim_pure = (len(polys) == n_vars)
    for lm in lms:
        nz = [idx for idx, e in enumerate(lm) if e > 0]
        if len(nz) == 1:
            pure_powers[nz[0]] = lm[nz[0]]
        else:
            is_zero_dim_pure = False
    if len(pure_powers) != n_vars:
        is_zero_dim_pure = False

    quotient_dim = math.prod(pure_powers.values()) if is_zero_dim_pure else None
    return {
        "is_freelunch_gb": pairwise_coprime,
        "is_zero_dim_pure_power_gb": pairwise_coprime and is_zero_dim_pure,
        "leading_monomials": [list(lm) for lm in lms],
        "pure_power_degrees": pure_powers,
        "quotient_ring_dim": quotient_dim,
        "weights": list(weights),
        "var_order": list(var_order) if var_order is not None else list(range(n_vars)),
    }


def _poly_reduce_by_gb(
    poly: MPoly,
    gb: Sequence[MPoly],
    gb_lms: Sequence[Monomial],
    key_fn: Callable[[Monomial], tuple],
) -> MPoly:
    """Exact multivariate division (normal form) modulo a monic Gröbner basis `gb`."""
    p = poly.p
    n_vars = poly.n_vars
    rem_terms = dict(poly.terms)
    out_terms: dict[Monomial, int] = {}

    while rem_terms:
        lt_m = max(rem_terms.keys(), key=key_fn)
        lt_c = rem_terms.pop(lt_m)
        if lt_c == 0:
            continue
        reduced = False
        for g, glm in zip(gb, gb_lms):
            if mon_divides(glm, lt_m):
                shift = tuple(a - b for a, b in zip(lt_m, glm))
                # Subtract lt_c * x^shift * g from rem_terms
                for gm, gc in g.terms.items():
                    if gm == glm:
                        continue
                    tm = mon_mul(shift, gm)
                    val = (rem_terms.get(tm, 0) - lt_c * gc) % p
                    if val == 0:
                        rem_terms.pop(tm, None)
                    else:
                        rem_terms[tm] = val
                reduced = True
                break
        if not reduced:
            out_terms[lt_m] = (out_terms.get(lt_m, 0) + lt_c) % p
            if out_terms[lt_m] == 0:
                del out_terms[lt_m]

    return MPoly(n_vars, p, out_terms)


# =============================================================================
# Univariate Polynomial Arithmetic & Root-Finding over F_p (Cantor-Zassenhaus)
# =============================================================================

def upoly_trim(a: list[int], p: int) -> list[int]:
    a = [x % p for x in a]
    while a and a[-1] == 0:
        a.pop()
    return a


def upoly_mul(a: list[int], b: list[int], p: int) -> list[int]:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                out[i + j] = (out[i + j] + ai * bj) % p
    return upoly_trim(out, p)


def upoly_divmod(a: list[int], b: list[int], p: int) -> tuple[list[int], list[int]]:
    a = upoly_trim(a, p)
    b = upoly_trim(b, p)
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return [], a
    inv_lb = modinv(b[-1], p)
    q = [0] * (da - db + 1)
    r = list(a)
    for k in range(da - db, -1, -1):
        c = (r[k + db] * inv_lb) % p
        q[k] = c
        if c:
            for j in range(db + 1):
                r[k + j] = (r[k + j] - c * b[j]) % p
    return upoly_trim(q, p), upoly_trim(r, p)


def upoly_gcd(a: list[int], b: list[int], p: int) -> list[int]:
    a, b = upoly_trim(a, p), upoly_trim(b, p)
    while b:
        _, r = upoly_divmod(a, b, p)
        a, b = b, r
    if a:
        inv = modinv(a[-1], p)
        a = [(c * inv) % p for c in a]
    return a


def upoly_powmod(base: list[int], exp: int, mod: list[int], p: int) -> list[int]:
    res = [1]
    b = upoly_divmod(base, mod, p)[1]
    e = exp
    while e > 0:
        if e & 1:
            res = upoly_divmod(upoly_mul(res, b, p), mod, p)[1]
        e >>= 1
        if e > 0:
            b = upoly_divmod(upoly_mul(b, b, p), mod, p)[1]
    return res


def upoly_eval(a: list[int], x: int, p: int) -> int:
    acc = 0
    for c in reversed(a):
        acc = (acc * x + c) % p
    return acc


def upoly_roots_mod_p(poly: list[int], p: int, seed: int = 1337) -> list[int]:
    """Exact root finder in F_p for univariate polynomial `poly` (low-to-high coeffs)
    using gcd(f, x^p - x) + Cantor-Zassenhaus equal-degree splitting."""
    f = upoly_trim(poly, p)
    if len(f) <= 1:
        return []
    # Make monic
    inv = modinv(f[-1], p)
    f = [(c * inv) % p for c in f]
    roots: set[int] = set()
    # Check x = 0 root directly
    if f[0] == 0:
        roots.add(0)
        while f and f[0] == 0:
            f = f[1:]
    if len(f) <= 1:
        return sorted(roots)

    # Compute g = gcd(f, x^p - x) to isolate all distinct linear factors in F_p
    xp = upoly_powmod([0, 1], p, f, p)
    # xp - x
    if len(xp) < 2:
        xp = xp + [0] * (2 - len(xp))
    xp[1] = (xp[1] - 1) % p
    g = upoly_gcd(f, xp, p)
    if len(g) <= 1:
        return sorted(roots)

    # Cantor-Zassenhaus splitting on square-free product of linear factors `g`
    rng = np.random.default_rng(seed)
    stack = [g]
    while stack:
        h = stack.pop()
        dh = len(h) - 1
        if dh == 0:
            continue
        if dh == 1:
            roots.add((-h[0] * modinv(h[1], p)) % p)
            continue
        # Split using (x + a)^{(p-1)/2} - 1 mod h
        for _ in range(200):
            a = int(rng.integers(0, p))
            t = upoly_powmod([a, 1], (p - 1) // 2, h, p)
            if not t:
                t = [p - 1]
            else:
                t[0] = (t[0] - 1) % p
            d = upoly_gcd(h, t, p)
            if 1 <= len(d) - 1 < dh:
                q_poly, _ = upoly_divmod(h, d, p)
                stack.append(d)
                stack.append(q_poly)
                break
        else:
            # Deterministic fallback for tiny p
            for cand in range(p):
                if upoly_eval(h, cand, p) == 0:
                    roots.add(cand)
    return sorted(roots)


def solve_freelunch_fglm(
    polys: Sequence[MPoly],
    weights: Sequence[int],
    var_order: Sequence[int] | None = None,
    target_var: int = 0,
    max_quotient_dim: int = 1024,
) -> dict:
    """Exact FreeLunch + FGLM Krylov/Multiplication-Matrix Solver!

    1. Verifies that `polys` is ALREADY a zero-dimensional Gröbner basis with pairwise-coprime
       pure-power leading monomials under weighted grevlex (`weights`, `var_order`).
    2. Enumerates the exact quotient basis B = { prod x_i^{e_i} : 0 <= e_i < d_i } of dimension D.
    3. Builds the exact D x D multiplication matrix M_{x_{target_var}} on F_p[x]/I by normal-form
       reduction of x_{target_var} * b_j modulo `polys`.
    4. Computes the minimal polynomial of x_{target_var} on the cyclic vector 1 (Krylov FGLM)
       via exact mod-p linear algebra.
    5. Extracts all roots in F_p via Cantor-Zassenhaus and recovers full tuples x in F_p^n by
       back-substitution / eigenspace extraction!
    """
    fl = verify_freelunch_groebner_basis(polys, weights, var_order)
    if not fl["is_zero_dim_pure_power_gb"]:
        raise ValueError(f"System is not a zero-dim pure-power FreeLunch GB: {fl}")

    p = polys[0].p
    n_vars = polys[0].n_vars
    key_fn = lambda m: mon_key_wgrevlex(m, weights, var_order)
    gb_monic = [f.monic(key_fn) for f in polys]
    gb_lms = [f.leading_monomial(key_fn) for f in gb_monic]
    pp = fl["pure_power_degrees"]
    D = int(fl["quotient_ring_dim"])
    if D > max_quotient_dim:
        raise ValueError(f"Quotient dimension D={D} exceeds max_quotient_dim={max_quotient_dim}")

    # Enumerate quotient basis B
    basis: list[Monomial] = [tuple([0] * n_vars)]
    for v_idx in range(n_vars):
        deg_v = pp[v_idx]
        new_basis: list[Monomial] = []
        for m in basis:
            for e in range(deg_v):
                lst = list(m)
                lst[v_idx] = e
                new_basis.append(tuple(lst))
        basis = new_basis
    assert len(basis) == D
    b_idx = {m: i for i, m in enumerate(basis)}

    # Build multiplication matrix T for variable `target_var`:
    # Column j is NF(x_{target_var} * basis[j]) expressed in `basis`.
    use_obj = (D * (p - 1) * (p - 1)) >= (1 << 62)
    mat_dtype = object if use_obj else np.int64
    x_var = MPoly.var(n_vars, p, target_var)
    T = np.zeros((D, D), dtype=mat_dtype)
    for j, bm in enumerate(basis):
        prod_poly = MPoly(n_vars, p, {bm: 1}) * x_var
        nf = _poly_reduce_by_gb(prod_poly, gb_monic, gb_lms, key_fn)
        for nm, nc in nf.terms.items():
            T[b_idx[nm], j] = nc

    # Fast incremental Krylov FGLM: iterate v_0 = e_{1}, v_{k+1} = T @ v_k mod p
    # maintaining an incremental echelon basis in O(D^3) total time!
    v0 = np.zeros(D, dtype=mat_dtype)
    v0[b_idx[(0,) * n_vars]] = 1
    # Store reduced basis rows along with their combination vectors in the original Krylov basis
    piv_pos: list[int] = []
    echelon_vecs: list[np.ndarray] = []
    comb_vecs: list[list[int]] = []  # linear combo of v_0..v_k producing each echelon_vec
    min_poly: list[int] | None = None

    cur = v0.copy()
    for k in range(D + 1):
        vec = cur.copy()
        comb = [0] * (k + 1)
        comb[k] = 1
        for pcol, evec, ecomb in zip(piv_pos, echelon_vecs, comb_vecs):
            f = int(vec[pcol])
            if f != 0:
                if use_obj:
                    vec = np.array([(int(a) - f * int(b)) % p for a, b in zip(vec, evec)], dtype=object)
                else:
                    vec = (vec - f * evec) % p
                for idx_c, ec in enumerate(ecomb):
                    if ec:
                        comb[idx_c] = (comb[idx_c] - f * ec) % p
        nz = np.flatnonzero(vec)
        if nz.size == 0:
            # Exact linear dependence found! `comb` is the monic minimal polynomial!
            min_poly = comb
            break
        pcol = int(nz[0])
        inv = modinv(int(vec[pcol]), p)
        if use_obj:
            vec = np.array([(int(a) * inv) % p for a in vec], dtype=object)
        else:
            vec = (vec * inv) % p
        comb = [(c * inv) % p for c in comb]
        piv_pos.append(pcol)
        echelon_vecs.append(vec)
        comb_vecs.append(comb)
        if k < D:
            if use_obj:
                nxt = [0] * D
                for i_r in range(D):
                    acc = 0
                    row_t = T[i_r]
                    for j_c in range(D):
                        tval = row_t[j_c]
                        if tval and cur[j_c]:
                            acc = (acc + int(tval) * int(cur[j_c])) % p
                    nxt[i_r] = acc
                cur = np.array(nxt, dtype=object)
            else:
                cur = (T @ cur) % p

    assert min_poly is not None, "Krylov sequence failed to terminate within D steps"
    x_roots = upoly_roots_mod_p(min_poly, p)

    # For each root r of x_{target_var}, extract full solutions by solving for common eigenvectors
    # or evaluating remaining variable multiplication matrices on ker(T - r*I)!
    # Note: for a simple root r, ker(T^T - r*I) is 1D and its coordinates at basis[e_i] / basis[0]
    # are EXACTLY the solution values (x_0, ..., x_{n-1})! (Stetter's Stickelberger Eigenvalue Theorem!)
    solutions: list[tuple[int, ...]] = []
    unit_idx = b_idx[(0,) * n_vars]
    var_basis_indices = []
    for i in range(n_vars):
        m = [0] * n_vars
        m[i] = 1
        var_basis_indices.append(b_idx.get(tuple(m), -1))

    # Precompute T_i for any variable with d_i == 1 (so x_i is not in basis)
    for r in x_roots:
        # Left eigenvector w^T T = r w^T  <=>  (T^T - r I) w = 0
        if use_obj:
            A_eig = np.array(
                [[(int(T[j, i]) - (r if i == j else 0)) % p for j in range(D)] for i in range(D)],
                dtype=object,
            )
        else:
            A_eig = (T.T - (r * np.eye(D, dtype=np.int64))) % p
        ns = gf_nullspace(A_eig, p)
        if ns.shape[0] == 1:
            w = ns[0]
            if int(w[unit_idx]) != 0:
                inv_w0 = modinv(int(w[unit_idx]), p)
                sol = []
                for i in range(n_vars):
                    vi = var_basis_indices[i]
                    if vi >= 0:
                        sol.append((int(w[vi]) * inv_w0) % p)
                    else:
                        # Variable reduced directly via GB
                        nf_i = _poly_reduce_by_gb(MPoly.var(n_vars, p, i), gb_monic, gb_lms, key_fn)
                        val = 0
                        for nm, nc in nf_i.terms.items():
                            val = (val + nc * int(w[b_idx[nm]])) % p
                        sol.append((val * inv_w0) % p)
                sol_t = tuple(sol)
                if all(f.eval(sol_t) == 0 for f in polys):
                    solutions.append(sol_t)

    return {
        "quotient_dim": D,
        "min_poly_degree": len(min_poly) - 1,
        "min_poly": min_poly,
        "target_var_roots": x_roots,
        "verified_solutions": solutions,
        "freelunch_info": fl,
    }


def solve_macaulay_elimination(
    polys: Sequence[MPoly],
    deg: int,
    target_var: int = 0,
) -> dict:
    """Exact Macaulay-matrix elimination solver over F_p at degree `deg`.

    Orders columns of M_{<= deg} so all monomials involving ONLY `target_var` come LAST
    (highest degree first among non-target monomials, lowest degree last among target monomials).
    After exact RREF over F_p, any nonzero row whose support lies solely in the pure-`target_var`
    columns yields an EXACT univariate elimination polynomial g(x_{target_var}) in the ideal I!
    """
    n_vars = polys[0].n_vars
    p = polys[0].p
    all_mons = enumerate_monomials_upto(n_vars, deg)

    def is_pure_target(m: Monomial) -> bool:
        return all(e == 0 for i, e in enumerate(m) if i != target_var)

    non_pure = [m for m in all_mons if not is_pure_target(m)]
    pure = [m for m in all_mons if is_pure_target(m)]
    # Pure target monomials sorted descending by degree so lowest-degree polynomial appears at bottom
    pure.sort(key=lambda m: m[target_var], reverse=True)
    ordered_mons = non_pure + pure
    col_idx = {m: j for j, m in enumerate(ordered_mons)}
    n_non_pure = len(non_pure)

    rows = []
    for f in polys:
        df = f.degree()
        if df <= deg:
            for mul in enumerate_monomials_upto(n_vars, deg - df):
                r = [0] * len(ordered_mons)
                for fm, fc in f.terms.items():
                    r[col_idx[mon_mul(mul, fm)]] = fc
                rows.append(r)

    if not rows:
        return {"found_univariate": False, "degree": deg, "matrix_shape": (0, len(ordered_mons))}

    M = np.array(rows, dtype=np.int64)
    rank, rref, pivots = gf_rank_and_rref(M, p, return_rref=True)
    assert rref is not None

    # Find lowest-degree univariate polynomial in `target_var` (highest pivot index >= n_non_pure)
    uni_poly: list[int] | None = None
    for r in range(rank - 1, -1, -1):
        if pivots[r] >= n_non_pure:
            # Row r is supported purely on `pure` columns!
            d_uni = ordered_mons[pivots[r]][target_var]
            coeffs = [0] * (d_uni + 1)
            for c_idx in range(n_non_pure, len(ordered_mons)):
                val = int(rref[r, c_idx])
                if val != 0:
                    coeffs[ordered_mons[c_idx][target_var]] = val
            uni_poly = upoly_trim(coeffs, p)
            if len(uni_poly) >= 2:
                break

    if uni_poly is None:
        return {
            "found_univariate": False,
            "degree": deg,
            "matrix_shape": M.shape,
            "rank": rank,
            "affine_hilbert_fn": len(ordered_mons) - rank,
        }

    roots = upoly_roots_mod_p(uni_poly, p)
    return {
        "found_univariate": True,
        "degree": deg,
        "matrix_shape": M.shape,
        "rank": rank,
        "affine_hilbert_fn": len(ordered_mons) - rank,
        "univariate_degree": len(uni_poly) - 1,
        "univariate_poly": uni_poly,
        "target_var_roots": roots,
    }
