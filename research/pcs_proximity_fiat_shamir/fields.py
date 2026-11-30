"""Exact finite-field arithmetic, multiplicative subgroups, Mersenne31 Circle group,
and Reed-Solomon encoding/folding utilities for CPU cryptanalysis.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class PrimeFieldSpec:
    """Canonical specification of a deployed ZK prime field."""

    name: str
    p: int
    two_adicity: int
    primitive_root: int
    default_ext_degree: int
    notes: str = ""

    @property
    def bits(self) -> float:
        return math.log2(self.p)

    @property
    def default_ext_bits(self) -> float:
        return self.default_ext_degree * self.bits

    def ext_bits(self, degree: int) -> float:
        return degree * self.bits

    def subgroup_generator(self, order: int) -> int:
        """Return an element of exact multiplicative order `order` in F_p^*."""
        if order <= 0 or (self.p - 1) % order != 0:
            raise ValueError(
                f"Order {order} does not divide p-1 for field {self.name} (p={self.p})"
            )
        gen = pow(self.primitive_root, (self.p - 1) // order, self.p)
        # Verify exact order when order is a power of 2
        if order > 1 and (order & (order - 1)) == 0:
            assert pow(gen, order, self.p) == 1
            assert pow(gen, order // 2, self.p) == self.p - 1
        return gen

    def multiplicative_subgroup(self, order: int) -> list[int]:
        """Return the ordered multiplicative subgroup H = <omega> of size `order`."""
        omega = self.subgroup_generator(order)
        elems = [1] * order
        cur = 1
        for i in range(1, order):
            cur = (cur * omega) % self.p
            elems[i] = cur
        return elems


# Canonical deployed ZK prime fields
BABYBEAR = PrimeFieldSpec(
    name="BabyBear",
    p=(1 << 31) - (1 << 27) + 1,  # 2013265921 = 15 * 2^27 + 1
    two_adicity=27,
    primitive_root=31,
    default_ext_degree=4,
    notes="Plonky3, SP1, RISC Zero (p = 2^31 - 2^27 + 1)",
)

KOALABEAR = PrimeFieldSpec(
    name="KoalaBear",
    p=(1 << 31) - (1 << 24) + 1,  # 2130706433 = 127 * 2^24 + 1
    two_adicity=24,
    primitive_root=3,
    default_ext_degree=4,
    notes="Plonky3 / SP1 Hypercube (p = 2^31 - 2^24 + 1)",
)

MERSENNE31 = PrimeFieldSpec(
    name="Mersenne31",
    p=(1 << 31) - 1,  # 2147483647; circle group order p+1 = 2^31
    two_adicity=1,  # multiplicative two-adicity is 1; circle group two-adicity is 31!
    primitive_root=7,
    default_ext_degree=4,
    notes="Stwo Circle STARK (p = 2^31 - 1, |C(F_p)| = 2^31)",
)

GOLDILOCKS = PrimeFieldSpec(
    name="Goldilocks",
    p=(1 << 64) - (1 << 32) + 1,  # 18446744069414584321
    two_adicity=32,
    primitive_root=7,
    default_ext_degree=2,
    notes="Plonky2, Polygon Miden, Triton VM (p = 2^64 - 2^32 + 1)",
)

STARK252 = PrimeFieldSpec(
    name="Stark252",
    p=(1 << 251) + 17 * (1 << 192) + 1,
    two_adicity=192,
    primitive_root=3,
    default_ext_degree=1,
    notes="Starknet Stone / Cairo Felt252 (p = 2^251 + 17*2^192 + 1)",
)

F257 = PrimeFieldSpec(
    name="F257",
    p=257,
    two_adicity=8,
    primitive_root=3,
    default_ext_degree=1,
    notes="Exact exhaustive small NTT prime (257 = 2^8 + 1)",
)

F65537 = PrimeFieldSpec(
    name="F65537",
    p=65537,
    two_adicity=16,
    primitive_root=3,
    default_ext_degree=1,
    notes="Exact medium NTT Fermat prime (65537 = 2^16 + 1)",
)

DEPLOYED_FIELDS: dict[str, PrimeFieldSpec] = {
    "BabyBear": BABYBEAR,
    "KoalaBear": KOALABEAR,
    "Mersenne31": MERSENNE31,
    "Goldilocks": GOLDILOCKS,
    "Stark252": STARK252,
}


# ---------------------------------------------------------------------------
# Quadratic extension F_{p^2} = F_p[i] / (i^2 + 1) for Mersenne31 Circle Group
# ---------------------------------------------------------------------------

def fp2_add(a: tuple[int, int], b: tuple[int, int], p: int) -> tuple[int, int]:
    return ((a[0] + b[0]) % p, (a[1] + b[1]) % p)


def fp2_sub(a: tuple[int, int], b: tuple[int, int], p: int) -> tuple[int, int]:
    return ((a[0] - b[0]) % p, (a[1] - b[1]) % p)


def fp2_mul(a: tuple[int, int], b: tuple[int, int], p: int) -> tuple[int, int]:
    # (a0 + i*a1)(b0 + i*b1) = (a0*b0 - a1*b1) + i*(a0*b1 + a1*b0) since i^2 = -1
    return (
        (a[0] * b[0] - a[1] * b[1]) % p,
        (a[0] * b[1] + a[1] * b[0]) % p,
    )


def fp2_pow(a: tuple[int, int], e: int, p: int) -> tuple[int, int]:
    res = (1, 0)
    base = (a[0] % p, a[1] % p)
    while e > 0:
        if e & 1:
            res = fp2_mul(res, base, p)
        base = fp2_mul(base, base, p)
        e >>= 1
    return res


def fp2_inv(a: tuple[int, int], p: int) -> tuple[int, int]:
    norm = (a[0] * a[0] + a[1] * a[1]) % p
    if norm == 0:
        raise ZeroDivisionError("Zero element in F_{p^2}")
    inv_norm = pow(norm, p - 2, p)
    return ((a[0] * inv_norm) % p, (-a[1] * inv_norm) % p)


def m31_circle_generator() -> tuple[int, int]:
    """Return a verified generator of the Mersenne31 circle group C(F_p) of order 2^31.

    In F_{p^2} = F_p[i]/(i^2 + 1) with p = 2^31 - 1 (p == 3 mod 4),
    the norm-1 subgroup C(F_p) = {(x, y) : x^2 + y^2 = 1} is cyclic of order p + 1 = 2^31.
    """
    p = MERSENNE31.p
    # Standard Stwo / Circle STARK generator candidate via Cayley map (1 - t^2, 2t)/(1 + t^2)
    # Find smallest t >= 2 whose image has exact order 2^31 (i.e. g^(2^30) == (-1, 0)).
    for t in range(2, 100):
        denom = (1 + t * t) % p
        if denom == 0:
            continue
        inv_d = pow(denom, p - 2, p)
        pt = (((1 - t * t) * inv_d) % p, ((2 * t) * inv_d) % p)
        # Verify on circle
        assert (pt[0] * pt[0] + pt[1] * pt[1]) % p == 1
        # Check exact order 2^31: pt^(2^30) must be (-1, 0)
        half = fp2_pow(pt, 1 << 30, p)
        if half == (p - 1, 0):
            assert fp2_pow(half, 2, p) == (1, 0)
            return pt
    raise RuntimeError("Failed to find M31 circle generator")


def m31_circle_subgroup(order: int) -> list[tuple[int, int]]:
    """Return the exact subgroup of C(F_{M31}) of power-of-2 order `order` <= 2^31."""
    if order <= 0 or (order & (order - 1)) != 0 or order > (1 << 31):
        raise ValueError(f"Invalid circle subgroup order {order}")
    p = MERSENNE31.p
    g_full = m31_circle_generator()
    step = (1 << 31) // order
    omega = fp2_pow(g_full, step, p)
    if order > 1:
        assert fp2_pow(omega, order // 2, p) == (p - 1, 0)
        assert fp2_pow(omega, order, p) == (1, 0)
    elems = [(1, 0)] * order
    cur = (1, 0)
    for idx in range(1, order):
        cur = fp2_mul(cur, omega, p)
        elems[idx] = cur
    return elems


# ---------------------------------------------------------------------------
# Univariate polynomial arithmetic over F_p and F_{p^2}
# ---------------------------------------------------------------------------

def poly_trim(coeffs: list[int], p: int) -> list[int]:
    c = [x % p for x in coeffs]
    while len(c) > 1 and c[-1] == 0:
        c.pop()
    return c


def poly_deg(coeffs: Sequence[int], p: int) -> int:
    for i in range(len(coeffs) - 1, -1, -1):
        if coeffs[i] % p != 0:
            return i
    return -1


def poly_eval(coeffs: Sequence[int], x: int, p: int) -> int:
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % p
    return acc


def poly_mul(a: Sequence[int], b: Sequence[int], p: int) -> list[int]:
    if not a or not b:
        return [0]
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai % p == 0:
            continue
        ai_m = ai % p
        for j, bj in enumerate(b):
            if bj % p != 0:
                out[i + j] = (out[i + j] + ai_m * (bj % p)) % p
    return poly_trim(out, p)


def poly_eval_fp2(
    coeffs: Sequence[tuple[int, int]], x: tuple[int, int], p: int
) -> tuple[int, int]:
    acc = (0, 0)
    for c in reversed(coeffs):
        acc = fp2_add(fp2_mul(acc, x, p), c, p)
    return acc


def poly_mul_fp2(
    a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]], p: int
) -> list[tuple[int, int]]:
    out = [(0, 0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == (0, 0):
            continue
        for j, bj in enumerate(b):
            if bj != (0, 0):
                out[i + j] = fp2_add(out[i + j], fp2_mul(ai, bj, p), p)
    while len(out) > 1 and out[-1] == (0, 0):
        out.pop()
    return out


# ---------------------------------------------------------------------------
# Exact NTT / Reed-Solomon evaluation, interpolation & FRI 2-to-1 folding
# ---------------------------------------------------------------------------

def ntt_radix2(vals: Sequence[int], omega: int, p: int) -> list[int]:
    """Exact Cooley-Tukey radix-2 NTT over F_p for power-of-2 length."""
    n = len(vals)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("NTT length must be a power of 2")
    a = [v % p for v in vals]
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    length = 2
    while length <= n:
        wlen = pow(omega, n // length, p)
        half = length >> 1
        for i in range(0, n, length):
            w = 1
            for k in range(half):
                u = a[i + k]
                v = (a[i + k + half] * w) % p
                a[i + k] = (u + v) % p
                a[i + k + half] = (u - v) % p
                w = (w * wlen) % p
        length <<= 1
    return a


def intt_radix2(evals: Sequence[int], omega: int, p: int) -> list[int]:
    """Exact inverse radix-2 NTT returning polynomial coefficients of degree < n."""
    n = len(evals)
    inv_omega = pow(omega, p - 2, p)
    raw = ntt_radix2(evals, inv_omega, p)
    inv_n = pow(n, p - 2, p)
    return [(x * inv_n) % p for x in raw]


def rs_encode(coeffs: Sequence[int], omega: int, n: int, p: int) -> list[int]:
    """Evaluate polynomial `coeffs` on H = <omega> of size n via exact NTT."""
    if len(coeffs) > n:
        raise ValueError("Polynomial degree >= domain size n")
    padded = [c % p for c in coeffs] + [0] * (n - len(coeffs))
    return ntt_radix2(padded, omega, p)


def is_rs_codeword(evals: Sequence[int], k: int, omega: int, p: int) -> bool:
    """Exact membership test in RS[F_p, H, k] (degree < k) via inverse NTT."""
    coeffs = intt_radix2(evals, omega, p)
    return all(c == 0 for c in coeffs[k:])


def fri_fold_2to1(
    evals: Sequence[int], domain: Sequence[int], alpha: int, p: int
) -> list[int]:
    """Exact FRI 2-to-1 folding over H = <omega> where domain[i + n/2] = -domain[i].

    For each y = x^2 in H^2 (indexed by i = 0 .. n/2 - 1):
        f_alpha(y) = (f(x) + f(-x)) / 2 + alpha * (f(x) - f(-x)) / (2 * x).
    """
    n = len(evals)
    half = n >> 1
    inv2 = (p + 1) >> 1
    out = [0] * half
    alpha_m = alpha % p
    for i in range(half):
        x = domain[i]
        fx = evals[i]
        fmx = evals[i + half]
        even = ((fx + fmx) * inv2) % p
        odd_num = ((fx - fmx) * inv2) % p
        odd = (odd_num * pow(x, p - 2, p)) % p
        out[i] = (even + alpha_m * odd) % p
    return out


def hamming_distance_count(a: Sequence[int], b: Sequence[int]) -> int:
    if len(a) != len(b):
        raise ValueError("Vector length mismatch")
    return sum(1 for x, y in zip(a, b) if x != y)


def hamming_distance_rel(a: Sequence[int], b: Sequence[int]) -> float:
    return hamming_distance_count(a, b) / len(a)


def berlekamp_welch_unique_decode(
    evals: Sequence[int], domain: Sequence[int], k: int, p: int
) -> list[int] | None:
    """Exact Berlekamp-Welch unique decoder up to e = floor((n - k) / 2) errors.

    Returns polynomial coefficients of length k if a codeword exists within
    Hamming distance <= e, else None. Exact Gaussian elimination over F_p.
    """
    n = len(evals)
    e = (n - k) // 2
    if e <= 0:
        return None
    # Unknowns: Q_0..Q_{k+e-1} (k+e coeffs), E_0..E_{e-1} (e coeffs, E_e = 1 monic)
    # Equations: Q(x_i) - y_i * E(x_i) = 0  ==>  sum_{j=0}^{k+e-1} Q_j x_i^j - y_i sum_{t=0}^{e-1} E_t x_i^t = y_i x_i^e
    num_q = k + e
    num_vars = num_q + e
    mat: list[list[int]] = []
    for x, y in zip(domain, evals):
        row = [0] * (num_vars + 1)
        xp = 1
        for j in range(num_q):
            row[j] = xp
            xp = (xp * x) % p
        xp = 1
        for t in range(e):
            row[num_q + t] = (-y * xp) % p
            xp = (xp * x) % p
        row[num_vars] = (y * xp) % p
        mat.append(row)

    # Exact Gauss-Jordan elimination over F_p
    piv_row = 0
    piv_cols: list[int] = []
    for col in range(num_vars):
        found = -1
        for r in range(piv_row, n):
            if mat[r][col] != 0:
                found = r
                break
        if found == -1:
            continue
        mat[piv_row], mat[found] = mat[found], mat[piv_row]
        inv_p = pow(mat[piv_row][col], p - 2, p)
        row_p = mat[piv_row]
        for c in range(col, num_vars + 1):
            row_p[c] = (row_p[c] * inv_p) % p
        for r in range(n):
            if r != piv_row and mat[r][col] != 0:
                factor = mat[r][col]
                row_r = mat[r]
                for c in range(col, num_vars + 1):
                    row_r[c] = (row_r[c] - factor * row_p[c]) % p
        piv_cols.append(col)
        piv_row += 1
        if piv_row == n:
            break

    # Check consistency
    for r in range(piv_row, n):
        if mat[r][num_vars] != 0:
            return None

    # Extract one particular solution (free vars = 0)
    sol = [0] * num_vars
    for r, col in enumerate(piv_cols):
        sol[col] = mat[r][num_vars]

    q_poly = poly_trim(sol[:num_q], p)
    e_poly = poly_trim(sol[num_q:] + [1], p)

    # Exact polynomial division Q(X) / E(X)
    rem = list(q_poly)
    deg_e = poly_deg(e_poly, p)
    lead_e_inv = pow(e_poly[deg_e], p - 2, p)
    if poly_deg(rem, p) < deg_e:
        quot = [0]
    else:
        quot = [0] * (poly_deg(rem, p) - deg_e + 1)
        for d in range(poly_deg(rem, p), deg_e - 1, -1):
            if d < len(rem) and rem[d] != 0:
                coeff = (rem[d] * lead_e_inv) % p
                quot[d - deg_e] = coeff
                for j in range(deg_e + 1):
                    rem[d - deg_e + j] = (rem[d - deg_e + j] - coeff * e_poly[j]) % p
    if poly_deg(rem, p) != -1:
        return None
    quot = poly_trim(quot, p)
    if poly_deg(quot, p) >= k:
        return None
    # Verify actual Hamming distance <= e
    errs = sum(1 for x, y in zip(domain, evals) if poly_eval(quot, x, p) != y)
    if errs <= e:
        return quot + [0] * (k - len(quot))
    return None
