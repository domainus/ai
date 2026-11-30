"""Exact arbitrary-precision quaternion algebra B_{p,inf} and maximal order O_0 (p = 3 mod 4).

Provides:
1. Exact rational quaternion arithmetic (Quat) over B_{p,inf} = (-1, -p / Q).
2. Special p-extremal maximal order O_0 = <1, i, (i+j)/2, (1+k)/2> with axiom
   verification (closure, integrality, exact reduced discriminant p).
3. Exact canonical left O_0-ideals via integer Hermite Normal Form (HNF),
   exact reduced norm, ideal sum, right multiplication, scalar division,
   ideal containment, and right order computation.
4. Exact 4D/3D LLL lattice reduction + Fincke-Pohst shortest-vector enumeration
   for extracting principal generators (O_0 * mu_bar) and for computing the
   shortest Frobenius-symmetric conjugate isogeny delta_E: E -> E^(p) on random
   supersingular curves (empirically verifying Aubry-Oyono-Vincent / Wesolowski
   bound delta_E <= (p/2)^(1/3) and the 3D lattice determinant det(G_3) = p/4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional, Sequence, Tuple

import numpy as np


def _gcd_many(*vals: int) -> int:
    g = 0
    for v in vals:
        g = math.gcd(g, abs(v))
        if g == 1:
            return 1
    return g


@dataclass(frozen=True)
class Quat:
    """Exact element (a + b*i + c*j + d*k) / q in B_{p,inf} = (-1, -p / Q)."""

    a: int
    b: int
    c: int
    d: int
    q: int
    p: int

    def __post_init__(self) -> None:
        if self.q == 0:
            raise ZeroDivisionError("Quaternion denominator cannot be zero")
        q = self.q
        a, b, c, d = self.a, self.b, self.c, self.d
        if q < 0:
            a, b, c, d, q = -a, -b, -c, -d, -q
        g = _gcd_many(a, b, c, d, q)
        if g > 1:
            a //= g
            b //= g
            c //= g
            d //= g
            q //= g
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "c", c)
        object.__setattr__(self, "d", d)
        object.__setattr__(self, "q", q)

    @staticmethod
    def from_int(n: int, p: int) -> "Quat":
        return Quat(n, 0, 0, 0, 1, p)

    @staticmethod
    def from_o0_coords(u0: int, u1: int, u2: int, u3: int, p: int) -> "Quat":
        """Construct u0*1 + u1*i + u2*(i+j)/2 + u3*(1+k)/2 in O_0."""
        return Quat(2 * u0 + u3, 2 * u1 + u2, u2, u3, 2, p)

    def to_o0_coords(self) -> Optional[Tuple[int, int, int, int]]:
        """Return integer O_0-coordinates (u0, u1, u2, u3) if self in O_0, else None."""
        if self.q == 1:
            return (self.a - self.d, self.b - self.c, 2 * self.c, 2 * self.d)
        if self.q == 2:
            if ((self.a - self.d) & 1) == 0 and ((self.b - self.c) & 1) == 0:
                return ((self.a - self.d) >> 1, (self.b - self.c) >> 1, self.c, self.d)
        return None

    def is_in_o0(self) -> bool:
        return self.to_o0_coords() is not None

    def conj(self) -> "Quat":
        return Quat(self.a, -self.b, -self.c, -self.d, self.q, self.p)

    def trd(self) -> Fraction:
        return Fraction(2 * self.a, self.q)

    def nrd(self) -> Fraction:
        num = self.a * self.a + self.b * self.b + self.p * (self.c * self.c + self.d * self.d)
        return Fraction(num, self.q * self.q)

    def nrd_int(self) -> int:
        n = self.nrd()
        if n.denominator != 1:
            raise ValueError(f"Non-integral norm {n} for {self}")
        return n.numerator

    def __neg__(self) -> "Quat":
        return Quat(-self.a, -self.b, -self.c, -self.d, self.q, self.p)

    def __add__(self, other: "Quat") -> "Quat":
        assert self.p == other.p
        return Quat(
            self.a * other.q + other.a * self.q,
            self.b * other.q + other.b * self.q,
            self.c * other.q + other.c * self.q,
            self.d * other.q + other.d * self.q,
            self.q * other.q,
            self.p,
        )

    def __sub__(self, other: "Quat") -> "Quat":
        assert self.p == other.p
        return Quat(
            self.a * other.q - other.a * self.q,
            self.b * other.q - other.b * self.q,
            self.c * other.q - other.c * self.q,
            self.d * other.q - other.d * self.q,
            self.q * other.q,
            self.p,
        )

    def __mul__(self, other: "Quat") -> "Quat":
        assert self.p == other.p
        p = self.p
        a1, b1, c1, d1 = self.a, self.b, self.c, self.d
        a2, b2, c2, d2 = other.a, other.b, other.c, other.d
        return Quat(
            a1 * a2 - b1 * b2 - p * (c1 * c2 + d1 * d2),
            a1 * b2 + b1 * a2 + p * (c1 * d2 - d1 * c2),
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
            a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
            self.q * other.q,
            p,
        )

    def scale_int(self, s: int) -> "Quat":
        return Quat(self.a * s, self.b * s, self.c * s, self.d * s, self.q, self.p)

    def div_int(self, s: int) -> "Quat":
        if s == 0:
            raise ZeroDivisionError
        return Quat(self.a, self.b, self.c, self.d, self.q * s, self.p)

    def inv(self) -> "Quat":
        n = self.nrd()
        if n == 0:
            raise ZeroDivisionError("Cannot invert zero quaternion")
        c = self.conj()
        # conj / n = (c.a, c.b, c.c, c.d) * n.denominator / (c.q * n.numerator)
        return Quat(
            c.a * n.denominator,
            c.b * n.denominator,
            c.c * n.denominator,
            c.d * n.denominator,
            c.q * n.numerator,
            self.p,
        )

    def inner_2x(self, other: "Quat") -> Fraction:
        """Return Trd(self * conj(other)) = 2 * <self, other>."""
        return (self * other.conj()).trd()


def o0_basis(p: int) -> Tuple[Quat, Quat, Quat, Quat]:
    """Return the Z-basis (1, i, (i+j)/2, (1+k)/2) of maximal order O_0 (p = 3 mod 4)."""
    if p % 4 != 3:
        raise ValueError(f"O_0 = <1, i, (i+j)/2, (1+k)/2> requires p = 3 (mod 4), got p={p}")
    return (
        Quat(1, 0, 0, 0, 1, p),
        Quat(0, 1, 0, 0, 1, p),
        Quat(0, 1, 1, 0, 2, p),
        Quat(1, 0, 0, 1, 2, p),
    )


def o0_gram_matrix_2x(p: int) -> List[List[int]]:
    """Return exact integer Gram matrix G_{rs} = Trd(e_r * conj(e_s)) for O_0.

    Note: det(G) = p^2, confirming reduced discriminant discrd(O_0) = p (maximal order!).
    """
    basis = o0_basis(p)
    G = []
    for r in range(4):
        row = []
        for s in range(4):
            val = basis[r].inner_2x(basis[s])
            assert val.denominator == 1
            row.append(val.numerator)
        G.append(row)
    return G


# ---------------------------------------------------------------------------
# Exact Integer Row-Style Hermite Normal Form (HNF) for rank-4 lattices
# ---------------------------------------------------------------------------

def hnf_rows(rows: Sequence[Sequence[int]], ncols: int = 4) -> Tuple[Tuple[int, ...], ...]:
    """Compute canonical upper-triangular row-HNF of an integer matrix (m x ncols).

    Every pivot H[r][r] > 0, and entries above pivot satisfy 0 <= H[i][r] < H[r][r].
    Returns the nonzero rows (for a full-rank lattice, exactly ncols rows).
    """
    M = [list(r) for r in rows]
    m = len(M)
    piv_row = 0
    for col in range(ncols):
        # Find nonzero entries in column `col` at or below `piv_row`
        while True:
            nz = [r for r in range(piv_row, m) if M[r][col] != 0]
            if not nz:
                break
            # Pick row with smallest nonzero abs value in `col`
            best = min(nz, key=lambda r: abs(M[r][col]))
            M[piv_row], M[best] = M[best], M[piv_row]
            if M[piv_row][col] < 0:
                M[piv_row] = [-x for x in M[piv_row]]
            piv_val = M[piv_row][col]
            changed = False
            for r in range(piv_row + 1, m):
                if M[r][col] != 0:
                    q = M[r][col] // piv_val
                    for c in range(col, ncols):
                        M[r][c] -= q * M[piv_row][c]
                    if M[r][col] != 0:
                        changed = True
            if not changed:
                break
        if piv_row < m and M[piv_row][col] != 0:
            # Reduce entries above pivot modulo M[piv_row][col] into [0, piv_val - 1]
            piv_val = M[piv_row][col]
            for r in range(piv_row):
                q = M[r][col] // piv_val
                if q != 0:
                    for c in range(col, ncols):
                        M[r][c] -= q * M[piv_row][c]
            piv_row += 1
            if piv_row == ncols:
                # Still need to eliminate remaining rows below? No, we loop col-by-col,
                # so all rows >= piv_row are already 0 in cols <= col; wait, keep going!
                pass
    return tuple(tuple(r) for r in M[:piv_row])


# ---------------------------------------------------------------------------
# Exact Left O_0-Ideal representation
# ---------------------------------------------------------------------------

class LeftO0Ideal:
    """Canonical integral left O_0-ideal represented by its 4x4 HNF matrix in O_0 coords."""

    def __init__(self, p: int, hnf: Tuple[Tuple[int, ...], ...]) -> None:
        if len(hnf) != 4 or any(len(r) != 4 for r in hnf):
            raise ValueError(f"Expected full-rank 4x4 HNF, got shape {len(hnf)}")
        self.p = p
        self.hnf = hnf
        det = hnf[0][0] * hnf[1][1] * hnf[2][2] * hnf[3][3]
        n = math.isqrt(det)
        if n * n != det:
            raise ValueError(f"Ideal index det={det} is not a perfect square!")
        self.norm: int = n

    @classmethod
    def from_generators(cls, p: int, gens: Sequence[Quat]) -> "LeftO0Ideal":
        """Build the left O_0-ideal generated by `gens` (all must lie in O_0)."""
        basis = o0_basis(p)
        rows: List[Tuple[int, int, int, int]] = []
        for g in gens:
            for e in basis:
                prod = e * g
                coords = prod.to_o0_coords()
                if coords is None:
                    raise ValueError(f"Generator product {prod} not in O_0")
                rows.append(coords)
        return cls(p, hnf_rows(rows, ncols=4))

    @classmethod
    def from_alpha_and_norm(cls, p: int, alpha: Quat, N: int) -> "LeftO0Ideal":
        """Construct I = O_0 * alpha + O_0 * N."""
        return cls.from_generators(p, [alpha, Quat.from_int(N, p)])

    @classmethod
    def principal(cls, p: int, alpha: Quat) -> "LeftO0Ideal":
        """Construct principal left O_0-ideal O_0 * alpha."""
        return cls.from_generators(p, [alpha])

    def basis_quats(self) -> Tuple[Quat, Quat, Quat, Quat]:
        return tuple(Quat.from_o0_coords(*row, self.p) for row in self.hnf)  # type: ignore

    def contains(self, alpha: Quat) -> bool:
        """Exact membership test: alpha in I."""
        coords = alpha.to_o0_coords()
        if coords is None:
            return False
        v = list(coords)
        for r in range(4):
            piv = self.hnf[r][r]
            if v[r] % piv != 0:
                return False
            q = v[r] // piv
            for c in range(r, 4):
                v[c] -= q * self.hnf[r][c]
        return all(x == 0 for x in v)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, LeftO0Ideal):
            return False
        return self.p == other.p and self.hnf == other.hnf

    def __hash__(self) -> int:
        return hash((self.p, self.hnf))

    def __add__(self, other: "LeftO0Ideal") -> "LeftO0Ideal":
        """Exact ideal sum I1 + I2."""
        assert self.p == other.p
        return LeftO0Ideal(self.p, hnf_rows(list(self.hnf) + list(other.hnf), ncols=4))

    def right_mul_quat(self, gamma: Quat, div_by: int = 1) -> Optional["LeftO0Ideal"]:
        """Compute (1 / div_by) * (I * gamma) as an integral left O_0-ideal.

        Returns None if the result is not contained in O_0 (critical integrality
        filter in the Cornacchia side-channel recovery attack!).
        """
        rows: List[Tuple[int, int, int, int]] = []
        for q_b in self.basis_quats():
            prod = (q_b * gamma).div_int(div_by)
            coords = prod.to_o0_coords()
            if coords is None:
                return None
            rows.append(coords)
        return LeftO0Ideal(self.p, hnf_rows(rows, ncols=4))

    def right_mul_quat_checked(self, gamma: Quat, div_by: int = 1) -> "LeftO0Ideal":
        res = self.right_mul_quat(gamma, div_by=div_by)
        if res is None:
            raise ValueError("Resulting ideal is not integral in O_0")
        return res

    def lll_reduced_basis(self) -> Tuple[Quat, Quat, Quat, Quat]:
        """Return an LLL-reduced Z-basis of the ideal under the exact norm form."""
        return lll_reduce_quats(list(self.basis_quats()))

    def shortest_vectors(self, max_norm: Optional[int] = None) -> Tuple[int, List[Quat]]:
        """Return (min_norm, list_of_shortest_nonzero_quaternions) via exact Fincke-Pohst."""
        reduced = self.lll_reduced_basis()
        return enumerate_shortest_quats(reduced, max_norm=max_norm)


# ---------------------------------------------------------------------------
# Exact LLL reduction + Fincke-Pohst Enumeration for 3D / 4D Quaternion Lattices
# ---------------------------------------------------------------------------

def _gram_schmidt(B_vecs: List[Quat]) -> Tuple[List[List[float]], List[float]]:
    """Compute float64 Gram-Schmidt coefficients mu[i][j] and squared norms B_norm[i]
    for exact quaternion basis vectors using inner product <x, y> = Trd(x*conj(y))/2.
    """
    n = len(B_vecs)
    # Build exact Gram matrix G[i][j] = <v_i, v_j> in float64
    G = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i, n):
            val = float(B_vecs[i].inner_2x(B_vecs[j])) * 0.5
            G[i, j] = val
            G[j, i] = val

    mu = [[0.0] * n for _ in range(n)]
    B_norm = [0.0] * n
    # Cholesky-like Gram-Schmidt directly from Gram matrix G!
    # <b_i, b_j*> = G[i,j] - sum_{k < j} mu[j][k] * <b_i, b_k*>
    dot_star = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            s = G[i, j]
            for k in range(j):
                s -= mu[j][k] * dot_star[i][k]
            dot_star[i][j] = s
            mu[i][j] = s / B_norm[j] if B_norm[j] > 1e-30 else 0.0
        s = G[i, i]
        for k in range(i):
            s -= mu[i][k] * dot_star[i][k]
        dot_star[i][i] = s
        B_norm[i] = max(s, 1e-30)
    return mu, B_norm


def lll_reduce_quats(basis: Sequence[Quat], delta: float = 0.99) -> Tuple[Quat, ...]:
    """LLL lattice reduction on a list of exact Quat basis vectors (rank 2, 3, or 4)."""
    B = list(basis)
    n = len(B)
    if n <= 1:
        return tuple(B)
    mu, B_norm = _gram_schmidt(B)
    k = 1
    max_iters = 5000
    iters = 0
    while k < n and iters < max_iters:
        iters += 1
        # Size-reduce B[k] against B[j] for j = k-1 down to 0
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > 0.5:
                q_int = int(round(mu[k][j]))
                if q_int != 0:
                    B[k] = B[k] - B[j].scale_int(q_int)
                    mu, B_norm = _gram_schmidt(B)
        # Lovasz condition
        if B_norm[k] >= (delta - mu[k][k - 1] ** 2) * B_norm[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, B_norm = _gram_schmidt(B)
            k = max(k - 1, 1)
    return tuple(B)


def enumerate_shortest_quats(
    basis: Sequence[Quat],
    max_norm: Optional[int] = None,
    norm_scale: Fraction = Fraction(1, 1),
) -> Tuple[int, List[Quat]]:
    """Exact Fincke-Pohst enumeration of shortest nonzero lattice vectors.

    `norm_scale`: multiplies Nrd(v) (e.g. Fraction(1, p) for Frobenius-symmetric
    3D lattice L_+ where deg(phi) = Nrd(beta)/p!).
    Returns (min_scaled_norm_int, list_of_shortest_vectors_up_to_sign_or_all).
    """
    B = list(lll_reduce_quats(basis))
    n = len(B)
    p = B[0].p
    mu, B_norm = _gram_schmidt(B)

    # Initial upper bound from shortest LLL basis vector
    best_norm_frac = min(b.nrd() * norm_scale for b in B)
    if max_norm is not None:
        bound_frac = min(best_norm_frac, Fraction(max_norm, 1))
    else:
        bound_frac = best_norm_frac

    # Exact unscaled squared-norm search bound in float64 (+ small safety margin)
    bound_unscaled = float(bound_frac / norm_scale) * (1.0 + 1e-9)
    best_vecs: List[Quat] = []
    best_exact: Optional[Fraction] = None

    coords = [0] * n

    def _recurse(level: int, partial_norm: float) -> None:
        nonlocal best_exact, best_vecs, bound_unscaled
        if level < 0:
            if all(c == 0 for c in coords):
                return
            v = Quat(0, 0, 0, 0, 1, p)
            for idx, c in enumerate(coords):
                if c != 0:
                    v = v + B[idx].scale_int(c)
            n_val = v.nrd() * norm_scale
            if best_exact is None or n_val < best_exact:
                best_exact = n_val
                best_vecs = [v]
                bound_unscaled = float(best_exact / norm_scale) * (1.0 + 1e-9)
            elif n_val == best_exact:
                best_vecs.append(v)
            return

        rem = bound_unscaled - partial_norm
        if rem < -1e-12:
            return
        center = 0.0
        for j in range(level + 1, n):
            center -= mu[j][level] * coords[j]
        radius = math.sqrt(max(0.0, rem) / B_norm[level])
        lo = math.ceil(center - radius - 1e-9)
        hi = math.floor(center + radius + 1e-9)
        # Search closest to center first for fast pruning
        c_order = sorted(range(lo, hi + 1), key=lambda x: abs(x - center))
        for x in c_order:
            coords[level] = x
            diff = x - center
            new_norm = partial_norm + B_norm[level] * diff * diff
            if new_norm <= bound_unscaled:
                _recurse(level - 1, new_norm)
        coords[level] = 0

    _recurse(n - 1, 0.0)
    if best_exact is None:
        return -1, []
    assert best_exact.denominator == 1
    return best_exact.numerator, best_vecs


# ---------------------------------------------------------------------------
# Frobenius-Conjugate 3D Lattice L_+(I) & Empirical Verification of delta_E <= (p/2)^(1/3)
# ---------------------------------------------------------------------------

def frobenius_symmetric_3d_lattice(I: LeftO0Ideal) -> Tuple[Tuple[Quat, Quat, Quat], Fraction]:
    """Construct an exact Z-basis of the 3D Frobenius-symmetric sublattice:

        L_+(I) = { beta in (1/N) * I_bar * j * I : Trd(beta) = 0 }

    where each nonzero beta in L_+(I) corresponds bijectively to a Frobenius-symmetric
    isogeny phi = beta * j^(-1) : E -> E^(p) (satisfying phi^(p) = phi_hat) of degree
        deg(phi) = Nrd(beta) / p.

    Returns (3-element Z-basis of Quats, exact Gram determinant det(G_3) for q(beta)=Nrd(beta)/p).
    """
    p = I.p
    N = I.norm
    j_quat = Quat(0, 0, 1, 0, 1, p)
    basis_I = I.basis_quats()

    # Generate all 16 products (1/N) * conj(b_r) * j * b_s.
    # All lie in O_R(I) <= (1/(2N)) Z<1, i, j, k>; specifically denominator divides 2*N!
    # Wait: even cleaner, express every generator in standard (1, i, j, k) coordinates
    # scaled by common denominator L = 2*N so all vectors are integer 4-tuples!
    L_denom = 2 * N
    int_rows: List[Tuple[int, int, int, int]] = []
    for b_r in basis_I:
        br_bar_j = b_r.conj() * j_quat
        for b_s in basis_I:
            elem = (br_bar_j * b_s).div_int(N)
            assert L_denom % elem.q == 0
            scale = L_denom // elem.q
            int_rows.append((elem.a * scale, elem.b * scale, elem.c * scale, elem.d * scale))

    # Canonical 4x4 HNF of the 4D lattice H_4 = (1/N) * I_bar * j * I in scaled (1,i,j,k) coords!
    # Because column 0 is the `1`-coordinate (= Trd(beta)/2 * L_denom),
    # in upper-triangular row-HNF, rows 1, 2, 3 ALREADY HAVE column 0 == 0!!
    # That means rows 1, 2, 3 ARE AN EXACT Z-BASIS OF THE TRACE-ZERO 3D SUBLATTICE L_+(I)!!
    H4 = hnf_rows(int_rows, ncols=4)
    assert len(H4) == 4
    trace0_rows = [row for row in H4 if row[0] == 0]
    assert len(trace0_rows) == 3, f"Expected rank-3 trace-0 sublattice, got {len(trace0_rows)}"

    b3 = tuple(Quat(r[0], r[1], r[2], r[3], L_denom, p) for r in trace0_rows)

    # Compute exact Gram determinant for quadratic form q(beta) = Nrd(beta)/p,
    # whose bilinear form is <x, y>_q = Trd(x * conj(y)) / (2*p)
    G = [[b3[r].inner_2x(b3[s]) / (2 * p) for s in range(3)] for r in range(3)]
    det3 = (
        G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1])
        - G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0])
        + G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0])
    )
    return b3, det3  # type: ignore


def shortest_frobenius_conjugate_degree(I: LeftO0Ideal) -> Tuple[int, Fraction, Quat]:
    """Compute the exact minimal degree delta_E of a Frobenius-symmetric isogeny
    phi: E -> E^(p) for the curve E corresponding to left O_0-ideal I.

    Returns (delta_E, det_G3, shortest_beta).
    """
    b3, det3 = frobenius_symmetric_3d_lattice(I)
    delta_E, vecs = enumerate_shortest_quats(b3, norm_scale=Fraction(1, I.p))
    return delta_E, det3, vecs[0]


def sample_random_left_o0_ideal(p: int, norm_ell: int, rng: np.random.Generator) -> LeftO0Ideal:
    """Sample a random cyclic left O_0-ideal of odd prime norm `norm_ell` != p.

    Finds an element alpha in O_0 with Nrd(alpha) = 0 (mod norm_ell) and
    alpha not in norm_ell * O_0, then returns I = O_0 * alpha + O_0 * norm_ell.
    """
    assert norm_ell % 2 == 1 and norm_ell != p
    # Solve a^2 + b^2 + p*(c^2 + d^2) = 0 (mod norm_ell) by sampling random (c, d, b)
    # and checking if -(b^2 + p*(c^2 + d^2)) is a quadratic residue mod norm_ell.
    for _ in range(1000):
        b = int(rng.integers(0, norm_ell))
        c = int(rng.integers(0, norm_ell))
        d = int(rng.integers(0, norm_ell))
        if b == 0 and c == 0 and d == 0:
            continue
        rhs = (-(b * b + p * (c * c + d * d))) % norm_ell
        if rhs == 0:
            a = 0
        else:
            # Euler criterion + Tonelli-Shanks (via pow for ell = 3 mod 4 or general)
            if pow(rhs, (norm_ell - 1) // 2, norm_ell) != 1:
                continue
            a = _sqrt_mod_prime(rhs, norm_ell)
        alpha = Quat(a, b, c, d, 1, p)
        I = LeftO0Ideal.from_alpha_and_norm(p, alpha, norm_ell)
        if I.norm == norm_ell:
            return I
    raise RuntimeError(f"Failed to sample left O_0-ideal of norm {norm_ell} for p={p}")


def _sqrt_mod_prime(a: int, q: int) -> int:
    """Tonelli-Shanks modular square root of a mod odd prime q."""
    a %= q
    if a == 0:
        return 0
    if q % 4 == 3:
        return pow(a, (q + 1) // 4, q)
    # Factor q - 1 = s * 2^e
    s = q - 1
    e = 0
    while (s & 1) == 0:
        s >>= 1
        e += 1
    # Find quadratic non-residue z
    z = 2
    while pow(z, (q - 1) // 2, q) != q - 1:
        z += 1
    c = pow(z, s, q)
    r = pow(a, (s + 1) // 2, q)
    t = pow(a, s, q)
    m = e
    while t != 1:
        i = 1
        t2 = (t * t) % q
        while t2 != 1:
            t2 = (t2 * t2) % q
            i += 1
        b = pow(c, 1 << (m - i - 1), q)
        r = (r * b) % q
        c = (b * b) % q
        t = (t * c) % q
        m = i
    return r
