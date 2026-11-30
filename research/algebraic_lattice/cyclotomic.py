"""Exact cyclotomic ring arithmetic O_m = Z[X]/Phi_m(X) and SL_2(O_m) primitives."""

from __future__ import annotations

from functools import lru_cache
from math import gcd
from typing import List, Sequence, Tuple

import numpy as np
import sympy as sp
from sympy import ZZ
from sympy.matrices.normalforms import hermite_normal_form
from sympy.polys.matrices import DomainMatrix


class CyclotomicRing:
    """Exact arithmetic in the m-th cyclotomic ring O_m = Z[zeta_m] = Z[X]/Phi_m(X)."""

    def __init__(self, m: int):
        if m < 3:
            raise ValueError(f"Conductor m must be >= 3, got {m}")
        self.m = m
        x = sp.Symbol("x")
        phi = sp.Poly(sp.cyclotomic_poly(m, x), x)
        self.phi_poly = phi
        self.n = int(phi.degree())
        coeffs = [int(c) for c in phi.all_coeffs()]  # [1, c_{n-1}, ..., c_0]
        self.phi_coeffs = coeffs

        # Companion matrix C for multiplication by zeta_m in power basis {1, zeta, ..., zeta^{n-1}}
        C = np.zeros((self.n, self.n), dtype=object)
        for i in range(self.n - 1):
            C[i + 1, i] = 1
        for i in range(self.n):
            C[i, self.n - 1] = -coeffs[self.n - i]
        self.C = C

        # Precompute C^k for k = 0, ..., m - 1 (exact integer entries)
        C_pows: List[np.ndarray] = [np.eye(self.n, dtype=object)]
        for _ in range(1, m):
            C_pows.append(C_pows[-1] @ C)
        self.C_pows = C_pows

        # Sanity: C^m == I
        assert np.array_equal(C_pows[-1] @ C, np.eye(self.n, dtype=object))

        # Galois group units (Z/mZ)^x
        self.units = [k for k in range(1, m) if gcd(k, m) == 1]
        self.conj_mat = self.galois_matrix(m - 1)

        # Trace vector: tr_vec[k] = Tr_{K_m/Q}(zeta_m^k) for k = 0..n-1
        self.tr_vec = np.array(
            [int(np.trace(self.C_pows[k])) for k in range(self.n)], dtype=object
        )

        # Trace Gram matrix T[i, j] = Tr_{K_m/Q}(conj(zeta_m^i) * zeta_m^j)
        T = np.zeros((self.n, self.n), dtype=object)
        for i in range(self.n):
            ei = self.basis_vec(i)
            ci = self.conj_mat @ ei
            Mci = self.mul_matrix(ci)
            for j in range(self.n):
                prod = Mci @ self.basis_vec(j)
                T[i, j] = int(self.tr_vec @ prod)
        self.trace_gram = T

        # Canonical embedding matrix V (n x n complex): V[row_idx, j] = exp(2*pi*i * u * j / m)
        angles = 2.0 * np.pi * np.outer(self.units, np.arange(self.n)) / m
        self.canonical_matrix = np.exp(1j * angles)

    def zero(self) -> np.ndarray:
        return np.zeros(self.n, dtype=object)

    def one(self) -> np.ndarray:
        v = np.zeros(self.n, dtype=object)
        v[0] = 1
        return v

    def basis_vec(self, idx: int) -> np.ndarray:
        v = np.zeros(self.n, dtype=object)
        v[idx] = 1
        return v

    def zeta_pow(self, k: int) -> np.ndarray:
        return (self.C_pows[k % self.m] @ self.one()).copy()

    def galois_matrix(self, k: int) -> np.ndarray:
        """Return n x n integer matrix for sigma_k: zeta_m -> zeta_m^k."""
        k = k % self.m
        if gcd(k, self.m) != 1:
            raise ValueError(f"k={k} is not coprime to m={self.m}")
        Ck = self.C_pows[k]
        G = np.zeros((self.n, self.n), dtype=object)
        v = self.one()
        for j in range(self.n):
            G[:, j] = v
            v = Ck @ v
        return G

    def involutions(self) -> List[int]:
        """Return all nontrivial elements k in (Z/mZ)^x with k^2 = 1 mod m."""
        return [k for k in self.units if k != 1 and (k * k) % self.m == 1]

    def galois_order(self, k: int) -> int:
        """Multiplicative order of k in (Z/mZ)^x."""
        k = k % self.m
        cur = k
        order = 1
        while cur != 1:
            cur = (cur * k) % self.m
            order += 1
        return order

    def mul_matrix(self, a: np.ndarray) -> np.ndarray:
        """Return n x n matrix representing multiplication by element a."""
        M = np.zeros((self.n, self.n), dtype=object)
        for i in range(self.n):
            if a[i] != 0:
                M = M + a[i] * self.C_pows[i]
        return M

    def mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.mul_matrix(a) @ b

    def conj(self, a: np.ndarray) -> np.ndarray:
        return self.conj_mat @ a

    def trace(self, a: np.ndarray) -> int:
        return int(self.tr_vec @ a)

    def hermitian_inner(self, a: np.ndarray, b: np.ndarray) -> int:
        """Exact Tr_{K_m/Q}(conj(a) * b)."""
        return int(a @ self.trace_gram @ b)

    # --- 2x2 Matrix helpers over O_m ---

    def mat_eye(self) -> List[List[np.ndarray]]:
        return [[self.one(), self.zero()], [self.zero(), self.one()]]

    def mat_mul(
        self, A: Sequence[Sequence[np.ndarray]], B: Sequence[Sequence[np.ndarray]]
    ) -> List[List[np.ndarray]]:
        return [
            [
                self.mul(A[i][0], B[0][j]) + self.mul(A[i][1], B[1][j])
                for j in range(2)
            ]
            for i in range(2)
        ]

    def mat_adj(self, A: Sequence[Sequence[np.ndarray]]) -> List[List[np.ndarray]]:
        return [[A[1][1].copy(), -A[0][1].copy()], [-A[1][0].copy(), A[0][0].copy()]]

    def mat_star(self, A: Sequence[Sequence[np.ndarray]]) -> List[List[np.ndarray]]:
        return [[self.conj(A[j][i]) for j in range(2)] for i in range(2)]

    def mat_gal(
        self, A: Sequence[Sequence[np.ndarray]], G: np.ndarray
    ) -> List[List[np.ndarray]]:
        return [[G @ A[i][j] for j in range(2)] for i in range(2)]

    def mat_det(self, A: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        return self.mul(A[0][0], A[1][1]) - self.mul(A[0][1], A[1][0])

    def pack_mat2(self, X: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        return np.concatenate([X[0][0], X[0][1], X[1][0], X[1][1]])

    def unpack_mat2(self, v: np.ndarray) -> List[List[np.ndarray]]:
        n = self.n
        return [[v[0:n], v[n : 2 * n]], [v[2 * n : 3 * n], v[3 * n : 4 * n]]]

    def random_sl2(
        self,
        rng: np.random.Generator,
        steps: int = 3,
        coeff_bound: int = 1,
        sparse: int | None = None,
    ) -> List[List[np.ndarray]]:
        """Generate a nontrivial unimodular key B in SL_2(O_m) via elementary factors."""
        B = self.mat_eye()
        for s in range(steps):
            if sparse is not None and sparse < self.n:
                u = np.zeros(self.n, dtype=object)
                idxs = rng.choice(self.n, size=sparse, replace=False)
                vals = rng.integers(-coeff_bound, coeff_bound + 1, size=sparse)
                for idx, val in zip(idxs, vals):
                    u[int(idx)] = int(val)
            else:
                u = np.array(
                    [int(z) for z in rng.integers(-coeff_bound, coeff_bound + 1, size=self.n)],
                    dtype=object,
                )
            if s % 2 == 0:
                E = [[self.one(), u], [self.zero(), self.one()]]
            else:
                E = [[self.one(), self.zero()], [u, self.one()]]
            B = self.mat_mul(B, E)
        assert np.array_equal(self.mat_det(B), self.one())
        return B

    def public_gram(self, B: Sequence[Sequence[np.ndarray]]) -> List[List[np.ndarray]]:
        """Compute public Hermitian Gram matrix Q = B^* B."""
        return self.mat_mul(self.mat_star(B), B)

    def module_gram_matrix(self, Q: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
        """Return 2n x 2n integer Gram matrix of (O_m^2, Q) under Tr_{K_m/Q}(v^* Q v)."""
        n = self.n
        G = np.zeros((2 * n, 2 * n), dtype=object)
        for j in range(2 * n):
            ej = np.zeros(2 * n, dtype=object)
            ej[j] = 1
            v0, v1 = ej[:n], ej[n:]
            w0 = self.mul(Q[0][0], v0) + self.mul(Q[0][1], v1)
            w1 = self.mul(Q[1][0], v0) + self.mul(Q[1][1], v1)
            G[:n, j] = self.trace_gram @ w0
            G[n:, j] = self.trace_gram @ w1
        return G


@lru_cache(maxsize=32)
def get_ring(m: int) -> CyclotomicRing:
    return CyclotomicRing(m)


def primitive_nullspace(matrix_int: np.ndarray) -> np.ndarray:
    """Compute an exact primitive Z-basis (columns) for ker(matrix_int) cap Z^d.

    Uses SymPy DomainMatrix nullspace over QQ followed by exact HNF saturation.
    Returns shape (d, rank) array with dtype=object (arbitrary precision ints).
    """
    rows, cols = matrix_int.shape
    dm = DomainMatrix(
        [[ZZ(int(x)) for x in row] for row in matrix_int], (rows, cols), ZZ
    )
    ns_q = dm.to_field().nullspace()
    rank = ns_q.shape[0]
    if rank == 0:
        return np.zeros((cols, 0), dtype=object)

    R_rows = []
    for i in range(rank):
        row = [ns_q[i, j].element for j in range(cols)]
        lcm = 1
        for el in row:
            lcm = sp.ilcm(lcm, int(el.denominator))
        R_rows.append(
            [int(el.numerator) * (lcm // int(el.denominator)) for el in row]
        )

    M_sp = sp.Matrix(R_rows)  # rank x cols
    H = hermite_normal_form(M_sp)  # rank x rank
    L_prim = H.inv() * M_sp  # rank x cols, exact primitive integer rows
    # LLL-reduce the primitive row basis using exact arbitrary-precision DomainMatrix.lll()
    # to keep basis coefficients tiny and avoid float64 overflow in downstream Gram matrices.
    dm_prim = DomainMatrix(
        [[ZZ(int(L_prim[r, c])) for c in range(cols)] for r in range(rank)],
        (rank, cols),
        ZZ,
    )
    dm_red = dm_prim.lll()
    return np.array(
        [[int(dm_red[j, i].element) for j in range(rank)] for i in range(cols)],
        dtype=object,
    )


def exact_det(mat_int: np.ndarray) -> int:
    """Exact integer determinant using SymPy DomainMatrix over ZZ."""
    n = mat_int.shape[0]
    dm = DomainMatrix(
        [[ZZ(int(x)) for x in row] for row in mat_int], (n, n), ZZ
    )
    return int(dm.det())


def powerful_basis_gram_squarefree(primes: Sequence[int]) -> np.ndarray:
    """Return normalized trace Gram matrix of the powerful basis of O_{prod p_j}.

    For odd primes p_1, ..., p_r, O_m = bigotimes_j O_{p_j}, and under
    (1/m) Tr_{K_m/Q}(conj(x)*y), the powerful basis Gram matrix is the exact
    Kronecker product bigotimes_j (I_{p_j - 1} - (1/p_j) J_{p_j - 1}).
    """
    G = np.array([[1.0]], dtype=float)
    for p in primes:
        d = p - 1
        Gp = np.eye(d, dtype=float) - np.ones((d, d), dtype=float) / p
        G = np.kron(G, Gp)
    return G
