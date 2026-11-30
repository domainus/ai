"""Exact finite field arithmetic GF(p^e) and vectorized exact linear algebra over GF(q).

Supports:
- Any prime field GF(p) (p = 2, 3, 5, 7, 11, 13, 17, 19, 31, ...)
- Any finite extension field GF(p^e) with q = p^e <= 65536 using primitive polynomials
  and log/exp lookup tables for fast, exact, zero-floating-point arithmetic.
- Field embeddings GF(q) -> GF(q^l) via explicit irreducible polynomials (used for
  SNOVA eigenspace splitting over F_{q^l}).
- Exact RREF, rank, right/left nullspace, matrix inverse, subspace equality,
  and Pfaffian / determinant over GF(q).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def _factor_prime_power(q: int) -> Tuple[int, int]:
    """Return (p, e) such that q == p**e with p prime, or raise ValueError."""
    if q < 2:
        raise ValueError(f"Field order must be >= 2, got {q}")
    # Find smallest prime divisor
    p = 2
    while p * p <= q:
        if q % p == 0:
            break
        p += 1 if p == 2 else 2
    else:
        return q, 1
    e = 0
    tmp = q
    while tmp % p == 0:
        tmp //= p
        e += 1
    if tmp != 1 or not _is_prime(p):
        raise ValueError(f"{q} is not a prime power")
    return p, e


# Standard primitive polynomials over GF(p), coefficients in ascending degree order:
# c[0] + c[1]*x + ... + c[e]*x^e = 0 (with c[e] == 1).
_PRIMITIVE_POLYS: Dict[Tuple[int, int], Tuple[int, ...]] = {
    (2, 2): (1, 1, 1),                      # x^2 + x + 1
    (2, 3): (1, 1, 0, 1),                   # x^3 + x + 1
    (2, 4): (1, 1, 0, 0, 1),                # x^4 + x + 1 (MAYO / SNOVA GF(16))
    (2, 5): (1, 0, 1, 0, 0, 1),             # x^5 + x^2 + 1
    (2, 6): (1, 1, 0, 0, 0, 0, 1),          # x^6 + x + 1
    (2, 7): (1, 1, 0, 0, 0, 0, 0, 1),       # x^7 + x + 1
    (2, 8): (1, 0, 1, 1, 1, 0, 0, 0, 1),    # x^8 + x^4 + x^3 + x^2 + 1 (primitive over GF(2))
    (2, 9): (1, 0, 0, 0, 1, 0, 0, 0, 0, 1), # x^9 + x^4 + 1
    (2, 10): (1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1),  # x^10 + x^3 + 1
    (2, 12): (1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1),  # x^12 + x^6 + x^4 + x + 1
    (3, 2): (2, 1, 1),                      # x^2 + x + 2 over GF(3)
    (3, 3): (1, 2, 0, 1),                   # x^3 + 2x + 1 over GF(3)
    (3, 4): (2, 1, 0, 0, 1),                # x^4 + x + 2 over GF(3)
    (5, 2): (2, 1, 1),                      # x^2 + x + 2 over GF(5)
    (5, 3): (2, 3, 0, 1),                   # x^3 + 3x + 2 over GF(5)
    (7, 2): (3, 1, 1),                      # x^2 + x + 3 over GF(7)
    (7, 3): (2, 3, 0, 1),                   # x^3 + 3x + 2 over GF(7)
    (11, 2): (2, 1, 1),                     # x^2 + x + 2 over GF(11)
    (13, 2): (2, 1, 1),                     # x^2 + x + 2 over GF(13)
}


def _poly_mul_mod_p(a: List[int], b: List[int], mod: Tuple[int, ...], p: int) -> List[int]:
    e = len(mod) - 1
    res = [0] * (2 * e)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if bj == 0:
                continue
            res[i + j] = (res[i + j] + ai * bj) % p
    for deg in range(len(res) - 1, e - 1, -1):
        coeff = res[deg]
        if coeff != 0:
            for k in range(e + 1):
                res[deg - e + k] = (res[deg - e + k] - coeff * mod[k]) % p
    return res[:e]


def _poly_to_int(coeffs: Sequence[int], p: int) -> int:
    val = 0
    for c in reversed(coeffs):
        val = val * p + (c % p)
    return val


def _int_to_poly(val: int, p: int, e: int) -> List[int]:
    coeffs = []
    for _ in range(e):
        coeffs.append(val % p)
        val //= p
    return coeffs


def _find_primitive_poly(p: int, e: int) -> Tuple[int, ...]:
    """Find a primitive monic polynomial of degree e over GF(p)."""
    if (p, e) in _PRIMITIVE_POLYS:
        poly = _PRIMITIVE_POLYS[(p, e)]
        if _is_primitive_poly(poly, p):
            return poly
    q = p**e
    # Enumerate monic polynomials of degree e
    for idx in range(p**e):
        coeffs = _int_to_poly(idx, p, e) + [1]
        if coeffs[0] == 0:
            continue
        if _is_primitive_poly(tuple(coeffs), p):
            return tuple(coeffs)
    raise RuntimeError(f"Could not find primitive polynomial for GF({p}^{e})")


def _prime_factors(n: int) -> List[int]:
    factors = []
    d = 2
    while d * d <= n:
        if n % d == 0:
            factors.append(d)
            while n % d == 0:
                n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        factors.append(n)
    return factors


def _poly_pow_mod_p(base: List[int], exp: int, mod: Tuple[int, ...], p: int) -> List[int]:
    e = len(mod) - 1
    res = [1] + [0] * (e - 1)
    cur = list(base)
    while exp > 0:
        if exp & 1:
            res = _poly_mul_mod_p(res, cur, mod, p)
        cur = _poly_mul_mod_p(cur, cur, mod, p)
        exp >>= 1
    return res


def _is_primitive_poly(mod: Tuple[int, ...], p: int) -> bool:
    e = len(mod) - 1
    order = p**e - 1
    x = [0, 1] + [0] * (e - 2) if e >= 2 else [0]
    one = [1] + [0] * (e - 1)
    if _poly_pow_mod_p(x, order, mod, p) != one:
        return False
    for r in _prime_factors(order):
        if _poly_pow_mod_p(x, order // r, mod, p) == one:
            return False
    return True


class FiniteField:
    """Exact finite field GF(q) with q = p^e represented as integers 0..q-1.

    Element encoding:
    - For prime fields (e == 1): standard integers 0..p-1.
    - For extension fields (e > 1): base-p polynomial representation
      sum_{i=0}^{e-1} c_i * p^i, so 0 is additive zero, 1 is multiplicative identity,
      and subfield GF(p) is literally {0, 1, ..., p-1}.
    """

    def __init__(self, q: int, primitive_poly: Optional[Tuple[int, ...]] = None):
        p, e = _factor_prime_power(q)
        self.q: int = q
        self.p: int = p
        self.e: int = e
        self.char: int = p
        self.is_prime: bool = (e == 1)
        self.dtype = np.int32 if q <= 65536 else np.int64

        if self.is_prime:
            self.primitive_poly: Optional[Tuple[int, ...]] = None
            self._inv_table = np.zeros(q, dtype=self.dtype)
            for a in range(1, q):
                self._inv_table[a] = pow(a, q - 2, q)
            self._neg_table = np.array([(q - a) % q for a in range(q)], dtype=self.dtype)
            # Find primitive root for log/exp if small
            if q <= 65536:
                g = self._find_primitive_root_prime(q)
                self.generator = g
                self._exp = np.empty(2 * (q - 1), dtype=self.dtype)
                self._log = np.full(q, -1, dtype=np.int32)
                cur = 1
                for k in range(q - 1):
                    self._exp[k] = cur
                    self._exp[k + q - 1] = cur
                    self._log[cur] = k
                    cur = (cur * g) % q
        else:
            if q > 65536:
                raise ValueError(f"Extension field GF({q}) > 65536 not supported by lookup tables")
            poly = primitive_poly if primitive_poly is not None else _find_primitive_poly(p, e)
            if len(poly) != e + 1 or poly[-1] % p != 1 or not _is_primitive_poly(poly, p):
                raise ValueError(f"Polynomial {poly} is not primitive of degree {e} over GF({p})")
            self.primitive_poly = poly
            self.generator = p  # corresponds to polynomial x

            # Build log/exp tables via multiplication by x mod poly
            self._exp = np.empty(2 * (q - 1), dtype=self.dtype)
            self._log = np.full(q, -1, dtype=np.int32)
            cur_poly = [1] + [0] * (e - 1)
            x_poly = [0, 1] + [0] * (e - 2)
            for k in range(q - 1):
                val = _poly_to_int(cur_poly, p)
                self._exp[k] = val
                self._exp[k + q - 1] = val
                self._log[val] = k
                cur_poly = _poly_mul_mod_p(cur_poly, x_poly, poly, p)

            # Build inverse & negation tables
            self._inv_table = np.zeros(q, dtype=self.dtype)
            for a in range(1, q):
                self._inv_table[a] = self._exp[(q - 1 - self._log[a]) % (q - 1)]

            self._neg_table = np.zeros(q, dtype=self.dtype)
            if p == 2:
                self._neg_table = np.arange(q, dtype=self.dtype)
            else:
                for a in range(q):
                    coeffs = _int_to_poly(a, p, e)
                    neg_coeffs = [(-c) % p for c in coeffs]
                    self._neg_table[a] = _poly_to_int(neg_coeffs, p)

            # Build explicit add/sub tables for small non-binary extensions
            self._use_xor_add = (p == 2)
            if not self._use_xor_add and q <= 1024:
                self._add_table = np.zeros((q, q), dtype=self.dtype)
                polys = [_int_to_poly(a, p, e) for a in range(q)]
                for a in range(q):
                    pa = polys[a]
                    for b in range(q):
                        pb = polys[b]
                        self._add_table[a, b] = _poly_to_int(
                            [(pa[k] + pb[k]) % p for k in range(e)], p
                        )
            else:
                self._add_table = None

            # Precompute full mul table for very small fields (q <= 256)
            if q <= 256:
                self._mul_table = np.zeros((q, q), dtype=self.dtype)
                for a in range(1, q):
                    la = self._log[a]
                    for b in range(1, q):
                        self._mul_table[a, b] = self._exp[la + self._log[b]]
            else:
                self._mul_table = None

    @staticmethod
    def _find_primitive_root_prime(p: int) -> int:
        if p == 2:
            return 1
        order = p - 1
        factors = _prime_factors(order)
        for g in range(2, p):
            if all(pow(g, order // r, p) != 1 for r in factors):
                return g
        raise RuntimeError(f"No primitive root mod {p}")

    def __repr__(self) -> str:
        return f"GF({self.q})" if self.is_prime else f"GF({self.p}^{self.e})"

    # ---- Scalar operations ----

    def add(self, a: int, b: int) -> int:
        if self.is_prime:
            return (int(a) + int(b)) % self.p
        if self._use_xor_add:
            return int(a) ^ int(b)
        if self._add_table is not None:
            return int(self._add_table[a, b])
        pa = _int_to_poly(int(a), self.p, self.e)
        pb = _int_to_poly(int(b), self.p, self.e)
        return _poly_to_int([(pa[k] + pb[k]) % self.p for k in range(self.e)], self.p)

    def sub(self, a: int, b: int) -> int:
        if self.is_prime:
            return (int(a) - int(b)) % self.p
        if self._use_xor_add:
            return int(a) ^ int(b)
        return self.add(a, int(self._neg_table[b]))

    def neg(self, a: int) -> int:
        return int(self._neg_table[a])

    def mul(self, a: int, b: int) -> int:
        a = int(a)
        b = int(b)
        if a == 0 or b == 0:
            return 0
        if self.is_prime:
            return (a * b) % self.p
        if self._mul_table is not None:
            return int(self._mul_table[a, b])
        return int(self._exp[self._log[a] + self._log[b]])

    def inv(self, a: int) -> int:
        a = int(a)
        if a == 0:
            raise ZeroDivisionError("Zero has no multiplicative inverse")
        return int(self._inv_table[a])

    def div(self, a: int, b: int) -> int:
        return self.mul(a, self.inv(b))

    def pow(self, a: int, exp: int) -> int:
        a = int(a)
        if exp == 0:
            return 1
        if a == 0:
            if exp < 0:
                raise ZeroDivisionError("0 raised to negative power")
            return 0
        if exp < 0:
            a = self.inv(a)
            exp = -exp
        if self.is_prime:
            return pow(a, exp, self.p)
        return int(self._exp[(self._log[a] * (exp % (self.q - 1))) % (self.q - 1)])

    # ---- Vectorized NumPy array operations ----

    def arr(self, data) -> np.ndarray:
        a = np.asarray(data, dtype=self.dtype)
        if self.is_prime:
            return np.mod(a, self.p).astype(self.dtype)
        return a

    def zeros(self, shape) -> np.ndarray:
        return np.zeros(shape, dtype=self.dtype)

    def eye(self, n: int) -> np.ndarray:
        return np.eye(n, dtype=self.dtype)

    def random_array(self, shape, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.q, size=shape, dtype=self.dtype)

    def add_arr(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.is_prime:
            return ((A.astype(np.int64) + B.astype(np.int64)) % self.p).astype(self.dtype)
        if self._use_xor_add:
            return np.bitwise_xor(A, B).astype(self.dtype)
        if self._add_table is not None:
            return self._add_table[A, B]
        # Fallback for large odd extension fields: digitwise mod p
        res = np.zeros(np.broadcast_shapes(A.shape, B.shape), dtype=self.dtype)
        a_cur = np.broadcast_to(A, res.shape).copy()
        b_cur = np.broadcast_to(B, res.shape).copy()
        mult = 1
        for _ in range(self.e):
            da = a_cur % self.p
            db = b_cur % self.p
            res += ((da + db) % self.p) * mult
            a_cur //= self.p
            b_cur //= self.p
            mult *= self.p
        return res

    def sub_arr(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.is_prime:
            return ((A.astype(np.int64) - B.astype(np.int64)) % self.p).astype(self.dtype)
        if self._use_xor_add:
            return np.bitwise_xor(A, B).astype(self.dtype)
        return self.add_arr(A, self._neg_table[B])

    def neg_arr(self, A: np.ndarray) -> np.ndarray:
        return self._neg_table[A]

    def mul_arr(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.is_prime:
            return ((A.astype(np.int64) * B.astype(np.int64)) % self.p).astype(self.dtype)
        if self._mul_table is not None:
            return self._mul_table[A, B]
        shape = np.broadcast_shapes(A.shape, B.shape)
        Ab = np.broadcast_to(A, shape)
        Bb = np.broadcast_to(B, shape)
        out = np.zeros(shape, dtype=self.dtype)
        nz = (Ab != 0) & (Bb != 0)
        if np.any(nz):
            out[nz] = self._exp[self._log[Ab[nz]] + self._log[Bb[nz]]]
        return out

    def mul_scalar(self, A: np.ndarray, c: int) -> np.ndarray:
        c = int(c)
        if c == 0:
            return np.zeros_like(A, dtype=self.dtype)
        if c == 1:
            return A.astype(self.dtype, copy=True)
        if self.is_prime:
            return ((A.astype(np.int64) * c) % self.p).astype(self.dtype)
        if self._mul_table is not None:
            return self._mul_table[A, c]
        out = np.zeros_like(A, dtype=self.dtype)
        nz = A != 0
        if np.any(nz):
            out[nz] = self._exp[self._log[A[nz]] + self._log[c]]
        return out

    def matmul(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Exact matrix product A @ B over GF(q)."""
        A = np.asarray(A, dtype=self.dtype)
        B = np.asarray(B, dtype=self.dtype)
        if self.is_prime:
            # Avoid int64 overflow even for large dimensions by chunking if needed
            k = A.shape[1]
            if k * (self.p - 1) * (self.p - 1) < (1 << 62):
                return (A.astype(np.int64) @ B.astype(np.int64) % self.p).astype(self.dtype)
            out = np.zeros((A.shape[0], B.shape[1]), dtype=np.int64)
            step = max(1, (1 << 60) // max(1, (self.p - 1) ** 2))
            for i in range(0, k, step):
                out = (out + A[:, i : i + step].astype(np.int64) @ B[i : i + step, :].astype(np.int64)) % self.p
            return out.astype(self.dtype)
        # Extension field: loop over inner dimension k with vectorized outer product
        m, k = A.shape
        k2, n = B.shape
        if k != k2:
            raise ValueError(f"Incompatible shapes {A.shape} and {B.shape}")
        out = np.zeros((m, n), dtype=self.dtype)
        for t in range(k):
            col = A[:, t : t + 1]
            row = B[t : t + 1, :]
            prod = self.mul_arr(col, row)
            out = self.add_arr(out, prod)
        return out

    def matvec(self, A: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self.matmul(A, x.reshape(-1, 1)).reshape(-1)

    def dot(self, u: np.ndarray, v: np.ndarray) -> int:
        prod = self.mul_arr(u, v)
        if self.is_prime:
            return int(np.sum(prod, dtype=np.int64) % self.p)
        if self._use_xor_add:
            return int(np.bitwise_xor.reduce(prod)) if prod.size > 0 else 0
        acc = 0
        for x in prod.ravel():
            acc = self.add(acc, int(x))
        return acc

    def frobenius(self, A: np.ndarray, step: int = 1) -> np.ndarray:
        """Apply x -> x^(p^step) elementwise."""
        exp = self.p**step
        out = np.zeros_like(A, dtype=self.dtype)
        nz = A != 0
        if self.is_prime:
            return A.copy()
        if np.any(nz):
            idx = (self._log[A[nz]].astype(np.int64) * (exp % (self.q - 1))) % (self.q - 1)
            out[nz] = self._exp[idx]
        return out

    # ---- Exact Linear Algebra ----

    def rref(self, A: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        """Compute exact Reduced Row Echelon Form of A over GF(q).

        Returns (R, pivot_cols).
        """
        R = np.array(A, dtype=self.dtype, copy=True)
        if R.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {R.shape}")
        nrows, ncols = R.shape
        pivots: List[int] = []
        row = 0
        for col in range(ncols):
            if row >= nrows:
                break
            # Find first nonzero entry in column at or below `row`
            nz_rel = np.flatnonzero(R[row:, col])
            if nz_rel.size == 0:
                continue
            piv = row + int(nz_rel[0])
            if piv != row:
                R[[row, piv]] = R[[piv, row]]
            # Normalize pivot row
            piv_val = int(R[row, col])
            if piv_val != 1:
                inv_piv = self.inv(piv_val)
                R[row, col:] = self.mul_scalar(R[row, col:], inv_piv)
            # Eliminate all other rows in this column
            elim_rows = np.flatnonzero(R[:, col])
            elim_rows = elim_rows[elim_rows != row]
            if elim_rows.size > 0:
                factors = R[elim_rows, col : col + 1]
                sub = self.mul_arr(factors, R[row : row + 1, col:])
                R[elim_rows, col:] = self.sub_arr(R[elim_rows, col:], sub)
            pivots.append(col)
            row += 1
        return R, pivots

    def rank(self, A: np.ndarray) -> int:
        """Exact rank of matrix A over GF(q) via row echelon elimination (faster than full RREF)."""
        R = np.array(A, dtype=self.dtype, copy=True)
        if R.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {R.shape}")
        nrows, ncols = R.shape
        row = 0
        for col in range(ncols):
            if row >= nrows:
                break
            nz_rel = np.flatnonzero(R[row:, col])
            if nz_rel.size == 0:
                continue
            piv = row + int(nz_rel[0])
            if piv != row:
                R[[row, piv]] = R[[piv, row]]
            piv_val = int(R[row, col])
            if piv_val != 1:
                R[row, col:] = self.mul_scalar(R[row, col:], self.inv(piv_val))
            # Only eliminate below `row` for rank!
            if row + 1 < nrows:
                below = np.flatnonzero(R[row + 1 :, col]) + (row + 1)
                if below.size > 0:
                    factors = R[below, col : col + 1]
                    sub = self.mul_arr(factors, R[row : row + 1, col:])
                    R[below, col:] = self.sub_arr(R[below, col:], sub)
            row += 1
        return row

    def nullspace(self, A: np.ndarray) -> np.ndarray:
        """Return basis of right kernel {x : A x = 0} as rows of shape (nullity, ncols)."""
        R, pivots = self.rref(A)
        ncols = R.shape[1]
        piv_set = set(pivots)
        free_cols = [c for c in range(ncols) if c not in piv_set]
        nullity = len(free_cols)
        if nullity == 0:
            return np.zeros((0, ncols), dtype=self.dtype)
        K = np.zeros((nullity, ncols), dtype=self.dtype)
        for idx, fc in enumerate(free_cols):
            K[idx, fc] = 1
            for r_idx, pc in enumerate(pivots):
                val = int(R[r_idx, fc])
                if val != 0:
                    K[idx, pc] = self.neg(val)
        return K

    def left_nullspace(self, A: np.ndarray) -> np.ndarray:
        return self.nullspace(A.T)

    def inv_matrix(self, A: np.ndarray) -> np.ndarray:
        n = A.shape[0]
        if A.shape != (n, n):
            raise ValueError("Matrix must be square")
        aug = np.concatenate([A.astype(self.dtype), self.eye(n)], axis=1)
        R, pivots = self.rref(aug)
        if len(pivots) != n or pivots[-1] >= n:
            raise ValueError("Matrix is singular over " + repr(self))
        return R[:, n:].copy()

    def det(self, A: np.ndarray) -> int:
        n = A.shape[0]
        if A.shape != (n, n):
            raise ValueError("Matrix must be square")
        if n == 0:
            return 1
        R = np.array(A, dtype=self.dtype, copy=True)
        det_val = 1
        for col in range(n):
            nz_rel = np.flatnonzero(R[col:, col])
            if nz_rel.size == 0:
                return 0
            piv = col + int(nz_rel[0])
            if piv != col:
                R[[col, piv]] = R[[piv, col]]
                det_val = self.neg(det_val)
            piv_val = int(R[col, col])
            det_val = self.mul(det_val, piv_val)
            inv_piv = self.inv(piv_val)
            if col + 1 < n:
                below = np.flatnonzero(R[col + 1 :, col]) + (col + 1)
                if below.size > 0:
                    factors = self.mul_scalar(R[below, col : col + 1], inv_piv)
                    sub = self.mul_arr(factors, R[col : col + 1, col:])
                    R[below, col:] = self.sub_arr(R[below, col:], sub)
        return det_val

    def subspace_equal(self, B1: np.ndarray, B2: np.ndarray) -> bool:
        """Check whether rowspace(B1) == rowspace(B2) exactly."""
        R1, p1 = self.rref(B1)
        R2, p2 = self.rref(B2)
        if len(p1) != len(p2) or p1 != p2:
            return False
        r = len(p1)
        return bool(np.array_equal(R1[:r], R2[:r]))

    def random_invertible(self, n: int, rng: np.random.Generator) -> np.ndarray:
        while True:
            M = self.random_array((n, n), rng)
            if self.rank(M) == n:
                return M

    # ---- Subfield embedding & polynomial utilities ----

    def embed_subfield(self, sub: "FiniteField") -> np.ndarray:
        """Compute an explicit ring homomorphism phi: sub -> self as an array of length sub.q.

        Requires sub.p == self.p and sub.e divides self.e.
        """
        if sub.p != self.p or self.e % sub.e != 0:
            raise ValueError(f"{sub} is not a subfield of {self}")
        if sub.q == self.q:
            return np.arange(self.q, dtype=self.dtype)
        if sub.is_prime:
            # GF(p) is literally {0, 1, ..., p-1} in our base-p representation!
            return np.arange(sub.q, dtype=self.dtype)
        # Find a root alpha in self of sub.primitive_poly
        poly = sub.primitive_poly
        assert poly is not None
        alpha = None
        for cand in range(1, self.q):
            # Evaluate poly(cand) in self
            val = 0
            cur = 1
            for c in poly:
                if c != 0:
                    val = self.add(val, self.mul(c, cur))
                cur = self.mul(cur, cand)
            if val == 0:
                alpha = cand
                break
        if alpha is None:
            raise RuntimeError(f"Could not find root of {poly} in {self}")
        mapping = np.zeros(sub.q, dtype=self.dtype)
        for x in range(sub.q):
            coeffs = _int_to_poly(x, sub.p, sub.e)
            val = 0
            cur = 1
            for c in coeffs:
                if c != 0:
                    val = self.add(val, self.mul(c, cur))
                cur = self.mul(cur, alpha)
            mapping[x] = val
        return mapping

    def eval_charpoly_roots(self, S: np.ndarray) -> List[int]:
        """Find all eigenvalues of S in self by testing det(S - lam * I) == 0."""
        n = S.shape[0]
        I = self.eye(n)
        roots = []
        for lam in range(self.q):
            M = self.sub_arr(S, self.mul_scalar(I, lam))
            if self.det(M) == 0:
                roots.append(lam)
        return roots


_FIELD_CACHE: Dict[int, FiniteField] = {}


def GF(q: int) -> FiniteField:
    """Cached factory for GF(q)."""
    if q not in _FIELD_CACHE:
        _FIELD_CACHE[q] = FiniteField(q)
    return _FIELD_CACHE[q]
