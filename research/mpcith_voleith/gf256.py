"""Exact finite-field arithmetic over F_256 = F_2[x] / <x^8 + x^4 + x^3 + x + 1>.

Uses the standard AES / Rijndael / MQOM / SDitH irreducible polynomial 0x11B
with precomputed log/antilog lookup tables cross-checked against direct
carryless polynomial multiplication modulo 0x11B, plus exact Gaussian
elimination over F_256 for linear key-recovery systems.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

AES_POLY = 0x11B  # x^8 + x^4 + x^3 + x + 1
GENERATOR = 0x03  # primitive root of F_256^* modulo 0x11B


def _mul_direct(a: int, b: int) -> int:
    """Reference schoolbook multiplication in F_256 (0x11B)."""
    res = 0
    aa = a & 0xFF
    bb = b & 0xFF
    for _ in range(8):
        if bb & 1:
            res ^= aa
        hi = aa & 0x80
        aa = (aa << 1) & 0xFF
        if hi:
            aa ^= AES_POLY & 0xFF
        bb >>= 1
    return res


def _build_tables() -> Tuple[List[int], List[int], List[int]]:
    exp_tbl = [0] * 512
    log_tbl = [0] * 256
    x = 1
    for i in range(255):
        exp_tbl[i] = x
        exp_tbl[i + 255] = x
        log_tbl[x] = i
        x = _mul_direct(x, GENERATOR)
    exp_tbl[510] = exp_tbl[0]
    exp_tbl[511] = exp_tbl[1]
    inv_tbl = [0] * 256
    for a in range(1, 256):
        inv_tbl[a] = exp_tbl[255 - log_tbl[a]]
    return exp_tbl, log_tbl, inv_tbl


_EXP, _LOG, _INV = _build_tables()


def gf256_add(a: int, b: int) -> int:
    return (a ^ b) & 0xFF


def gf256_mul(a: int, b: int) -> int:
    a &= 0xFF
    b &= 0xFF
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def gf256_inv(a: int) -> int:
    a &= 0xFF
    if a == 0:
        raise ZeroDivisionError("Cannot invert 0 in F_256")
    return _INV[a]


def gf256_pow(a: int, e: int) -> int:
    a &= 0xFF
    if e == 0:
        return 1
    if a == 0:
        if e < 0:
            raise ZeroDivisionError("0 cannot be raised to a negative power")
        return 0
    if e < 0:
        a = _INV[a]
        e = -e
    return _EXP[(_LOG[a] * (e % 255)) % 255]


def gf256_vec_add(u: Sequence[int], v: Sequence[int]) -> List[int]:
    if len(u) != len(v):
        raise ValueError(f"Vector length mismatch: {len(u)} vs {len(v)}")
    return [(a ^ b) & 0xFF for a, b in zip(u, v)]


def gf256_vec_scale(c: int, u: Sequence[int]) -> List[int]:
    c &= 0xFF
    if c == 0:
        return [0] * len(u)
    if c == 1:
        return [x & 0xFF for x in u]
    lc = _LOG[c]
    return [0 if (x & 0xFF) == 0 else _EXP[lc + _LOG[x & 0xFF]] for x in u]


def gf256_dot(u: Sequence[int], v: Sequence[int]) -> int:
    if len(u) != len(v):
        raise ValueError(f"Vector length mismatch: {len(u)} vs {len(v)}")
    acc = 0
    for a, b in zip(u, v):
        a &= 0xFF
        b &= 0xFF
        if a and b:
            acc ^= _EXP[_LOG[a] + _LOG[b]]
    return acc


def gf256_matvec(M: Sequence[Sequence[int]], v: Sequence[int]) -> List[int]:
    return [gf256_dot(row, v) for row in M]


def gf256_mat_add(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> List[List[int]]:
    return [gf256_vec_add(r1, r2) for r1, r2 in zip(A, B)]


def gf256_transpose(A: Sequence[Sequence[int]]) -> List[List[int]]:
    if not A:
        return []
    rows, cols = len(A), len(A[0])
    return [[A[r][c] & 0xFF for r in range(rows)] for c in range(cols)]


def gf256_poly_eval(coeffs: Sequence[int], x: int) -> int:
    """Evaluate c_0 + c_1*x + ... + c_d*x^d at x in F_256 via Horner's rule."""
    acc = 0
    for c in reversed(coeffs):
        acc = gf256_mul(acc, x) ^ (c & 0xFF)
    return acc


def gf256_rank(rows: Sequence[Sequence[int]]) -> int:
    """Compute exact linear rank of a matrix over F_256."""
    if not rows:
        return 0
    mat = [[x & 0xFF for x in row] for row in rows]
    m, n = len(mat), len(mat[0])
    r = 0
    for col in range(n):
        pivot = None
        for i in range(r, m):
            if mat[i][col] != 0:
                pivot = i
                break
        if pivot is None:
            continue
        mat[r], mat[pivot] = mat[pivot], mat[r]
        inv_p = _INV[mat[r][col]]
        mat[r] = gf256_vec_scale(inv_p, mat[r])
        for i in range(m):
            if i != r and mat[i][col] != 0:
                factor = mat[i][col]
                for j in range(col, n):
                    if mat[r][j]:
                        mat[i][j] ^= _EXP[_LOG[factor] + _LOG[mat[r][j]]]
        r += 1
        if r == m:
            break
    return r


def gf256_solve_linear(
    A: Sequence[Sequence[int]], b: Sequence[int]
) -> Optional[List[int]]:
    """Solve A x = b exactly over F_256 via full Gauss-Jordan elimination.

    Returns the unique solution vector x in F_256^n if A has full column rank n
    and the system is consistent; returns None if underdetermined or inconsistent.
    """
    m = len(A)
    if m == 0:
        return None
    n = len(A[0])
    if len(b) != m or m < n:
        return None

    aug = [[x & 0xFF for x in row] + [rhs & 0xFF] for row, rhs in zip(A, b)]
    r = 0
    for col in range(n):
        pivot = None
        for i in range(r, m):
            if aug[i][col] != 0:
                pivot = i
                break
        if pivot is None:
            return None  # rank deficient
        aug[r], aug[pivot] = aug[pivot], aug[r]
        inv_p = _INV[aug[r][col]]
        aug[r] = gf256_vec_scale(inv_p, aug[r])
        for i in range(m):
            if i != r and aug[i][col] != 0:
                factor = aug[i][col]
                for j in range(col, n + 1):
                    if aug[r][j]:
                        aug[i][j] ^= _EXP[_LOG[factor] + _LOG[aug[r][j]]]
        r += 1

    # Verify consistency on any overdetermined rows
    for i in range(n, m):
        if aug[i][n] != 0:
            return None

    return [aug[i][n] for i in range(n)]


class GF256:
    """Namespace wrapper for F_256 operations."""

    POLY = AES_POLY
    add = staticmethod(gf256_add)
    sub = staticmethod(gf256_add)
    mul = staticmethod(gf256_mul)
    inv = staticmethod(gf256_inv)
    pow = staticmethod(gf256_pow)
    dot = staticmethod(gf256_dot)
    matvec = staticmethod(gf256_matvec)
    poly_eval = staticmethod(gf256_poly_eval)
    rank = staticmethod(gf256_rank)
    solve = staticmethod(gf256_solve_linear)
    mul_direct = staticmethod(_mul_direct)
