"""Exact prime-field elliptic curve arithmetic, Shamir secret sharing, and
Schnorr / ECDSA primitives for secp256k1, NIST P-256, and toy test curves.

All operations use exact Python arbitrary-precision integers with Jacobian
projective coordinates for fast CPU scalar multiplication and deterministic
domain-separated SHA-256 hashing.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Iterable, Optional, Sequence, Tuple


@dataclass(frozen=True)
class EllipticCurve:
    """Short Weierstrass curve y^2 = x^3 + a*x + b over F_p of prime order q."""

    name: str
    p: int
    a: int
    b: int
    gx: int
    gy: int
    q: int
    bit_length: int

    @property
    def G(self) -> Tuple[int, int]:
        return (self.gx, self.gy)

    def is_on_curve(self, P: Optional[Tuple[int, int]]) -> bool:
        if P is None:
            return True
        x, y = P
        if not (0 <= x < self.p and 0 <= y < self.p):
            return False
        return (y * y - (x * x * x + self.a * x + self.b)) % self.p == 0

    def neg(self, P: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        if P is None:
            return None
        return (P[0], (-P[1]) % self.p)

    def add(
        self,
        P: Optional[Tuple[int, int]],
        Q: Optional[Tuple[int, int]],
    ) -> Optional[Tuple[int, int]]:
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = P
        x2, y2 = Q
        p = self.p
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = ((3 * x1 * x1 + self.a) * pow((2 * y1) % p, -1, p)) % p
        else:
            lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
        x3 = (lam * lam - x1 - x2) % p
        y3 = (lam * (x1 - x3) - y1) % p
        return (x3, y3)

    def sub(
        self,
        P: Optional[Tuple[int, int]],
        Q: Optional[Tuple[int, int]],
    ) -> Optional[Tuple[int, int]]:
        return self.add(P, self.neg(Q))

    def _jac_double(self, X1: int, Y1: int, Z1: int) -> Tuple[int, int, int]:
        if Y1 == 0 or Z1 == 0:
            return (0, 1, 0)
        p = self.p
        Y1_sq = (Y1 * Y1) % p
        S = (4 * X1 * Y1_sq) % p
        if self.a == 0:
            M = (3 * X1 * X1) % p
        elif self.a == p - 3:
            Z1_sq = (Z1 * Z1) % p
            M = (3 * (X1 - Z1_sq) * (X1 + Z1_sq)) % p
        else:
            Z1_4 = pow(Z1, 4, p)
            M = (3 * X1 * X1 + self.a * Z1_4) % p
        X3 = (M * M - 2 * S) % p
        Y3 = (M * (S - X3) - 8 * Y1_sq * Y1_sq) % p
        Z3 = (2 * Y1 * Z1) % p
        return (X3, Y3, Z3)

    def _jac_add_affine(
        self, X1: int, Y1: int, Z1: int, x2: int, y2: int
    ) -> Tuple[int, int, int]:
        if Z1 == 0:
            return (x2, y2, 1)
        p = self.p
        Z1_sq = (Z1 * Z1) % p
        U2 = (x2 * Z1_sq) % p
        S2 = (y2 * Z1_sq * Z1) % p
        H = (U2 - X1) % p
        R = (S2 - Y1) % p
        if H == 0:
            if R == 0:
                return self._jac_double(X1, Y1, Z1)
            return (0, 1, 0)
        H_sq = (H * H) % p
        H_cu = (H_sq * H) % p
        U1_H_sq = (X1 * H_sq) % p
        X3 = (R * R - H_cu - 2 * U1_H_sq) % p
        Y3 = (R * (U1_H_sq - X3) - Y1 * H_cu) % p
        Z3 = (Z1 * H) % p
        return (X3, Y3, Z3)

    def _jac_to_affine(self, X: int, Y: int, Z: int) -> Optional[Tuple[int, int]]:
        if Z == 0:
            return None
        p = self.p
        z_inv = pow(Z, -1, p)
        z_inv2 = (z_inv * z_inv) % p
        z_inv3 = (z_inv2 * z_inv) % p
        return ((X * z_inv2) % p, (Y * z_inv3) % p)

    def mul(self, k: int, P: Optional[Tuple[int, int]] = None) -> Optional[Tuple[int, int]]:
        if P is None:
            P = self.G
        k = k % self.q
        if k == 0 or P is None:
            return None
        x2, y2 = P
        X, Y, Z = 0, 1, 0
        for bit in range(k.bit_length() - 1, -1, -1):
            if Z != 0:
                X, Y, Z = self._jac_double(X, Y, Z)
            if (k >> bit) & 1:
                X, Y, Z = self._jac_add_affine(X, Y, Z, x2, y2)
        return self._jac_to_affine(X, Y, Z)

    def sum_points(self, pts: Iterable[Optional[Tuple[int, int]]]) -> Optional[Tuple[int, int]]:
        acc: Optional[Tuple[int, int]] = None
        for pt in pts:
            acc = self.add(acc, pt)
        return acc

    def encode_point(self, P: Optional[Tuple[int, int]]) -> bytes:
        nbytes = (self.p.bit_length() + 7) // 8
        if P is None:
            return b"\x00" * (nbytes + 1)
        prefix = b"\x02" if (P[1] & 1) == 0 else b"\x03"
        return prefix + P[0].to_bytes(nbytes, "big")

    def hash_to_scalar(self, domain: bytes, *parts: bytes) -> int:
        h = hashlib.sha256()
        h.update(domain)
        h.update(len(parts).to_bytes(4, "big"))
        for part in parts:
            h.update(len(part).to_bytes(4, "big"))
            h.update(part)
        digest = h.digest()
        # Expand if needed for curves > 256 bits; for <=256 bits modular reduction has
        # negligible bias on secp256k1/P-256 (or use wide 512-bit reduction).
        h2 = hashlib.sha256(digest + b"\x01").digest()
        wide = int.from_bytes(digest + h2, "big")
        return wide % self.q

    # ------------------------------------------------------------------
    # Standard Schnorr & ECDSA primitives
    # ------------------------------------------------------------------

    def schnorr_challenge(
        self, R: Tuple[int, int], Y: Tuple[int, int], msg: bytes, domain: bytes = b"NIST-MPTS-SCHNORR-H2"
    ) -> int:
        return self.hash_to_scalar(domain, self.encode_point(R), self.encode_point(Y), msg)

    def schnorr_verify(
        self,
        Y: Tuple[int, int],
        msg: bytes,
        R: Tuple[int, int],
        z: int,
        domain: bytes = b"NIST-MPTS-SCHNORR-H2",
    ) -> bool:
        if R is None or not self.is_on_curve(R) or not self.is_on_curve(Y):
            return False
        if not (0 <= z < self.q):
            return False
        c = self.schnorr_challenge(R, Y, msg, domain=domain)
        lhs = self.mul(z)
        rhs = self.add(R, self.mul(c, Y))
        return lhs == rhs

    def ecdsa_sign(self, d: int, msg_hash: int, k: int) -> Tuple[int, int]:
        k = k % self.q
        if k == 0:
            raise ValueError("ECDSA nonce k must be nonzero mod q")
        R = self.mul(k)
        assert R is not None
        r = R[0] % self.q
        if r == 0:
            raise ValueError("ECDSA r == 0 mod q")
        s = (pow(k, -1, self.q) * (msg_hash + r * d)) % self.q
        if s == 0:
            raise ValueError("ECDSA s == 0 mod q")
        return (r, s)

    def ecdsa_verify(self, Q: Tuple[int, int], msg_hash: int, sig: Tuple[int, int]) -> bool:
        r, s = sig
        if not (1 <= r < self.q and 1 <= s < self.q):
            return False
        if Q is None or not self.is_on_curve(Q):
            return False
        w = pow(s, -1, self.q)
        u1 = (msg_hash * w) % self.q
        u2 = (r * w) % self.q
        P = self.add(self.mul(u1), self.mul(u2, Q))
        if P is None:
            return False
        return (P[0] % self.q) == r


# =============================================================================
# Standard Curves: secp256k1 & NIST P-256 (secp256r1)
# =============================================================================

SECP256K1 = EllipticCurve(
    name="secp256k1",
    p=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F,
    a=0,
    b=7,
    gx=0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    gy=0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
    q=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141,
    bit_length=256,
)

P256 = EllipticCurve(
    name="P-256",
    p=0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF,
    a=0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFC,
    b=0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B,
    gx=0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    gy=0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
    q=0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
    bit_length=256,
)


# =============================================================================
# Shamir Secret Sharing over F_q
# =============================================================================

def shamir_split(
    secret: int,
    t: int,
    n: int,
    q: int,
    rng: Optional[random.Random] = None,
) -> dict[int, int]:
    """Split `secret` into n Shamir shares with threshold t over F_q (IDs 1..n)."""
    if not (1 <= t <= n):
        raise ValueError(f"Invalid threshold parameters t={t}, n={n}")
    r = rng if rng is not None else random.Random(0)
    coeffs = [secret % q] + [r.randrange(1, q) for _ in range(t - 1)]
    shares: dict[int, int] = {}
    for i in range(1, n + 1):
        val = 0
        x_pow = 1
        for c in coeffs:
            val = (val + c * x_pow) % q
            x_pow = (x_pow * i) % q
        shares[i] = val
    return shares


def lagrange_coeff(i: int, S: Sequence[int], q: int) -> int:
    """Lagrange basis polynomial evaluated at 0 for participant i in signing set S."""
    if i not in S:
        raise ValueError(f"Participant {i} not in signing set {S}")
    num = 1
    den = 1
    for j in S:
        if j == i:
            continue
        num = (num * j) % q
        den = (den * (j - i)) % q
    return (num * pow(den, -1, q)) % q


def shamir_reconstruct(shares: dict[int, int], S: Sequence[int], q: int) -> int:
    """Reconstruct secret at x=0 from participant subset S."""
    total = 0
    for i in S:
        total = (total + lagrange_coeff(i, S, q) * shares[i]) % q
    return total % q
