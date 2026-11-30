"""Independent FIPS 180-4 step-reduced SHA-256 reference and differential verifier.

All constants (H0 and K[0..63]) are derived directly from the mathematical
definition in FIPS 180-4 (fractional parts of sqrt/cbrt of primes) using
exact integer root extraction.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Sequence

MASK32 = 0xFFFFFFFF


def _first_n_primes(n: int) -> list[int]:
    primes: list[int] = []
    cand = 2
    while len(primes) < n:
        if all(cand % p != 0 for p in primes):
            primes.append(cand)
        cand += 1
    return primes


def _frac_root_u32(val: int, degree: int) -> int:
    """Compute floor(frac(val^(1/degree)) * 2^32) exactly via integer roots."""
    # Multiply val by (2^32)^degree = 2^(32*degree), take integer root, mod 2^32
    scaled = val << (32 * degree)
    if degree == 2:
        root = math.isqrt(scaled)
    else:
        # Binary search for the floor of the integer root.
        lo, hi = 1, 1 << ((scaled.bit_length() + degree - 1) // degree + 1)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if mid**degree <= scaled:
                lo = mid
            else:
                hi = mid - 1
        root = lo
    return root & MASK32


STD_IV: tuple[int, ...] = tuple(_frac_root_u32(p, 2) for p in _first_n_primes(8))
K_CONSTANTS: tuple[int, ...] = tuple(_frac_root_u32(p, 3) for p in _first_n_primes(64))


def rotr32(x: int, n: int) -> int:
    x &= MASK32
    return ((x >> n) | (x << (32 - n))) & MASK32


def cap_sigma0(x: int) -> int:
    return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22)


def cap_sigma1(x: int) -> int:
    return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25)


def sigma0(x: int) -> int:
    return rotr32(x, 7) ^ rotr32(x, 18) ^ ((x & MASK32) >> 3)


def sigma1(x: int) -> int:
    return rotr32(x, 17) ^ rotr32(x, 19) ^ ((x & MASK32) >> 10)


def ch(x: int, y: int, z: int) -> int:
    return ((x & y) ^ ((~x & MASK32) & z)) & MASK32


def maj(x: int, y: int, z: int) -> int:
    return ((x & y) ^ (x & z) ^ (y & z)) & MASK32


def expand_message(block_words: Sequence[int], steps: int = 64) -> list[int]:
    """Expand 16 32-bit message words into `steps` expanded words W[0..steps-1]."""
    if len(block_words) != 16:
        raise ValueError(f"Expected 16 message words, got {len(block_words)}")
    if not (1 <= steps <= 64):
        raise ValueError(f"steps must be in 1..64, got {steps}")
    w = [x & MASK32 for x in block_words[: min(16, steps)]]
    for i in range(16, steps):
        wi = (sigma1(w[i - 2]) + w[i - 7] + sigma0(w[i - 15]) + w[i - 16]) & MASK32
        w.append(wi)
    return w


@dataclass
class StepTrace:
    """Full internal trace of step-reduced SHA-256 compression."""

    iv: tuple[int, ...]
    w: list[int]
    # A[i] for i in -4..steps-1 stored at index i+4 (A[-4]=d, A[-3]=c, A[-2]=b, A[-1]=a)
    # E[i] for i in -4..steps-1 stored at index i+4 (E[-4]=h, E[-3]=g, E[-2]=f, E[-1]=e)
    a_hist: list[int]
    e_hist: list[int]
    t1: list[int]
    t2: list[int]
    final_state: tuple[int, ...]
    digest: tuple[int, ...]


def compress_trace(
    block_words: Sequence[int],
    steps: int = 64,
    iv: Sequence[int] = STD_IV,
    feed_forward: bool = True,
) -> StepTrace:
    """Run step-reduced SHA-256 compression and record all intermediate state words."""
    if len(iv) != 8:
        raise ValueError(f"Expected 8 IV words, got {len(iv)}")
    iv_t = tuple(x & MASK32 for x in iv)
    w = expand_message(block_words, steps)
    a, b, c, d, e, f, g, h = iv_t

    # Mendel et al. indexing:
    # Before step 0: A[-1]=a, A[-2]=b, A[-3]=c, A[-4]=d
    #                E[-1]=e, E[-2]=f, E[-3]=g, E[-4]=h
    # After step i (0-indexed): A[i] is the new a, E[i] is the new e.
    a_hist = [d, c, b, a]
    e_hist = [h, g, f, e]
    t1_list: list[int] = []
    t2_list: list[int] = []

    for i in range(steps):
        t1 = (h + cap_sigma1(e) + ch(e, f, g) + K_CONSTANTS[i] + w[i]) & MASK32
        t2 = (cap_sigma0(a) + maj(a, b, c)) & MASK32
        h = g
        g = f
        f = e
        e = (d + t1) & MASK32
        d = c
        c = b
        b = a
        a = (t1 + t2) & MASK32
        a_hist.append(a)
        e_hist.append(e)
        t1_list.append(t1)
        t2_list.append(t2)

    final_state = (a, b, c, d, e, f, g, h)
    if feed_forward:
        digest = tuple((iv_t[j] + final_state[j]) & MASK32 for j in range(8))
    else:
        digest = final_state

    return StepTrace(
        iv=iv_t,
        w=w,
        a_hist=a_hist,
        e_hist=e_hist,
        t1=t1_list,
        t2=t2_list,
        final_state=final_state,
        digest=digest,
    )


def compress(
    block_words: Sequence[int],
    steps: int = 64,
    iv: Sequence[int] = STD_IV,
    feed_forward: bool = True,
) -> tuple[int, ...]:
    """Return the 8-word (256-bit) output of step-reduced SHA-256 compression."""
    return compress_trace(block_words, steps=steps, iv=iv, feed_forward=feed_forward).digest


def sha256_hash_bytes(data: bytes, steps: int = 64) -> bytes:
    """Full FIPS 180-4 padded SHA-256 (or step-reduced variant) over arbitrary bytes."""
    bit_len = len(data) * 8
    padded = bytearray(data)
    padded.append(0x80)
    while (len(padded) % 64) != 56:
        padded.append(0x00)
    padded.extend(struct.pack(">Q", bit_len))

    state = STD_IV
    for off in range(0, len(padded), 64):
        words = struct.unpack(">16I", padded[off : off + 64])
        state = compress(words, steps=steps, iv=state, feed_forward=True)
    return struct.pack(">8I", *state)


def signed_diff_str(x: int, xp: int) -> str:
    """Return 32-char generalized signed-bit difference string (MSB..LSB).

    Notation (De Canniere & Rechberger):
      '-' : bit equal (0->0 or 1->1)
      'u' : 1 -> 0
      'n' : 0 -> 1
    """
    chars: list[str] = []
    for bit in range(31, -1, -1):
        b0 = (x >> bit) & 1
        b1 = (xp >> bit) & 1
        if b0 == b1:
            chars.append("-")
        elif b0 == 0 and b1 == 1:
            chars.append("n")
        else:
            chars.append("u")
    return "".join(chars)


def mod_diff_signed(x: int, xp: int) -> int:
    """Signed modular difference (xp - x) mod 2^32 mapped into (-2^31, 2^31]."""
    d = (xp - x) & MASK32
    if d > 0x80000000:
        return d - (1 << 32)
    return d


def naf_weight(diff_u32: int) -> int:
    """Minimum Non-Adjacent Form (NAF) Hamming weight of a 32-bit modular difference."""
    d = diff_u32 & MASK32
    if d == 0:
        return 0
    # Consider both d and -(2^32 - d) since arithmetic is mod 2^32
    best = 32
    for val in (d, (1 << 32) - d):
        x = val
        w = 0
        while x > 0:
            if x & 1:
                z = 2 - (x & 3)
                x -= z
                w += 1
            x >>= 1
        if w < best:
            best = w
    return best


@dataclass
class CollisionVerification:
    steps: int
    valid: bool
    collision_type: str  # "standard", "semi-free-start", "free-start", "invalid"
    digest_0: tuple[int, ...]
    digest_1: tuple[int, ...]
    active_w_steps: list[int]
    active_a_steps: list[int]
    active_e_steps: list[int]
    total_xor_hw_w: int
    total_xor_hw_a: int
    total_xor_hw_e: int
    reason: str = ""


def verify_collision(
    m0: Sequence[int],
    m1: Sequence[int],
    steps: int,
    iv0: Sequence[int] = STD_IV,
    iv1: Sequence[int] | None = None,
    feed_forward: bool = True,
) -> CollisionVerification:
    """Independently verify a concrete step-reduced SHA-256 collision pair."""
    if iv1 is None:
        iv1 = iv0
    iv0_t = tuple(x & MASK32 for x in iv0)
    iv1_t = tuple(x & MASK32 for x in iv1)
    m0_t = tuple(x & MASK32 for x in m0)
    m1_t = tuple(x & MASK32 for x in m1)

    t0 = compress_trace(m0_t, steps=steps, iv=iv0_t, feed_forward=feed_forward)
    t1 = compress_trace(m1_t, steps=steps, iv=iv1_t, feed_forward=feed_forward)

    active_w = [i for i in range(steps) if t0.w[i] != t1.w[i]]
    active_a = [i - 4 for i in range(len(t0.a_hist)) if t0.a_hist[i] != t1.a_hist[i]]
    active_e = [i - 4 for i in range(len(t0.e_hist)) if t0.e_hist[i] != t1.e_hist[i]]

    hw_w = sum((t0.w[i] ^ t1.w[i]).bit_count() for i in range(steps))
    hw_a = sum((t0.a_hist[i] ^ t1.a_hist[i]).bit_count() for i in range(len(t0.a_hist)))
    hw_e = sum((t0.e_hist[i] ^ t1.e_hist[i]).bit_count() for i in range(len(t0.e_hist)))

    if iv0_t == iv1_t and m0_t == m1_t:
        return CollisionVerification(
            steps=steps,
            valid=False,
            collision_type="invalid",
            digest_0=t0.digest,
            digest_1=t1.digest,
            active_w_steps=active_w,
            active_a_steps=active_a,
            active_e_steps=active_e,
            total_xor_hw_w=hw_w,
            total_xor_hw_a=hw_a,
            total_xor_hw_e=hw_e,
            reason="Trivial identical inputs (IV and message blocks are identical).",
        )

    if t0.digest != t1.digest:
        return CollisionVerification(
            steps=steps,
            valid=False,
            collision_type="invalid",
            digest_0=t0.digest,
            digest_1=t1.digest,
            active_w_steps=active_w,
            active_a_steps=active_a,
            active_e_steps=active_e,
            total_xor_hw_w=hw_w,
            total_xor_hw_a=hw_a,
            total_xor_hw_e=hw_e,
            reason="Digests do not match.",
        )

    if iv0_t == iv1_t == STD_IV:
        ctype = "standard"
    elif iv0_t == iv1_t:
        ctype = "semi-free-start"
    else:
        ctype = "free-start"

    return CollisionVerification(
        steps=steps,
        valid=True,
        collision_type=ctype,
        digest_0=t0.digest,
        digest_1=t1.digest,
        active_w_steps=active_w,
        active_a_steps=active_a,
        active_e_steps=active_e,
        total_xor_hw_w=hw_w,
        total_xor_hw_a=hw_a,
        total_xor_hw_e=hw_e,
        reason="Verified colliding pair.",
    )


def format_diff_table(
    m0: Sequence[int],
    m1: Sequence[int],
    steps: int,
    iv0: Sequence[int] = STD_IV,
    iv1: Sequence[int] | None = None,
) -> str:
    """Format Mendel-style signed-bit differential characteristic table for a concrete pair."""
    if iv1 is None:
        iv1 = iv0
    t0 = compress_trace(m0, steps=steps, iv=iv0)
    t1 = compress_trace(m1, steps=steps, iv=iv1)
    lines = [
        f"{'i':>3} | {'dA (signed)':^32} | {'dE (signed)':^32} | {'dW (signed)':^32} | {'mod dW':>11}"
    ]
    lines.append("-" * 123)
    for idx in range(4):
        step = idx - 4
        da = signed_diff_str(t0.a_hist[idx], t1.a_hist[idx])
        de = signed_diff_str(t0.e_hist[idx], t1.e_hist[idx])
        lines.append(f"{step:>3} | {da} | {de} | {' ' * 32} |")
    for i in range(steps):
        da = signed_diff_str(t0.a_hist[i + 4], t1.a_hist[i + 4])
        de = signed_diff_str(t0.e_hist[i + 4], t1.e_hist[i + 4])
        dw = signed_diff_str(t0.w[i], t1.w[i])
        mdw = mod_diff_signed(t0.w[i], t1.w[i])
        mdw_s = f"{mdw:+d}" if mdw != 0 else "0"
        lines.append(f"{i:>3} | {da} | {de} | {dw} | {mdw_s:>11}")
    return "\n".join(lines)


def self_test_fips180_4() -> None:
    """Verify full 64-step implementation against hashlib.sha256 on NIST test vectors."""
    vectors = [
        b"",
        b"abc",
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
        b"a" * 1000,
    ]
    for msg in vectors:
        got = sha256_hash_bytes(msg, steps=64)
        exp = hashlib.sha256(msg).digest()
        if got != exp:
            raise ValueError(f"Mismatch on {msg[:20]!r}: {got.hex()} != {exp.hex()}")


if __name__ == "__main__":
    self_test_fips180_4()
    print("FIPS 180-4 64-step self-test PASSED against hashlib.sha256.")
