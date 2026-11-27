"""Core number-theory primitives, verification, and semiprime generators."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class FactorResult:
    """Standardized output record for all factoring algorithms."""

    n: int
    factors: dict[int, int] | None
    elapsed_s: float
    solved: bool
    timed_out: bool
    algorithm: str
    stats: dict[str, Any] = field(default_factory=dict)


def sieve_primes(limit: int) -> list[int]:
    """Return all primes <= limit using a NumPy Sieve of Eratosthenes."""
    if limit < 2:
        return []
    if limit == 2:
        return [2]
    is_prime = np.ones((limit + 1) // 2, dtype=bool)
    is_prime[0] = False  # 1 is not prime
    root = math.isqrt(limit)
    for p in range(3, root + 1, 2):
        if is_prime[p >> 1]:
            is_prime[(p * p) >> 1 :: p] = False
    odds = (np.flatnonzero(is_prime) * 2 + 1).tolist()
    return [2] + odds


_SMALL_PRIMES: list[int] = sieve_primes(1000)
_SMALL_PRIME_SET: set[int] = set(_SMALL_PRIMES)
_SMALL_PRIMES_PROD: int = math.prod(_SMALL_PRIMES)

# Deterministic bases up to 2^81+ (Sorenson & Webster 2015), plus extra strong bases
_MR_BASE_SMALL: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
_MR_BASE_LARGE: tuple[int, ...] = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
    43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
)


def is_probable_prime(n: int) -> bool:
    """Fast trial division (<1000) + deterministic/strong Miller-Rabin primality test."""
    if n < 2:
        return False
    if n < 1000:
        return n in _SMALL_PRIME_SET
    if math.gcd(n, _SMALL_PRIMES_PROD) != 1:
        return False

    # Trial division up to 1000 proves primality for all n < 1,000,000
    if n < 1_000_000:
        return True

    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s

    bases = _MR_BASE_SMALL if n.bit_length() <= 81 else _MR_BASE_LARGE
    n_minus_1 = n - 1
    for a in bases:
        if a >= n:
            break
        x = pow(a, d, n)
        if x == 1 or x == n_minus_1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n_minus_1:
                break
        else:
            return False
    return True


def legendre_symbol(a: int, p: int) -> int:
    """Compute the Legendre symbol (a / p) in {-1, 0, 1} for prime p."""
    if p == 2:
        return a & 1
    a_mod = a % p
    if a_mod == 0:
        return 0
    r = pow(a_mod, (p - 1) >> 1, p)
    return -1 if r == p - 1 else r


def tonelli_shanks(n: int, p: int) -> int:
    """Return r in [0, p) such that (r * r) % p == n % p for prime p."""
    n %= p
    if p == 2 or n == 0:
        return n

    mod4 = p & 3
    if mod4 == 3:
        r = pow(n, (p + 1) >> 2, p)
        if (r * r) % p != n:
            raise ValueError(f"{n} is not a quadratic residue mod {p}")
        return r

    if (p & 7) == 5:
        v = pow((n << 1) % p, (p - 5) >> 3, p)
        i = (2 * n * v * v) % p
        r = (n * v * (i - 1)) % p
        if (r * r) % p != n:
            raise ValueError(f"{n} is not a quadratic residue mod {p}")
        return r

    if legendre_symbol(n, p) != 1:
        raise ValueError(f"{n} is not a quadratic residue mod {p}")

    # Factor p - 1 = q * 2^s with q odd
    q = p - 1
    s = (q & -q).bit_length() - 1
    q >>= s

    z = 2
    while legendre_symbol(z, p) != -1:
        z += 1

    m = s
    c = pow(z, q, p)
    t = pow(n, q, p)
    r = pow(n, (q + 1) >> 1, p)

    while t != 1:
        i = 1
        t2i = (t * t) % p
        while t2i != 1:
            t2i = (t2i * t2i) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p

    return r


def _integer_kth_root(n: int, k: int) -> int:
    """Return floor(n ** (1 / k)) for integer n >= 0 and k >= 1."""
    if k == 1 or n <= 1:
        return n
    if k == 2:
        return math.isqrt(n)
    # Initial upper bound via bit length
    hi = 1 << ((n.bit_length() + k - 1) // k)
    lo = 1 << ((n.bit_length() - 1) // k)
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if pow(mid, k) <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def exact_perfect_power(n: int) -> tuple[int, int] | None:
    """If n == base ** exp for exp >= 2, return (base, exp) with maximal exp; else None."""
    if n < 4:
        return None
    cur = n
    total_exp = 1
    while True:
        max_k = cur.bit_length()
        found = False
        for k in sieve_primes(max_k):
            if (1 << k) > cur:
                break
            root = _integer_kth_root(cur, k)
            if pow(root, k) == cur:
                cur = root
                total_exp *= k
                found = True
                break
        if not found:
            break
    if total_exp > 1:
        return cur, total_exp
    return None


def verify_factorization(n: int, factors: dict[int, int] | None) -> bool:
    """Verify that factors is a valid prime factorization of n."""
    if n < 2 or not isinstance(factors, dict) or not factors:
        return False
    prod = 1
    for p, exp in factors.items():
        if not isinstance(p, int) or not isinstance(exp, int):
            return False
        if p < 2 or exp < 1 or not is_probable_prime(p):
            return False
        prod *= pow(p, exp)
    return prod == n


def random_prime(bits: int, rng: random.Random) -> int:
    """Sample a random prime of exact bit length `bits`."""
    if bits < 2:
        raise ValueError("bits must be >= 2")
    if bits == 2:
        return rng.choice((2, 3))
    top_mask = 1 << (bits - 1)
    while True:
        cand = rng.getrandbits(bits) | top_mask | 1
        if is_probable_prime(cand):
            return cand


def generate_balanced_semiprime(bits: int, rng: random.Random) -> tuple[int, int, int]:
    """Generate distinct primes p, q with p*q of exact bit length `bits`.

    Returns (N, min(p, q), max(p, q)).
    """
    if bits < 8:
        raise ValueError("bits must be >= 8")
    b1 = bits // 2
    b2 = bits - b1
    while True:
        p = random_prime(b1, rng)
        q = random_prime(b2, rng)
        if p == q:
            continue
        n = p * q
        if n.bit_length() == bits:
            return (n, p, q) if p < q else (n, q, p)


def generate_structured_cases(seed: int) -> list[dict[str, Any]]:
    """Generate separate diagnostic structured semiprime cases (never mixed with balanced)."""
    rng = random.Random(seed)
    cases: list[dict[str, Any]] = []

    # 1. Unbalanced: 112-bit N with 28, 32, 36-bit small prime factor
    for idx, small_bits in enumerate((28, 32, 36)):
        large_bits = 112 - small_bits
        while True:
            p = random_prime(small_bits, rng)
            q = random_prime(large_bits, rng)
            n = p * q
            if p != q and n.bit_length() == 112:
                cases.append({
                    "category": "unbalanced",
                    "label": f"unbal_{small_bits}_in_112_{idx}",
                    "bits": 112,
                    "n": n,
                    "p": min(p, q),
                    "q": max(p, q),
                })
                break

    # 2. Close primes: 112-bit and 128-bit N with |p - q| ~ 2^(bits // 4)
    for bits in (112, 128):
        half = bits // 2
        gap_target = 1 << (bits // 4)
        base = rng.getrandbits(half) | (1 << (half - 1)) | 1
        while not is_probable_prime(base):
            base += 2
        p = base
        q = base + (gap_target | 1)
        if q % 2 == 0:
            q += 1
        while not is_probable_prime(q):
            q += 2
        n = p * q
        cases.append({
            "category": "close_primes",
            "label": f"close_{bits}",
            "bits": n.bit_length(),
            "n": n,
            "p": p,
            "q": q,
        })

    # 3. Smooth (p - 1): p - 1 is 5000-smooth inside a ~112-bit semiprime
    smooth_pool = sieve_primes(5000)
    for idx in range(2):
        while True:
            val = 2
            while val.bit_length() < 52:
                val *= rng.choice(smooth_pool[:200])
            p = val + 1
            if 52 <= p.bit_length() <= 58 and is_probable_prime(p):
                q_bits = 112 - p.bit_length()
                q = random_prime(q_bits, rng)
                n = p * q
                if p != q and n.bit_length() == 112:
                    cases.append({
                        "category": "smooth_pm1",
                        "label": f"smooth_pm1_{idx}",
                        "bits": 112,
                        "n": n,
                        "p": min(p, q),
                        "q": max(p, q),
                    })
                    break

    return cases


def _merge_stats(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Accumulate numeric counters and keep non-numeric metadata from stage stats."""
    for k, v in src.items():
        if isinstance(v, bool):
            dst[k] = v
        elif isinstance(v, (int, float)):
            dst[k] = dst.get(k, 0) + v
        else:
            dst[k] = v


def factor_complete(
    n: int,
    split_fn: Callable[[int, float], tuple[int | dict[int, int] | None, dict[str, Any], bool]],
    timeout_s: float = 30.0,
    algorithm: str = "unknown",
) -> FactorResult:
    """Completely factor n into primes by stripping small primes/powers then calling split_fn."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    if n < 2:
        raise ValueError("n must be >= 2")

    factors: dict[int, int] = {}
    stats: dict[str, Any] = {}
    rem = n

    # Fast small-prime stripping up to 1000
    if math.gcd(rem, _SMALL_PRIMES_PROD) != 1:
        for p in _SMALL_PRIMES:
            if p * p > rem:
                break
            if rem % p == 0:
                cnt = 0
                while rem % p == 0:
                    rem //= p
                    cnt += 1
                factors[p] = factors.get(p, 0) + cnt

    stack: list[tuple[int, int]] = [(rem, 1)] if rem > 1 else []
    timed_out = False

    while stack:
        m, mult = stack.pop()
        if m <= 1:
            continue
        if is_probable_prime(m):
            factors[m] = factors.get(m, 0) + mult
            continue
        pp = exact_perfect_power(m)
        if pp is not None:
            base, exp = pp
            stack.append((base, mult * exp))
            continue

        rem_timeout = deadline - time.perf_counter()
        if rem_timeout <= 0:
            timed_out = True
            break

        split_val, sub_stats, sub_timed_out = split_fn(m, rem_timeout)
        _merge_stats(stats, sub_stats)

        if isinstance(split_val, dict):
            if verify_factorization(m, split_val):
                for p, exp in split_val.items():
                    factors[p] = factors.get(p, 0) + mult * exp
                continue
            # Partial or invalid dict fallback: ignore if incomplete
            timed_out = timed_out or sub_timed_out
            break
        elif isinstance(split_val, int) and 1 < split_val < m and m % split_val == 0:
            other = m // split_val
            stack.append((split_val, mult))
            stack.append((other, mult))
        else:
            timed_out = timed_out or sub_timed_out
            break

    elapsed = time.perf_counter() - t0
    if stack or timed_out:
        return FactorResult(
            n=n,
            factors=None,
            elapsed_s=elapsed,
            solved=False,
            timed_out=timed_out,
            algorithm=algorithm,
            stats=stats,
        )

    ok = verify_factorization(n, factors)
    return FactorResult(
        n=n,
        factors=factors if ok else None,
        elapsed_s=elapsed,
        solved=ok,
        timed_out=False,
        algorithm=algorithm,
        stats=stats,
    )
