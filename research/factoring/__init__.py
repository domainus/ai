"""Integer factorization research lab: baselines, APEX-SIQS, and benchmarks."""

from research.factoring.math_utils import (
    FactorResult,
    exact_perfect_power,
    factor_complete,
    generate_balanced_semiprime,
    generate_structured_cases,
    is_probable_prime,
    legendre_symbol,
    sieve_primes,
    tonelli_shanks,
    verify_factorization,
)

__all__ = [
    "FactorResult",
    "exact_perfect_power",
    "factor_complete",
    "generate_balanced_semiprime",
    "generate_structured_cases",
    "is_probable_prime",
    "legendre_symbol",
    "sieve_primes",
    "tonelli_shanks",
    "verify_factorization",
]
