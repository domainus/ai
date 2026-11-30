"""Verifiable SOTA Cryptanalysis of NISTIR 8552 Cryptographic Accordions,
Key-Committing Attacks (ePrint 2026/2811 vs CACH), NIST Rijndael-256 (SoK 2026/1035),
RFC 10032 AEGIS-128L/256, and Q1 vs Q2 Quantum Simon Attacks (ePrint 2026/1001).
"""

from research.symmetric_accordions.security_margins import (
    evaluate_all_security_margins,
)
from research.symmetric_accordions.key_commitment_lab import (
    run_all_key_commitment_experiments,
)
from research.symmetric_accordions.rijndael256_audit import (
    run_rijndael256_audit,
)
from research.symmetric_accordions.quantum_simon_sim import (
    run_all_quantum_simon_experiments,
)
from research.symmetric_accordions.adversarial_audit import (
    run_full_adversarial_audit,
)

__all__ = [
    "evaluate_all_security_margins",
    "run_all_key_commitment_experiments",
    "run_rijndael256_audit",
    "run_all_quantum_simon_experiments",
    "run_full_adversarial_audit",
]
