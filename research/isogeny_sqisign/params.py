"""SQIsign Round 2 (v2.0) and Round 3 (v3.0) prime parameter sets and NIST targets.

References:
- NISTIR 8610 (May 2026): Status Report on Round 2 Additional Signatures
- Wesolowski (ePrint 2026/1486): The supersingular isogeny problem in time and memory p^(1/3+o(1))
- SQIsign v3.0 (Sept 2026): Updated primes p324_3, p500_27, p664_17
- Mamah (ePrint 2026/1821): Complexity Analysis and Security Implications of the New Isogeny-Path Algorithm
- Corte-Real Santos (ePrint 2026/2808): Improved dim-2 isogeny problem with precomputation
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class NISTTarget:
    """NIST PQC security category benchmarks (AES-128/192/256 equivalents)."""

    level: str
    classical_bits: int          # Nominal lambda (128, 192, 256)
    aes_classical_gates_log2: float  # NIST AES classical gate benchmark (~143, 207, 272)
    aes_quantum_gates_maxdepth64_log2: float  # NIST AES quantum gates under MAXDEPTH=2^64 (~157, 221, 285)
    aes_quantum_gates_unbounded_log2: float   # Unbounded-depth Grover AES (~81, 113, 145)


# Standard NIST PQC gate benchmarks (Jaques et al. / NIST Round 2-3 evaluation guidelines):
# Classical AES-128/192/256 key search: ~2^143, 2^207, 2^272 classical gates.
# Quantum Grover AES under MAXDEPTH = 2^64 (Jaques et al. EUROCRYPT 2020 / NISTIR):
# ~2^157, 2^221, 2^285 total quantum gates (T+Clifford / G-cost).
NIST_TARGETS: Dict[str, NISTTarget] = {
    "I": NISTTarget(
        level="I",
        classical_bits=128,
        aes_classical_gates_log2=143.0,
        aes_quantum_gates_maxdepth64_log2=157.0,
        aes_quantum_gates_unbounded_log2=81.0,
    ),
    "III": NISTTarget(
        level="III",
        classical_bits=192,
        aes_classical_gates_log2=207.0,
        aes_quantum_gates_maxdepth64_log2=221.0,
        aes_quantum_gates_unbounded_log2=113.0,
    ),
    "V": NISTTarget(
        level="V",
        classical_bits=256,
        aes_classical_gates_log2=272.0,
        aes_quantum_gates_maxdepth64_log2=285.0,
        aes_quantum_gates_unbounded_log2=145.0,
    ),
}


@dataclass(frozen=True)
class SQIsignParamSet:
    """Exact SQIsign prime parameter set p = cofactor * 2^exponent - 1."""

    key: str
    display_name: str
    version: str          # "Round 2 (v2.0)" or "Round 3 (v3.0)"
    nist_level: str       # "I", "III", "V"
    cofactor: int
    exponent: int

    @property
    def p(self) -> int:
        return self.cofactor * (1 << self.exponent) - 1

    @property
    def log2_p(self) -> float:
        # Exact for huge p: log2(c * 2^f - 1) = f + log2(c) - 1/(c*2^f*ln2)
        return self.exponent + math.log2(self.cofactor)

    @property
    def ln_p(self) -> float:
        return self.log2_p * math.log(2.0)

    @property
    def bit_length(self) -> int:
        return self.p.bit_length()

    @property
    def nist_target(self) -> NISTTarget:
        return NIST_TARGETS[self.nist_level]

    @property
    def field_mul_gates_log2(self) -> float:
        """Estimated classical bit-gate cost of one F_{p^2} multiplication.

        Uses schoolbook/Karatsuba crossover estimate:
        3 F_p multiplications per F_{p^2} mul (Karatsuba over F_p[i]);
        each F_p mul of b-bit integers costs ~ 3 * b^1.585 (Karatsuba) or
        ~ 2 * b^2 / log2(b) bit gates. Using standard conservative cryptanalytic
        model: ~ 3 * (b^1.585 * 2.5) ~ 7.5 * b^1.585 gates for F_{p^2} mul.
        We also expose b-bit arithmetic sensitivity in complexity.py.
        """
        b = self.log2_p
        # 3 F_p muls (Karatsuba in F_{p^2}) * ~2.5 * b^log2(3) gates per F_p mul
        gates = 3.0 * 2.5 * (b ** math.log2(3.0))
        return math.log2(gates)


SQISIGN_PARAMS: Tuple[SQIsignParamSet, ...] = (
    SQIsignParamSet(
        key="r2_lvl1_p5248",
        display_name="p5248 (R2 L1)",
        version="Round 2 (v2.0)",
        nist_level="I",
        cofactor=5,
        exponent=248,
    ),
    SQIsignParamSet(
        key="r2_lvl3_p65376",
        display_name="p65376 (R2 L3)",
        version="Round 2 (v2.0)",
        nist_level="III",
        cofactor=65,
        exponent=376,
    ),
    SQIsignParamSet(
        key="r2_lvl5_p27500",
        display_name="p27500 (R2 L5)",
        version="Round 2 (v2.0)",
        nist_level="V",
        cofactor=27,
        exponent=500,
    ),
    SQIsignParamSet(
        key="v3_lvl1_p324_3",
        display_name="p324_3 (v3.0 L1)",
        version="Round 3 (v3.0)",
        nist_level="I",
        cofactor=3,
        exponent=324,
    ),
    SQIsignParamSet(
        key="v3_lvl3_p500_27",
        display_name="p500_27 (v3.0 L3)",
        version="Round 3 (v3.0)",
        nist_level="III",
        cofactor=27,
        exponent=500,
    ),
    SQIsignParamSet(
        key="v3_lvl5_p664_17",
        display_name="p664_17 (v3.0 L5)",
        version="Round 3 (v3.0)",
        nist_level="V",
        cofactor=17,
        exponent=664,
    ),
)

SQISIGN_PARAM_MAP: Dict[str, SQIsignParamSet] = {p.key: p for p in SQISIGN_PARAMS}
