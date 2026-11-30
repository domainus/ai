"""NIST Additional Signatures Round 3 MPCitH / VOLEitH Cryptanalysis Suite.

Covers exact Round 3 parameter catalogs, Classical & QROM (MAXDEPTH=2^64)
Kales-Zaverucha multi-pass forgery complexities, AES-based `-cipherpow` vs
Keccak grinding trade-offs (ePrint 2026/1625), multi-user (U=2^30)
correlated-GGM security degradation (ePrint 2026/615), and live synthetic
F_256 PIOP single-bit fault key-recovery attacks & countermeasures
(ePrint 2026/3064, ePrint 2026/3019).
"""

from .params import (
    FAEST_V3_PARAMS,
    MQOM_V21_PARAMS,
    MQOM_V3_PARAMS,
    SDITH_V3_PARAMS,
    SDITH_V3_TCITH_PARAMS,
    FAESTv3Params,
    MQOMParams,
    SDitHv3Params,
    all_round3_instances,
)
from .gf256 import (
    GF256,
    gf256_add,
    gf256_inv,
    gf256_mul,
    gf256_pow,
    gf256_solve_linear,
)

__all__ = [
    "FAEST_V3_PARAMS",
    "SDITH_V3_PARAMS",
    "SDITH_V3_TCITH_PARAMS",
    "MQOM_V3_PARAMS",
    "MQOM_V21_PARAMS",
    "FAESTv3Params",
    "SDitHv3Params",
    "MQOMParams",
    "all_round3_instances",
    "GF256",
    "gf256_add",
    "gf256_mul",
    "gf256_inv",
    "gf256_pow",
    "gf256_solve_linear",
]
