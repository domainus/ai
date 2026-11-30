"""Physical / Side-Channel / Fault Cryptanalysis of NIST PQC Standards
(ML-KEM Keyber SIFA, Asiacrypt 2026 Soft-Analytic BP-PCO, ML-DSA Hedged-vs-Det DFA,
FN-DSA Gaussian Sampler Leakage) and NIST Round 3 QR-UOV Cryptanalysis.
"""

from .mlkem_keyber_sifa import (
    MLKEM_PARAMS,
    run_keyber_toy_recovery_suite,
    analyze_full_fips203_keyber,
)
from .mlkem_bp_pco import (
    run_bp_pco_benchmark,
)
from .qruov_cryptanalysis import (
    QRUOV_ROUND3_PARAMS,
    NIST_ROUND3_SIGNATURE_CENSUS,
    evaluate_all_qruov_params,
    run_toy_qruov_recovery_suite,
    demonstrate_char2_structural_collapse,
)
from .mldsa_fndsa_fragility import (
    MLDSA_PARAMS,
    FNDSA_PARAMS,
    run_mldsa_dfa_audit,
    run_fndsa_sampler_leakage_audit,
)
from .symbolic_proofs import run_all_symbolic_proofs

__all__ = [
    "MLKEM_PARAMS",
    "run_keyber_toy_recovery_suite",
    "analyze_full_fips203_keyber",
    "run_bp_pco_benchmark",
    "QRUOV_ROUND3_PARAMS",
    "NIST_ROUND3_SIGNATURE_CENSUS",
    "evaluate_all_qruov_params",
    "run_toy_qruov_recovery_suite",
    "demonstrate_char2_structural_collapse",
    "MLDSA_PARAMS",
    "FNDSA_PARAMS",
    "run_mldsa_dfa_audit",
    "run_fndsa_sampler_leakage_audit",
    "run_all_symbolic_proofs",
]
