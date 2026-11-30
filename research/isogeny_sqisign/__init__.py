"""Post-Wesolowski (ePrint 2026/1486) cryptanalysis of SQIsign Round 2 & v3.0."""

from .params import SQISIGN_PARAMS, SQIsignParamSet, NIST_TARGETS
from .smoothness import (
    dickman_rho,
    log_dickman_rho,
    ht_psi_smooth,
    ht_isogeny_tree_size,
    ht_sqrt_smooth_sum,
    exact_dp_smooth_counts,
)

__all__ = [
    "SQISIGN_PARAMS",
    "SQIsignParamSet",
    "NIST_TARGETS",
    "dickman_rho",
    "log_dickman_rho",
    "ht_psi_smooth",
    "ht_isogeny_tree_size",
    "ht_sqrt_smooth_sum",
    "exact_dp_smooth_counts",
]
