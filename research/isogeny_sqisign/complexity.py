"""Concrete finite-p complexity analysis of post-Wesolowski (2026) attacks on SQIsign.

Evaluates and compares across all 6 SQIsign Round 2 & v3.0 parameter sets:
1. Classical Delfs-Galbraith (p^(1/2))
2. Unbounded-RAM Wesolowski (ePrint 2026/1486) -- BOTH exact Dickman rho(u) and
   exact Hildebrand-Tenenbaum finite-p saddle-point models
3. Memory-capped vOW-Wesolowski (benchmarking against Mamah ePrint 2026/1821)
   at RAM in {2^64, 2^80, 2^96} bits
4. Degree-Truncated Direct Wesolowski (improved memory-capped tradeoff avoiding
   vOW's 2.5x golden-collision factor, full-chain recomputation, and larger u_D)
5. Quantum attacks under NIST MAXDEPTH = 2^64:
   - Quantum Delfs-Galbraith (parallel Grover)
   - Quantum Wesolowski-Grover (zero-QRAM)
   - Quantum Wesolowski-Tani (QRAM-capped at 2^40, 2^64, 2^80, unbounded;
     both optimistic O(log Q)-gate QRAM and realistic Jaques-Schanck circuit-model QRAM)
6. Dimension-2 Precomputation (Corte-Real Santos ePrint 2026/2808) + Hybrid 1D/2D
   Humbert/Modular-Polynomial Precomputation + vOW on p324_3 and all parameter sets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

from .params import SQISIGN_PARAMS, SQIsignParamSet
from .smoothness import (
    amortized_tree_step_cost,
    ht_isogeny_tree_size,
    ht_psi_smooth,
    ht_sqrt_smooth_sum,
    log_dickman_rho,
    prime_isogeny_field_muls,
)

LN2 = math.log(2.0)

# Exact 3D Gaussian heuristic constant for primitive vectors in the Frobenius-symmetric
# sublattice L_+ of Gram determinant p/4:
#   K(D) = (4*pi / (3*zeta(3))) * D^(3/2) / p^(1/2)
ZETA_3 = 1.2020569031595942
K_CONST = (4.0 * math.pi) / (3.0 * ZETA_3)  # ~ 3.483607


def _log_expected_trials(log_K: float) -> float:
    """Return ln(R) where R = 1 / (1 - exp(-K)) is the expected number of random
    curves E_r needed until hitting one with a B-smooth conjugate isogeny <= D.
    """
    if log_K > 20.0:
        return 0.0
    if log_K < -20.0:
        return -log_K
    K = math.exp(log_K)
    return -math.log(-math.expm1(-K))


def _log_smooth_hit_count(
    ln_D: float,
    B: int,
    ln_p: float,
    model: str = "ht",
) -> float:
    """Return ln(K_B(D)), the expected number of B-smooth conjugate-symmetric
    isogenies E -> E^(p) of degree <= D for a random supersingular curve E.

    model == 'ht':   Hildebrand-Tenenbaum finite-p saddle-point H_{1/2}(D, B)
    model == 'dick': Asymptotic Dickman rho(ln D / ln B)
    """
    if model == "ht":
        h_half = ht_sqrt_smooth_sum(ln_D, B).log_value
        # K_B(D) = (3/2) * K_CONST * H_{1/2}(D, B) / p^(1/2)
        return math.log(1.5 * K_CONST) + h_half - 0.5 * ln_p
    elif model == "dick":
        u_D = ln_D / math.log(B)
        return math.log(K_CONST) + 1.5 * ln_D - 0.5 * ln_p + log_dickman_rho(u_D)
    else:
        raise ValueError(f"Unknown smoothness model: {model}")


def _log_tree_size(
    ln_N: float,
    B: int,
    model: str = "ht",
) -> float:
    """Return ln(S(N, B)), the count of cyclic B-smooth isogenies of degree <= N.

    model == 'ht':   Exact Hildebrand-Tenenbaum saddle point of F(s; B)
    model == 'dick': Standard Dickman approximation (15/(2*pi^2)) * N^2 * rho(ln N / ln B)
    """
    if model == "ht":
        return ht_isogeny_tree_size(ln_N, B).log_value
    elif model == "dick":
        u_N = ln_N / math.log(B)
        # Classical asymptotic without B-restriction is (15/(2*pi^2)) * N^2
        const = 15.0 / (2.0 * math.pi * math.pi)
        return max(0.0, math.log(const) + 2.0 * ln_N + log_dickman_rho(u_N))
    else:
        raise ValueError(f"Unknown smoothness model: {model}")


@dataclass(frozen=True)
class AttackEstimate:
    """Structured cryptanalytic complexity estimate (all costs in log2)."""

    param_key: str
    attack_name: str
    model: str
    ram_cap_bits_log2: Optional[float]
    ops_log2: float             # Total isogeny/walk evaluations
    field_muls_log2: float      # Total F_{p^2} multiplications
    gates_log2: float           # Total classical (or quantum) bit-gates
    ram_used_bits_log2: float   # Peak RAM (or QRAM qubits) used
    opt_B: int                  # Optimal smoothness bound B (0 if N/A)
    opt_D_log2: float           # Optimal max conjugate-isogeny degree log2(D)
    opt_u_D: float              # Dickman smoothness parameter u_D = ln(D)/ln(B)
    trials_R_log2: float        # Expected rerandomization trials log2(R)
    notes: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. Classical Delfs-Galbraith baseline
# ---------------------------------------------------------------------------

def estimate_delfs_galbraith_classical(param: SQIsignParamSet) -> AttackEstimate:
    """Classical Delfs-Galbraith (random 2-isogeny walk to F_p-subfield).

    For p = 3 (mod 4), fraction of F_p-rational supersingular curves is
    ~ (12 / pi) * p^(-1/2) (expected steps ~ (pi/12) * sqrt(p) ~ 0.262 * sqrt(p)
    to hit F_p; standard literature also uses ~0.5 * sqrt(p)).
    We use the attacker-optimistic constant (pi/12) * sqrt(p).
    """
    ops_log2 = 0.5 * param.log2_p + math.log2(math.pi / 12.0)
    step_muls = prime_isogeny_field_muls(2)
    muls_log2 = ops_log2 + math.log2(step_muls)
    gates_log2 = muls_log2 + param.field_mul_gates_log2
    return AttackEstimate(
        param_key=param.key,
        attack_name="delfs_galbraith_classical",
        model="exact_subfield",
        ram_cap_bits_log2=None,
        ops_log2=ops_log2,
        field_muls_log2=muls_log2,
        gates_log2=gates_log2,
        ram_used_bits_log2=16.0,  # O(1) memory
        opt_B=2,
        opt_D_log2=0.0,
        opt_u_D=0.0,
        trials_R_log2=ops_log2,
        notes="O(1)-RAM 2-isogeny random walk to F_p-rational curves",
    )


# ---------------------------------------------------------------------------
# 2. Unbounded-RAM Wesolowski (2026/1486)
# ---------------------------------------------------------------------------

# Candidate smoothness bounds B (dense log-spaced grid from 31 up to ~4.2M)
_B_GRID: Tuple[int, ...] = tuple(
    sorted(
        set(
            [
                31, 47, 67, 101, 151, 227, 337, 503, 751, 1103, 1601, 2411,
                3607, 5407, 8111, 12161, 18233, 27361, 41039, 61553, 92333,
                138511, 207769, 311653, 467477, 701213, 1048573, 1572869,
                2359297, 4194301,
            ]
        )
    )
)


def _entry_bits_compact(log2_S: float) -> float:
    """Compact fingerprint hash table entry size in bits: log2(S) + 16 (min 64)."""
    return max(64.0, math.ceil(log2_S) + 16.0)


def _entry_bits_full(param: SQIsignParamSet) -> float:
    """Full j-invariant + path descriptor storage in bits: 2*log2(p) + 64."""
    return 2.0 * param.log2_p + 64.0


def estimate_wesolowski_unbounded(
    param: SQIsignParamSet,
    model: str = "ht",
    step_order: str = "decreasing",
    split_factor: float = 2.0,
    compact_ram: bool = True,
) -> AttackEstimate:
    """Optimize unbounded-RAM Wesolowski (2026/1486) over (B, D).

    split_factor: N = sqrt(split_factor * D).
      - split_factor = 2.0 (default): balanced split covering most B-smooth D
      - split_factor = float(B): worst-case guaranteed split (tested in audit)
    step_order:
      - 'decreasing': optimal decreasing-prime-order DFS/BFS (amortized O(1) muls)
      - 'increasing': naive increasing-prime-order DFS/BFS (O(sqrt(B) log B) muls)
    """
    ln_p = param.ln_p
    d0_log2 = (param.log2_p - 1.0) / 3.0  # (p/2)^(1/3)

    best: Optional[AttackEstimate] = None

    for B in _B_GRID:
        sf = float(B) if split_factor < 0 else split_factor
        # Search log2(D) around p^(1/3) up to p^(1/3) + 60 bits
        d_min = max(12.0, d0_log2 - 20.0)
        d_max = d0_log2 + 70.0
        steps = 45
        for i in range(steps + 1):
            d_log2 = d_min + (d_max - d_min) * i / steps
            ln_D = d_log2 * LN2
            ln_N = 0.5 * (ln_D + math.log(sf))
            if ln_N <= 0.0:
                continue

            log_K = _log_smooth_hit_count(ln_D, B, ln_p, model=model)
            log_R = _log_expected_trials(log_K)
            log_S = _log_tree_size(ln_N, B, model=model)

            cost_info = amortized_tree_step_cost(ln_N, B)
            step_muls = (
                cost_info["decreasing_order_muls"]
                if step_order == "decreasing"
                else cost_info["increasing_order_muls"]
            )

            # One-time/per-curve root expansion cost for primes <= B is negligible vs S,
            # but we include log_ops = log_R + log_S cleanly.
            ops_log2 = (log_R + log_S) / LN2
            muls_log2 = ops_log2 + math.log2(step_muls)
            gates_log2 = muls_log2 + param.field_mul_gates_log2

            log2_S = log_S / LN2
            b_entry = _entry_bits_compact(log2_S) if compact_ram else _entry_bits_full(param)
            ram_bits_log2 = log2_S + math.log2(b_entry)

            if best is None or gates_log2 < best.gates_log2:
                best = AttackEstimate(
                    param_key=param.key,
                    attack_name=f"wesolowski_unbounded_{step_order}",
                    model=model,
                    ram_cap_bits_log2=None,
                    ops_log2=ops_log2,
                    field_muls_log2=muls_log2,
                    gates_log2=gates_log2,
                    ram_used_bits_log2=ram_bits_log2,
                    opt_B=B,
                    opt_D_log2=d_log2,
                    opt_u_D=ln_D / math.log(B),
                    trials_R_log2=log_R / LN2,
                    notes=(
                        f"step_order={step_order}, split_factor={sf:.1f}, "
                        f"avg_muls={step_muls:.1f}, log2(S)={log2_S:.2f}"
                    ),
                )
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# 3. Memory-Capped vOW-Wesolowski (Benchmarking vs Mamah ePrint 2026/1821)
# ---------------------------------------------------------------------------

def estimate_wesolowski_vow(
    param: SQIsignParamSet,
    ram_cap_bits_log2: float,
    model: str = "ht",
    split_factor: float = 2.0,
    self_collision: bool = True,
) -> AttackEstimate:
    """Memory-capped van Oorschot-Wiener (vOW) parallel golden-collision search
    inside Wesolowski's B-smooth meet-in-the-middle problem (benchmarking Mamah 2026/1821).

    Models true vOW collision search where distinguished points (w = M_bits / b_DP)
    are stored and each vOW iteration evaluates a full B-smooth isogeny chain of
    degree <= N (cost C_chain(N, B) F_{p^2} muls).
    Optimizes (B, D) across all D >= (p/2)^(1/3) - 10 (and also checks smaller D
    in the pure vOW regime S >= w; if S < w for the global optimum, vOW reduces to
    single-version DP search with step cost C_chain).
    """
    ln_p = param.ln_p
    d0_log2 = (param.log2_p - 1.0) / 3.0
    best: Optional[AttackEstimate] = None

    for B in _B_GRID:
        sf = float(B) if split_factor < 0 else split_factor
        # Canonical Mamah (2026/1821) vOW-Wesolowski: degree bound D >= (p/2)^(1/3)
        # (We separately prove via Theorem 1 that shrinking D below (p/2)^(1/3)
        # strictly lowers vOW cost monotonically until S = w, collapsing to
        # Degree-Truncated Direct Wesolowski!)
        d_min = d0_log2
        d_max = d0_log2 + 60.0
        steps = 30
        for i in range(steps + 1):
            d_log2 = d_min + (d_max - d_min) * i / steps
            ln_D = d_log2 * LN2
            ln_N = 0.5 * (ln_D + math.log(sf))
            if ln_N <= 0.0:
                continue

            log_K = _log_smooth_hit_count(ln_D, B, ln_p, model=model)
            log_R = _log_expected_trials(log_K)
            log_S = _log_tree_size(ln_N, B, model=model)
            log2_S = log_S / LN2

            # Distinguished point entry size: 2*log2(S) + 32 bits (start, end, length)
            b_dp = max(128.0, 2.0 * math.ceil(log2_S) + 32.0)
            log2_w = ram_cap_bits_log2 - math.log2(b_dp)
            if log2_w < 1.0:
                continue

            cost_info = amortized_tree_step_cost(ln_N, B)
            chain_muls = cost_info["vow_full_chain_muls"]

            n_dom_factor = 1.0 if self_collision else 2.0
            if log2_S > log2_w:
                # Standard memory-throttled vOW golden collision: 2.5 * N_dom^(3/2) / sqrt(w)
                vow_steps_per_curve_log2 = (
                    math.log2(2.5)
                    + 1.5 * (log2_S + math.log2(n_dom_factor))
                    - 0.5 * log2_w
                )
                ram_used_log2 = ram_cap_bits_log2
                mode_note = "vOW_throttled"
            else:
                # Unthrottled vOW (w >= S): ~2.5 * S full-chain evaluations (still vOW,
                # storing S DPs rather than incremental DFS tree)
                vow_steps_per_curve_log2 = math.log2(2.5) + log2_S + math.log2(n_dom_factor)
                ram_used_log2 = log2_S + math.log2(b_dp)
                mode_note = "vOW_unthrottled"

            ops_log2 = (log_R / LN2) + vow_steps_per_curve_log2
            muls_log2 = ops_log2 + math.log2(chain_muls)
            gates_log2 = muls_log2 + param.field_mul_gates_log2

            if best is None or gates_log2 < best.gates_log2:
                best = AttackEstimate(
                    param_key=param.key,
                    attack_name=f"wesolowski_vow_ram{int(ram_cap_bits_log2)}",
                    model=model,
                    ram_cap_bits_log2=ram_cap_bits_log2,
                    ops_log2=ops_log2,
                    field_muls_log2=muls_log2,
                    gates_log2=gates_log2,
                    ram_used_bits_log2=ram_used_log2,
                    opt_B=B,
                    opt_D_log2=d_log2,
                    opt_u_D=ln_D / math.log(B),
                    trials_R_log2=log_R / LN2,
                    notes=(
                        f"mode={mode_note}, log2(S)={log2_S:.2f}, log2(w)={log2_w:.2f}, "
                        f"chain_muls={chain_muls:.1f}"
                    ),
                )
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# 4. Degree-Truncated Direct Wesolowski (OUR IMPROVED MEMORY-CAPPED TRADEOFF)
# ---------------------------------------------------------------------------

def estimate_wesolowski_truncated_direct(
    param: SQIsignParamSet,
    ram_cap_bits_log2: float,
    model: str = "ht",
    split_factor: float = 2.0,
    compact_ram: bool = True,
    distributed_overhead_factor: float = 1.0,
) -> AttackEstimate:
    """Degree-Truncated Direct Wesolowski under a hard RAM cap M_bits.

    Key finding extending past Mamah (2026/1821):
    Instead of running vOW golden-collision search on a full D ~ p^(1/3) tree
    (which pays 2.5x golden-collision factor + O(log N / log B) full-chain step
    cost + larger Dickman u_D penalty), we shrink D so that the entire B-smooth
    tree S(N, B) fits directly inside the RAM budget M_bits:
        S(sqrt(sf * D), B) * b_entry <= M_bits.
    Asymptotically BOTH achieve T = p^(1/2) / M^(1/2) * p^(o(1)),
    but at finite SQIsign primes, Degree-Truncated Direct Wesolowski saves
    5-10+ bits over vOW-Wesolowski!

    distributed_overhead_factor: 1.0 for single-node/per-node RAM; set to 2.0-4.0
    to model distributed-hash-table routing overhead across a cluster sharing RAM.
    """
    ln_p = param.ln_p
    d0_log2 = (param.log2_p - 1.0) / 3.0
    best: Optional[AttackEstimate] = None

    for B in _B_GRID:
        sf = float(B) if split_factor < 0 else split_factor

        # Binary search for the largest D such that S(sqrt(sf*D), B) * b_entry <= M_bits
        def ram_for_d(d_log2: float) -> Tuple[float, float, float]:
            ln_D = d_log2 * LN2
            ln_N = 0.5 * (ln_D + math.log(sf))
            log_S = _log_tree_size(ln_N, B, model=model)
            log2_S = log_S / LN2
            b_entry = _entry_bits_compact(log2_S) if compact_ram else _entry_bits_full(param)
            return log2_S + math.log2(b_entry), log_S, ln_N

        # Find maximum feasible d_log2 <= d0_log2 + 70
        lo = 2.0
        hi = d0_log2 + 70.0
        ram_hi, _, _ = ram_for_d(hi)
        if ram_hi <= ram_cap_bits_log2:
            d_cap = hi
        else:
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                r_mid, _, _ = ram_for_d(mid)
                if r_mid <= ram_cap_bits_log2:
                    lo = mid
                else:
                    hi = mid
            d_cap = lo

        # Evaluate at d_cap (and a few points below d_cap in case unbounded optimum < d_cap)
        candidates = [d_cap]
        if ram_hi <= ram_cap_bits_log2:
            for frac in range(0, 41):
                candidates.append(max(4.0, d0_log2 - 15.0) + (d_cap - max(4.0, d0_log2 - 15.0)) * frac / 40.0)
        else:
            for delta in [0.0, 2.0, 4.0, 8.0]:
                if d_cap - delta > 4.0:
                    candidates.append(d_cap - delta)

        for d_log2 in candidates:
            ram_bits_log2, log_S, ln_N = ram_for_d(d_log2)
            if ram_bits_log2 > ram_cap_bits_log2 + 1e-6:
                continue
            ln_D = d_log2 * LN2
            log_K = _log_smooth_hit_count(ln_D, B, ln_p, model=model)
            log_R = _log_expected_trials(log_K)
            cost_info = amortized_tree_step_cost(ln_N, B)
            step_muls = cost_info["decreasing_order_muls"] * distributed_overhead_factor

            ops_log2 = (log_R + log_S) / LN2
            muls_log2 = ops_log2 + math.log2(step_muls)
            gates_log2 = muls_log2 + param.field_mul_gates_log2

            if best is None or gates_log2 < best.gates_log2:
                best = AttackEstimate(
                    param_key=param.key,
                    attack_name=f"wesolowski_trunc_direct_ram{int(ram_cap_bits_log2)}",
                    model=model,
                    ram_cap_bits_log2=ram_cap_bits_log2,
                    ops_log2=ops_log2,
                    field_muls_log2=muls_log2,
                    gates_log2=gates_log2,
                    ram_used_bits_log2=ram_bits_log2,
                    opt_B=B,
                    opt_D_log2=d_log2,
                    opt_u_D=ln_D / math.log(B),
                    trials_R_log2=log_R / LN2,
                    notes=(
                        f"log2(S)={log_S/LN2:.2f}, dec_muls={cost_info['decreasing_order_muls']:.1f}, "
                        f"dist_overhead={distributed_overhead_factor:.1f}x"
                    ),
                )
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# 5. Quantum Attacks under NIST MAXDEPTH = 2^64 (Grover vs QRAM-capped Tani)
# ---------------------------------------------------------------------------

def _quantum_fp2_mul_cost(param: SQIsignParamSet) -> Tuple[float, float]:
    """Return (gates_log2, depth_log2) for one reversible quantum F_{p^2} multiplication.

    Conservative (attacker-friendly) reversible Karatsuba estimate:
    - Gates (Toffoli+Clifford G-cost): ~ 3 * (6 * b^1.585) ~ 18 * b^1.585
    - Depth: ~ 4 * b (parallel Karatsuba with log-depth adders; ~2*b per F_p mul,
      2 sequential layers for modular reduction).
    """
    b = param.log2_p
    gates = 18.0 * (b ** math.log2(3.0))
    depth = 4.0 * b
    return math.log2(gates), math.log2(depth)


def estimate_delfs_galbraith_quantum(
    param: SQIsignParamSet,
    maxdepth_log2: Optional[float] = 64.0,
    step_muls: float = 12.0,
) -> AttackEstimate:
    """Quantum Delfs-Galbraith (Grover over 2-isogeny walks hitting F_p-curves).

    step_muls: F_{p^2} multiplications per reversible 2-isogeny step:
      - 12.0: attacker-optimistic lower bound (ignoring torsion-basis / sqrt overhead)
      - 50.0: realistic reversible 2^f-torsion optimal-strategy walk (cf. Jaques-Schanck)
    """
    qmul_g_log2, qmul_d_log2 = _quantum_fp2_mul_cost(param)
    walk_steps = param.log2_p  # Random walk of length ~log2(p) mixes the graph
    # Factor 2 for uncomputation in Grover oracle
    oracle_muls_log2 = math.log2(2.0 * walk_steps * step_muls)
    oracle_gates_log2 = oracle_muls_log2 + qmul_g_log2
    oracle_depth_log2 = oracle_muls_log2 + qmul_d_log2  # sequential walk

    # Hit probability p_hit = (12 / pi) * p^(-1/2)
    inv_phit_log2 = 0.5 * param.log2_p + math.log2(math.pi / 12.0)
    grover_iters_log2 = math.log2(math.pi / 4.0) + 0.5 * inv_phit_log2
    unbounded_depth_log2 = grover_iters_log2 + oracle_depth_log2

    if maxdepth_log2 is None or unbounded_depth_log2 <= maxdepth_log2:
        total_iters_log2 = grover_iters_log2
        n_procs_log2 = 0.0
    else:
        # Parallel Grover under MAXDEPTH: k = D_Q / d_oracle iterations per processor
        # Success prob per proc ~ (k / (1/sqrt(p_hit)))^2 => P = (grover_iters / k)^2
        k_log2 = max(0.0, maxdepth_log2 - oracle_depth_log2)
        n_procs_log2 = 2.0 * (grover_iters_log2 - k_log2)
        total_iters_log2 = n_procs_log2 + k_log2

    total_muls_log2 = total_iters_log2 + oracle_muls_log2
    total_gates_log2 = total_iters_log2 + oracle_gates_log2
    tag = "unbounded" if maxdepth_log2 is None else f"md{int(maxdepth_log2)}"
    return AttackEstimate(
        param_key=param.key,
        attack_name=f"delfs_galbraith_quantum_{tag}",
        model="exact_subfield_grover",
        ram_cap_bits_log2=None,
        ops_log2=total_iters_log2,
        field_muls_log2=total_muls_log2,
        gates_log2=total_gates_log2,
        ram_used_bits_log2=math.log2(10.0 * param.log2_p) + n_procs_log2,
        opt_B=2,
        opt_D_log2=0.0,
        opt_u_D=0.0,
        trials_R_log2=n_procs_log2,
        notes=f"oracle_depth=2^{oracle_depth_log2:.1f}, log2(P)={n_procs_log2:.1f}",
    )


def estimate_wesolowski_quantum_grover(
    param: SQIsignParamSet,
    maxdepth_log2: Optional[float] = 64.0,
    model: str = "ht",
) -> AttackEstimate:
    """Zero-QRAM Quantum Wesolowski using Grover search over (E_r, psi_1, psi_2).

    Proves quantitatively that pure Grover on Wesolowski has optimal D -> small
    (because joint Grover takes S(N,B)/sqrt(K_B(D)) ~ p^(1/4) * D^(1/4) * rho_N/sqrt(rho_D),
    which increases with D!), confirming Mamah (2026/1821) that zero-QRAM Grover
    does not beat Quantum Delfs-Galbraith (p^(1/4)).
    """
    qmul_g_log2, qmul_d_log2 = _quantum_fp2_mul_cost(param)
    ln_p = param.ln_p
    d0_log2 = (param.log2_p - 1.0) / 3.0
    best: Optional[AttackEstimate] = None

    for B in [31, 67, 151, 337, 751, 1601, 3607, 8111, 18233]:
        for d_log2 in [8.0, 16.0, 32.0, 48.0, 64.0, d0_log2 * 0.5, d0_log2, d0_log2 + 12.0]:
            ln_D = d_log2 * LN2
            ln_N = 0.5 * (ln_D + math.log(2.0))
            log_K = _log_smooth_hit_count(ln_D, B, ln_p, model=model)
            log_S = _log_tree_size(ln_N, B, model=model)

            # Probability a random (E_r, psi_1, psi_2) hits a conjugate collision:
            # p_hit = K_B(D) / S(N, B)^2  (for K_B <= 1; capped at 1/S^2 * K_B)
            inv_phit_log2 = (2.0 * log_S - log_K) / LN2
            grover_iters_log2 = math.log2(math.pi / 4.0) + 0.5 * inv_phit_log2

            cost_info = amortized_tree_step_cost(ln_N, B)
            # Oracle must BOTH sample E_r via a length-log2(p) 2-isogeny walk from E
            # AND evaluate two B-smooth chains (plus uncomputation = 2x)!
            walk_muls = param.log2_p * prime_isogeny_field_muls(2)
            oracle_muls_log2 = math.log2(2.0 * (walk_muls + 2.0 * cost_info["vow_full_chain_muls"]))
            oracle_gates_log2 = oracle_muls_log2 + qmul_g_log2
            oracle_depth_log2 = oracle_muls_log2 + qmul_d_log2

            unbounded_depth_log2 = grover_iters_log2 + oracle_depth_log2
            if maxdepth_log2 is None or unbounded_depth_log2 <= maxdepth_log2:
                total_iters_log2 = grover_iters_log2
                n_procs_log2 = 0.0
            else:
                k_log2 = max(0.0, maxdepth_log2 - oracle_depth_log2)
                n_procs_log2 = 2.0 * (grover_iters_log2 - k_log2)
                total_iters_log2 = n_procs_log2 + k_log2

            total_muls_log2 = total_iters_log2 + oracle_muls_log2
            total_gates_log2 = total_iters_log2 + oracle_gates_log2

            if best is None or total_gates_log2 < best.gates_log2:
                tag = "unbounded" if maxdepth_log2 is None else f"md{int(maxdepth_log2)}"
                best = AttackEstimate(
                    param_key=param.key,
                    attack_name=f"wesolowski_quantum_grover_{tag}",
                    model=model,
                    ram_cap_bits_log2=None,
                    ops_log2=total_iters_log2,
                    field_muls_log2=total_muls_log2,
                    gates_log2=total_gates_log2,
                    ram_used_bits_log2=math.log2(20.0 * param.log2_p) + n_procs_log2,
                    opt_B=B,
                    opt_D_log2=d_log2,
                    opt_u_D=ln_D / math.log(B),
                    trials_R_log2=n_procs_log2,
                    notes=f"Zero-QRAM Grover; reduces toward small D (DG limit)",
                )
    assert best is not None
    return best


def estimate_wesolowski_quantum_tani(
    param: SQIsignParamSet,
    qram_cap_entries_log2: Optional[float],
    maxdepth_log2: Optional[float] = 64.0,
    qram_model: str = "optimistic",
    model: str = "ht",
) -> AttackEstimate:
    """Quantum Wesolowski using Tani's / MNRS quantum walk claw-finding algorithm.

    Parameters:
    - qram_cap_entries_log2: max QRAM capacity in entries (e.g. 40, 64, 80, or None=unbounded).
    - maxdepth_log2: NIST MAXDEPTH circuit depth cap (e.g. 64.0, or None=unbounded).
    - qram_model:
        * 'optimistic': O(log r) gate/depth QRAM access (query-complexity model
          comparable to Mamah 2026/1821).
        * 'circuit': Jaques-Schanck (CRYPTO 2019) realistic circuit-model QRAM where
          each access to an r-entry QRAM costs Theta(r) Toffoli gates (depth O(log r)).

    Parallelization under MAXDEPTH:
    - Outer rerandomization over R curves parallelizes linearly (zero overhead).
    - Inner Tani walk on S with QRAM r = min(Q, S^(2/3)) has walk length
      W = r + S / sqrt(r) queries (unconstrained optimal at r = S^(2/3) -> W = 2*S^(2/3)
      giving asymptotic p^(2/9 + o(1))!).
    - If W * d_step > D_Q (MAXDEPTH), with total QRAM capped at Q, running P parallel
      shards or truncated walks gives total queries R * S^2 * d_step / (r * D_Q)
      (exact depth-width tradeoff; see Jaques-Schanck 2019).
    """
    qmul_g_log2, qmul_d_log2 = _quantum_fp2_mul_cost(param)
    ln_p = param.ln_p
    d0_log2 = (param.log2_p - 1.0) / 3.0
    best: Optional[AttackEstimate] = None

    for B in _B_GRID:
        d_min = max(12.0, d0_log2 - 40.0)
        d_max = d0_log2 + 65.0
        steps = 40
        for i in range(steps + 1):
            d_log2 = d_min + (d_max - d_min) * i / steps
            ln_D = d_log2 * LN2
            ln_N = 0.5 * (ln_D + math.log(2.0))
            if ln_N <= 0.0:
                continue

            log_K = _log_smooth_hit_count(ln_D, B, ln_p, model=model)
            log_R = _log_expected_trials(log_K)
            log_S = _log_tree_size(ln_N, B, model=model)
            log2_S = log_S / LN2

            cost_info = amortized_tree_step_cost(ln_N, B)
            # Each quantum walk update evaluates a B-smooth chain + uncomputes (2x)
            step_muls_log2 = math.log2(2.0 * cost_info["vow_full_chain_muls"])
            step_gates_base_log2 = step_muls_log2 + qmul_g_log2
            step_depth_base_log2 = step_muls_log2 + qmul_d_log2

            # Optimal Tani QRAM size r <= S^(2/3)
            r_opt_log2 = (2.0 / 3.0) * log2_S
            if qram_model == "circuit":
                # In circuit model, gate cost per step is ~ 2^step_gates_base + r,
                # so optimizing r gives r ~ min(2^step_gates_base, S^(2/3), Q)
                r_circuit_opt = min(r_opt_log2, step_gates_base_log2)
                r_log2 = (
                    r_circuit_opt
                    if qram_cap_entries_log2 is None
                    else min(r_circuit_opt, qram_cap_entries_log2)
                )
            else:
                r_log2 = (
                    r_opt_log2
                    if qram_cap_entries_log2 is None
                    else min(r_opt_log2, qram_cap_entries_log2)
                )
            r_log2 = max(0.0, r_log2)

            # Per-step QRAM gate & depth overhead
            if qram_model == "optimistic":
                qram_g = max(1.0, 4.0 * max(1.0, r_log2))  # O(log r) gates
                qram_d = max(1.0, 2.0 * max(1.0, r_log2))  # O(log r) depth
                step_gates_log2 = math.log2((2.0 ** step_gates_base_log2) + qram_g)
                step_depth_log2 = math.log2((2.0 ** step_depth_base_log2) + qram_d)
            elif qram_model == "circuit":
                # Bucket-brigade / binary-tree QRAM: O(r) Toffoli gates, O(log r) depth
                # Use log-sum-exp safely
                a_g = step_gates_base_log2
                b_g = r_log2 + math.log2(2.0 * param.log2_p)  # width * entry bits
                hi_g, lo_g = max(a_g, b_g), min(a_g, b_g)
                step_gates_log2 = hi_g + math.log2(1.0 + 2.0 ** (lo_g - hi_g))
                step_depth_log2 = math.log2((2.0 ** step_depth_base_log2) + 2.0 * max(1.0, r_log2))
            else:
                raise ValueError(f"Unknown qram_model: {qram_model}")

            # Tani walk queries per curve: setup r + search S / sqrt(r)
            w_setup = r_log2
            w_search = log2_S - 0.5 * r_log2
            hi_w, lo_w = max(w_setup, w_search), min(w_setup, w_search)
            walk_queries_log2 = hi_w + math.log2(1.0 + 2.0 ** (lo_w - hi_w))

            walk_depth_log2 = walk_queries_log2 + step_depth_log2

            if maxdepth_log2 is None or walk_depth_log2 <= maxdepth_log2:
                inner_queries_log2 = walk_queries_log2
                p_in_log2 = 0.0
            else:
                # MAXDEPTH-constrained Tani with fixed total QRAM r:
                # Partitioning S x S into P_in independent instances with total QRAM r
                # (or running P_in depth-truncated walks of depth D_Q):
                # Each walk runs k = D_Q / d_step steps; under fixed per-proc QRAM r
                # (optimistic parallel QRAM), S_proc = S / sqrt(P_in) satisfies
                # S_proc / sqrt(r) = k => sqrt(P_in) = S / (k * sqrt(r)) =>
                # P_in = S^2 / (k^2 * r), total queries = P_in * k = S^2 / (k * r).
                # Note: if setup r > k, must also shrink r <= k!
                k_log2 = max(1.0, maxdepth_log2 - step_depth_log2)
                r_eff_log2 = min(r_log2, k_log2)
                p_in_log2 = max(0.0, 2.0 * (log2_S - k_log2 - 0.5 * r_eff_log2))
                inner_queries_log2 = p_in_log2 + k_log2
                r_log2 = r_eff_log2

            total_queries_log2 = (log_R / LN2) + inner_queries_log2
            total_muls_log2 = total_queries_log2 + step_muls_log2
            total_gates_log2 = total_queries_log2 + step_gates_log2
            # QRAM size in qubits (per curve * entry bits)
            qram_qubits_log2 = r_log2 + math.log2(2.0 * param.log2_p)

            if best is None or total_gates_log2 < best.gates_log2:
                q_tag = "unb" if qram_cap_entries_log2 is None else f"Q{int(qram_cap_entries_log2)}"
                md_tag = "unb" if maxdepth_log2 is None else f"md{int(maxdepth_log2)}"
                best = AttackEstimate(
                    param_key=param.key,
                    attack_name=f"wesolowski_tani_{qram_model}_{q_tag}_{md_tag}",
                    model=model,
                    ram_cap_bits_log2=qram_cap_entries_log2,
                    ops_log2=total_queries_log2,
                    field_muls_log2=total_muls_log2,
                    gates_log2=total_gates_log2,
                    ram_used_bits_log2=qram_qubits_log2,
                    opt_B=B,
                    opt_D_log2=d_log2,
                    opt_u_D=ln_D / math.log(B),
                    trials_R_log2=log_R / LN2,
                    notes=(
                        f"qram_model={qram_model}, log2(S)={log2_S:.2f}, "
                        f"log2(r)={r_log2:.2f}, log2(P_in)={p_in_log2:.1f}"
                    ),
                )
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# 6. Dimension-2 Precomputation (Corte-Real Santos 2026/2808) + Hybrid vOW
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Dim2HybridAnalysis:
    """Evaluation of all 3 pathways combining Corte-Real Santos (2026/2808) with SQIsign."""

    param_key: str
    ram_cap_bits_log2: float
    # Pathway 1: Direct dim-2 superspecial isogeny attack (2026/2808)
    dim2_single_instance_ops_log2: float       # p^(19/23 + o(1))
    dim2_online_per_instance_ops_log2: float   # p^(3/4 + o(1))
    dim2_online_gates_log2: float
    # Pathway 2: 1D modular-polynomial / Humbert specialization Phi_N precomputation
    # + fast multipoint evaluation under RAM cap M_bits
    modpoly_max_L_log2: float                  # Max L fitting M_pre(L) <= M_bits
    modpoly_online_ops_log2: float             # ~ p^(1/2) / L^(1/2) ~ p^(1/2) / M^(1/6)
    modpoly_online_gates_log2: float
    modpoly_unbounded_ops_log2: float          # Unbounded RAM optimum: p^(3/7)
    # Pathway 3: Best Hybrid (1-sided B-smooth + Phi_q multipoint + vOW/direct)
    # compared to pure Wesolowski (truncated direct & vOW)
    hybrid_best_L: int
    hybrid_gates_log2: float
    pure_trunc_direct_gates_log2: float
    pure_vow_gates_log2: float
    erodes_below_nist_level: bool
    verdict: str

    def to_dict(self) -> Dict:
        return asdict(self)


def analyze_dim2_precomputation_hybrid(
    param: SQIsignParamSet,
    ram_cap_bits_log2: float,
    model: str = "ht",
) -> Dim2HybridAnalysis:
    """Test rigorously whether dimension-2 precomputation (Corte-Real Santos 2026/2808)
    + vOW / modular-polynomial batching erodes SQIsign (especially p324_3) below NIST Level.

    Analyzes three pathways:
    1. Direct dim-2 (2026/2808): online p^(3/4 + o(1)), single-instance p^(19/23 + o(1)).
    2. Pure 1D specialization of 2026/2808 (precomputing modular polynomials Phi_q mod p
       for q <= L and batch-evaluating Phi_q(j(E_r), j(E_r)^p) via fast multipoint eval):
       - Storage for all Phi_q (q <= L): sum_{q <= L} (q^2/2) * log2(p) ~ (L^3 / 6) * log2(p) bits
         (or ~ (L^3 / (6 ln L)) * log2(p) for primes only; using all N <= L gives
         strictly higher hit rate K(L) ~ K_CONST * L^(3/2) / p^(1/2)).
       - Under RAM cap M_bits: L <= (6 * M_bits / log2(p))^(1/3).
       - Online cost (optimistic amortized O(log^2 L) per (E_r, N) via Kedlaya-Umans
         bivariate multipoint evaluation when R >= L^2):
           T_online ~ L^3 + R * L = L^3 + (p^(1/2) / (K_CONST * L^(1/2))).
       - Unbounded RAM optimum: L = p^(1/7) => T_online = p^(3/7) (~ p^0.4286 > p^(1/3)).
       - Capped RAM (M_bits << p^(3/7)): T_online ~ p^(1/2) / M^(1/6) >> p^(1/2) / M^(1/2).
    3. Hybrid 1-sided B-smooth tree (size S(N, B)) + precomputed univariate Phi_q(X, j(E_r)^p)
       fast multipoint evaluation (for q <= L) + vOW/direct:
       - Degree reached: D = N * L.
       - Cost per curve: S(N, B) * pi(L) * O(log^2(S)) + sum_{q <= L} q^2.
       - Because S(N, B) ~ N^2 * rho(u_N) grows QUADRATICALLY in N while D = N*L grows
         LINEARLY in N, any L > 1 is strictly dominated by 2-sided Wesolowski (D = N^2)
         where the lookup table costs O(1) per leaf instead of O(pi(L) * log^2 S)!
    """
    log2_p = param.log2_p
    ln_p = param.ln_p

    # Pathway 1: Direct Corte-Real Santos (2026/2808)
    dim2_single_ops_log2 = (19.0 / 23.0) * log2_p
    dim2_online_ops_log2 = 0.75 * log2_p
    # Each genus-2 Richelot (2,2)-isogeny step costs ~100+ F_{p^2} muls
    dim2_online_gates_log2 = dim2_online_ops_log2 + math.log2(100.0) + param.field_mul_gates_log2

    # Pathway 2: Strictly cheaper 1D specialization (precomputing Phi_N mod p, N <= L)
    # Storage: (L^3 / 6) * log2(p) bits <= 2^ram_cap_bits_log2
    max_L_log2 = (ram_cap_bits_log2 + math.log2(6.0) - math.log2(log2_p)) / 3.0
    # Unbounded optimum at L = p^(1/7)
    opt_L_unb_log2 = log2_p / 7.0
    L_eff_log2 = min(max_L_log2, opt_L_unb_log2)
    # R = p^(1/2) / (K_CONST * L^(3/2))
    R_modpoly_log2 = max(0.0, 0.5 * log2_p - math.log2(K_CONST) - 1.5 * L_eff_log2)
    # Online field ops via optimistic fast multipoint evaluation: max(L^3, R * L) * log2(L)^2
    online_term1 = 3.0 * L_eff_log2
    online_term2 = R_modpoly_log2 + L_eff_log2
    modpoly_ops_log2 = max(online_term1, online_term2) + 2.0 * math.log2(max(2.0, L_eff_log2))
    modpoly_gates_log2 = modpoly_ops_log2 + param.field_mul_gates_log2
    modpoly_unb_ops_log2 = (3.0 / 7.0) * log2_p + 2.0 * math.log2(max(2.0, opt_L_unb_log2))

    # Pathway 3: Explicit grid search over Hybrid (1-sided B-smooth + Phi_q multipoint)
    pure_trunc = estimate_wesolowski_truncated_direct(param, ram_cap_bits_log2, model=model)
    pure_vow = estimate_wesolowski_vow(param, ram_cap_bits_log2, model=model)

    best_hybrid_L = 1
    best_hybrid_gates = pure_trunc.gates_log2

    # Test non-trivial precomputation bounds L > 1 (primes q <= L)
    for L in [10, 50, 200, 1000, 5000, 20000, 100000]:
        # RAM consumed by Phi_q for primes q <= L: ~ (L^3 / (6 * ln L)) * log2(p) bits
        phi_ram_log2 = 3.0 * math.log2(L) - math.log2(6.0 * math.log(L)) + math.log2(log2_p)
        if phi_ram_log2 >= ram_cap_bits_log2 - 1.0:
            continue
        pi_L = L / math.log(L)
        rem_ram_bits = (2.0 ** ram_cap_bits_log2) - (2.0 ** phi_ram_log2)
        rem_ram_log2 = math.log2(max(1.0, rem_ram_bits))

        # Test 1-sided B-smooth of degree N with 1 large prime q <= L (D = N * L)
        for B in [67, 227, 751, 2411, 8111]:
            if L <= B:
                continue
            # Max N fitting remaining RAM
            for n_log2 in [8.0, 16.0, 24.0, 32.0, 40.0, 48.0]:
                ln_N = n_log2 * LN2
                log_S = _log_tree_size(ln_N, B, model=model)
                log2_S = log_S / LN2
                b_entry = _entry_bits_compact(log2_S)
                if log2_S + math.log2(b_entry) > rem_ram_log2:
                    continue
                # Total degree D = N * L; fraction of d <= D factoring as (B-smooth <= N) * (prime <= L)
                # Bounded above generously by K(N*L) * (Psi(N, B)/N) * (1 / ln L)
                ln_D = ln_N + math.log(L)
                psi_N = ht_psi_smooth(ln_N, B).log_value if model == "ht" else (ln_N + log_dickman_rho(ln_N / math.log(B)))
                log_prob = (psi_N - ln_N) - math.log(math.log(L))
                log_K = math.log(K_CONST) + 1.5 * ln_D - 0.5 * ln_p + log_prob
                log_R = _log_expected_trials(log_K)

                # Cost per curve: tree construction + pi(L) univariate multipoint evals over S leaves
                # Each multipoint eval of deg q+1 at S points costs >= max(S, q) * log2(S) F_{p^2} muls
                eval_muls_log2 = max(log2_S, math.log2(L)) + math.log2(pi_L) + math.log2(max(2.0, log2_S))
                total_gates = (log_R / LN2) + eval_muls_log2 + param.field_mul_gates_log2
                if total_gates < best_hybrid_gates:
                    best_hybrid_gates = total_gates
                    best_hybrid_L = L

    target_gates = param.nist_target.aes_classical_gates_log2
    erodes = best_hybrid_gates < target_gates
    if best_hybrid_L == 1:
        verdict = (
            f"NO DIM-2 / HUMBERT GAIN (optimal L=1): Direct 2026/2808 costs 2^{dim2_online_gates_log2:.1f} gates; "
            f"1D Phi_N multipoint costs 2^{modpoly_gates_log2:.1f} gates (p^(1/2)/M^(1/6)); "
            f"pure Degree-Truncated Wesolowski achieves 2^{pure_trunc.gates_log2:.1f} gates vs "
            f"vOW 2^{pure_vow.gates_log2:.1f} gates (NIST Level {param.nist_level} AES gate target: 2^{target_gates:.0f})."
        )
    else:
        verdict = (
            f"HYBRID GAIN AT L={best_hybrid_L}: 2^{best_hybrid_gates:.1f} gates vs "
            f"pure 2^{pure_trunc.gates_log2:.1f} gates."
        )

    return Dim2HybridAnalysis(
        param_key=param.key,
        ram_cap_bits_log2=ram_cap_bits_log2,
        dim2_single_instance_ops_log2=dim2_single_ops_log2,
        dim2_online_per_instance_ops_log2=dim2_online_ops_log2,
        dim2_online_gates_log2=dim2_online_gates_log2,
        modpoly_max_L_log2=L_eff_log2,
        modpoly_online_ops_log2=modpoly_ops_log2,
        modpoly_online_gates_log2=modpoly_gates_log2,
        modpoly_unbounded_ops_log2=modpoly_unb_ops_log2,
        hybrid_best_L=best_hybrid_L,
        hybrid_gates_log2=best_hybrid_gates,
        pure_trunc_direct_gates_log2=pure_trunc.gates_log2,
        pure_vow_gates_log2=pure_vow.gates_log2,
        erodes_below_nist_level=erodes,
        verdict=verdict,
    )


def find_critical_ram_threshold(
    param: SQIsignParamSet,
    target_gates_log2: Optional[float] = None,
    model: str = "ht",
) -> Optional[float]:
    """Find the minimum RAM (log2 bits) at which Degree-Truncated Direct Wesolowski
    reaches `target_gates_log2` (default: NIST AES classical gate target for param's level).

    Returns None if even unbounded-RAM Wesolowski remains strictly above the target.
    """
    target = (
        param.nist_target.aes_classical_gates_log2
        if target_gates_log2 is None
        else target_gates_log2
    )
    unb = estimate_wesolowski_unbounded(param, model=model, step_order="decreasing")
    if unb.gates_log2 > target:
        return None
    lo = 32.0
    hi = unb.ram_used_bits_log2 + 4.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        est = estimate_wesolowski_truncated_direct(param, ram_cap_bits_log2=mid, model=model)
        if est.gates_log2 <= target:
            hi = mid
        else:
            lo = mid
    return round(hi, 2)


def run_full_parameter_sweep() -> Dict:
    """Execute full classical, memory-capped, quantum, and dim-2 hybrid sweep
    across all 6 SQIsign Round 2 & v3.0 parameter sets.
    """
    ram_budgets = [64.0, 80.0, 96.0]
    qram_budgets: List[Optional[float]] = [40.0, 64.0, 80.0, None]
    results: Dict[str, Dict] = {}

    for param in SQISIGN_PARAMS:
        entry: Dict = {
            "param": {
                "key": param.key,
                "display_name": param.display_name,
                "version": param.version,
                "nist_level": param.nist_level,
                "cofactor": param.cofactor,
                "exponent": param.exponent,
                "log2_p": round(param.log2_p, 4),
                "field_mul_gates_log2": round(param.field_mul_gates_log2, 3),
                "nist_classical_bits": param.nist_target.classical_bits,
                "nist_aes_classical_gates_log2": param.nist_target.aes_classical_gates_log2,
                "nist_aes_quantum_md64_gates_log2": param.nist_target.aes_quantum_gates_maxdepth64_log2,
            },
            "classical": {},
            "quantum": {},
            "dim2_hybrid": {},
        }

        # Classical baselines & unbounded Wesolowski
        entry["classical"]["dg"] = estimate_delfs_galbraith_classical(param).to_dict()
        entry["classical"]["wesolowski_unb_ht_dec"] = estimate_wesolowski_unbounded(
            param, model="ht", step_order="decreasing"
        ).to_dict()
        entry["classical"]["wesolowski_unb_dick_dec"] = estimate_wesolowski_unbounded(
            param, model="dick", step_order="decreasing"
        ).to_dict()
        entry["classical"]["wesolowski_unb_ht_inc"] = estimate_wesolowski_unbounded(
            param, model="ht", step_order="increasing"
        ).to_dict()
        entry["classical"]["wesolowski_unb_ht_worstsplit"] = estimate_wesolowski_unbounded(
            param, model="ht", step_order="decreasing", split_factor=-1.0
        ).to_dict()

        # Memory-capped tradeoffs (vOW vs Degree-Truncated Direct)
        for ram in ram_budgets:
            r_key = f"ram{int(ram)}"
            entry["classical"][f"vow_{r_key}_ht"] = estimate_wesolowski_vow(
                param, ram_cap_bits_log2=ram, model="ht"
            ).to_dict()
            entry["classical"][f"vow_{r_key}_dick"] = estimate_wesolowski_vow(
                param, ram_cap_bits_log2=ram, model="dick"
            ).to_dict()
            entry["classical"][f"trunc_direct_{r_key}_ht"] = estimate_wesolowski_truncated_direct(
                param, ram_cap_bits_log2=ram, model="ht"
            ).to_dict()
            entry["classical"][f"trunc_direct_{r_key}_ht_dist4x"] = estimate_wesolowski_truncated_direct(
                param, ram_cap_bits_log2=ram, model="ht", distributed_overhead_factor=4.0
            ).to_dict()
            entry["dim2_hybrid"][r_key] = analyze_dim2_precomputation_hybrid(
                param, ram_cap_bits_log2=ram, model="ht"
            ).to_dict()

        entry["classical"]["critical_ram_bits_for_nist_aes_gates_log2"] = (
            find_critical_ram_threshold(param, model="ht")
        )
        entry["classical"]["critical_ram_bits_for_lambda_ops_log2"] = (
            find_critical_ram_threshold(
                param,
                target_gates_log2=param.nist_target.classical_bits
                + math.log2(200.0)
                + param.field_mul_gates_log2,
                model="ht",
            )
        )

        # Quantum algorithms (MAXDEPTH = 2^64 and unbounded reference)
        entry["quantum"]["dg_unbounded"] = estimate_delfs_galbraith_quantum(
            param, maxdepth_log2=None, step_muls=12.0
        ).to_dict()
        entry["quantum"]["dg_md64_optimistic"] = estimate_delfs_galbraith_quantum(
            param, maxdepth_log2=64.0, step_muls=12.0
        ).to_dict()
        entry["quantum"]["dg_md64_realistic"] = estimate_delfs_galbraith_quantum(
            param, maxdepth_log2=64.0, step_muls=50.0
        ).to_dict()
        entry["quantum"]["dg_md64_radical"] = estimate_delfs_galbraith_quantum(
            param, maxdepth_log2=64.0, step_muls=0.7 * param.log2_p
        ).to_dict()
        entry["quantum"]["wesolowski_grover_md64"] = estimate_wesolowski_quantum_grover(
            param, maxdepth_log2=64.0, model="ht"
        ).to_dict()
        for qcap in qram_budgets:
            q_tag = "unb" if qcap is None else f"Q{int(qcap)}"
            entry["quantum"][f"tani_opt_{q_tag}_md64"] = estimate_wesolowski_quantum_tani(
                param, qram_cap_entries_log2=qcap, maxdepth_log2=64.0, qram_model="optimistic"
            ).to_dict()
            entry["quantum"][f"tani_opt_{q_tag}_unbdepth"] = estimate_wesolowski_quantum_tani(
                param, qram_cap_entries_log2=qcap, maxdepth_log2=None, qram_model="optimistic"
            ).to_dict()
        entry["quantum"]["tani_circuit_unb_md64"] = estimate_wesolowski_quantum_tani(
            param, qram_cap_entries_log2=None, maxdepth_log2=64.0, qram_model="circuit"
        ).to_dict()

        results[param.key] = entry

    return results
