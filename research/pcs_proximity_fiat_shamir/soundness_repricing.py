"""Exact concrete soundness repricing for deployed FRI, STIR, WHIR, and BaseFold
polynomial commitment schemes following Crites & Stewart (ePrint 2025/2046).

Compares across 14 deployed / canonical zkVM parameter sets:
  1. Optimistic Capacity Conjecture:   delta = 1 - rho       (DISPROVED by 2025/2046)
  2. Query-Only Johnson Ceiling:       delta = 1 - sqrt(rho) (asymptotic m -> inf)
  3. Provable Johnson (Tight Linear-N / DKT26): jointly optimized finite m*
  4. Provable Johnson (Classic BCIKS N^2/|K|):  jointly optimized finite m*
  5. Provable Unique Decoding Radius:  delta = (1 - rho) / 2 (UDR)

Computes exact query counts, PoW grinding bits, commit-phase PoW / extension-degree
upgrades, and Merkle proof-size deltas to restore 100-bit and 128-bit provable soundness.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from .fields import BABYBEAR, GOLDILOCKS, KOALABEAR, MERSENNE31, STARK252


@dataclass(frozen=True)
class DeployedPCSConfig:
    """Canonical deployed or literature PCS parameter set."""

    name: str
    protocol: str  # "FRI", "Circle-FRI", "STIR", "WHIR", "BaseFold"
    system: str  # e.g. "Plonky3", "SP1", "RISC Zero", "Stwo", "Starknet"
    field_name: str
    ext_degree: int
    field_ext_bits: float
    log2_domain_n: int  # log2(|D_0|)
    log_blowup: int  # -log2(rho_0)
    num_queries: int  # total queries (for FRI/BaseFold); sum(round_queries) for STIR/WHIR
    query_pow_bits: int
    commit_pow_bits: int = 0
    folding_factor: int = 2
    batch_size: int = 1
    # Optional per-round (log_blowup_i, queries_i) schedule for STIR / WHIR
    round_schedule: tuple[tuple[int, int], ...] | None = None
    claimed_security_bits: int = 100
    notes: str = ""

    @property
    def rho0(self) -> float:
        return 2.0 ** (-self.log_blowup)

    @property
    def effective_schedule(self) -> tuple[tuple[int, int], ...]:
        if self.round_schedule is not None:
            return self.round_schedule
        return ((self.log_blowup, self.num_queries),)


DEPLOYED_CONFIGS: list[DeployedPCSConfig] = [
    DeployedPCSConfig(
        name="Plonky3_BabyBear_b2",
        protocol="FRI",
        system="Plonky3",
        field_name="BabyBear",
        ext_degree=4,
        field_ext_bits=BABYBEAR.ext_bits(4),
        log2_domain_n=21,
        log_blowup=1,
        num_queries=100,
        query_pow_bits=16,
        folding_factor=2,
        claimed_security_bits=100,
        notes="Plonky3 default fast blowup-2 FRI config (rho=1/2, q=100, pow=16)",
    ),
    DeployedPCSConfig(
        name="SP1_Core_BabyBear_b2",
        protocol="FRI",
        system="SP1",
        field_name="BabyBear",
        ext_degree=4,
        field_ext_bits=BABYBEAR.ext_bits(4),
        log2_domain_n=22,
        log_blowup=1,
        num_queries=100,
        query_pow_bits=16,
        folding_factor=2,
        claimed_security_bits=100,
        notes="SP1 Core shard prover (Plonky3 BabyBear ext4, blowup 2, q=100, pow=16)",
    ),
    DeployedPCSConfig(
        name="SP1_Turbo_KoalaBear_b4",
        protocol="FRI",
        system="SP1",
        field_name="KoalaBear",
        ext_degree=4,
        field_ext_bits=KOALABEAR.ext_bits(4),
        log2_domain_n=22,
        log_blowup=2,
        num_queries=50,
        query_pow_bits=16,
        folding_factor=2,
        claimed_security_bits=100,
        notes="SP1 Turbo / Recursion config (KoalaBear ext4, blowup 4, q=50, pow=16)",
    ),
    DeployedPCSConfig(
        name="SP1_Shrink_BabyBear_b8",
        protocol="FRI",
        system="SP1",
        field_name="BabyBear",
        ext_degree=4,
        field_ext_bits=BABYBEAR.ext_bits(4),
        log2_domain_n=22,
        log_blowup=3,
        num_queries=33,
        query_pow_bits=16,
        folding_factor=2,
        claimed_security_bits=100,
        notes="SP1 Shrink/Wrap FRI config (BabyBear ext4, blowup 8, q=33, pow=16)",
    ),
    DeployedPCSConfig(
        name="RISC0_BabyBear_b4_legacy",
        protocol="FRI",
        system="RISC Zero",
        field_name="BabyBear",
        ext_degree=4,
        field_ext_bits=BABYBEAR.ext_bits(4),
        log2_domain_n=22,
        log_blowup=2,
        num_queries=50,
        query_pow_bits=0,
        folding_factor=4,
        claimed_security_bits=100,
        notes="RISC Zero v1/legacy FRI (BabyBear ext4, blowup 4, q=50, no query PoW)",
    ),
    DeployedPCSConfig(
        name="RISC0_BabyBear_b4_pow16",
        protocol="FRI",
        system="RISC Zero",
        field_name="BabyBear",
        ext_degree=4,
        field_ext_bits=BABYBEAR.ext_bits(4),
        log2_domain_n=22,
        log_blowup=2,
        num_queries=50,
        query_pow_bits=16,
        folding_factor=4,
        claimed_security_bits=100,
        notes="RISC Zero hardened with 16-bit PoW grinding (blowup 4, q=50, pow=16)",
    ),
    DeployedPCSConfig(
        name="Stwo_M31_Circle_b2",
        protocol="Circle-FRI",
        system="Stwo",
        field_name="Mersenne31",
        ext_degree=4,
        field_ext_bits=MERSENNE31.ext_bits(4),
        log2_domain_n=22,
        log_blowup=1,
        num_queries=80,
        query_pow_bits=16,
        folding_factor=2,
        claimed_security_bits=96,
        notes="StarkWare Stwo fast Circle-STARK (M31 ext4, blowup 2, q=80, pow=16)",
    ),
    DeployedPCSConfig(
        name="Stwo_M31_Circle_b4",
        protocol="Circle-FRI",
        system="Stwo",
        field_name="Mersenne31",
        ext_degree=4,
        field_ext_bits=MERSENNE31.ext_bits(4),
        log2_domain_n=22,
        log_blowup=2,
        num_queries=42,
        query_pow_bits=16,
        folding_factor=2,
        claimed_security_bits=100,
        notes="StarkWare Stwo standard Circle-STARK (M31 ext4, blowup 4, q=42, pow=16)",
    ),
    DeployedPCSConfig(
        name="Starknet_Stone_Felt252_b4",
        protocol="FRI",
        system="Starknet",
        field_name="Stark252",
        ext_degree=1,
        field_ext_bits=STARK252.ext_bits(1),
        log2_domain_n=22,
        log_blowup=2,
        num_queries=30,
        query_pow_bits=30,
        folding_factor=2,
        claimed_security_bits=90,
        notes="Starknet Stone prover (Felt252, blowup 4, q=30, pow=30)",
    ),
    DeployedPCSConfig(
        name="Starknet_Stone_Felt252_b16",
        protocol="FRI",
        system="Starknet",
        field_name="Stark252",
        ext_degree=1,
        field_ext_bits=STARK252.ext_bits(1),
        log2_domain_n=22,
        log_blowup=4,
        num_queries=20,
        query_pow_bits=20,
        folding_factor=2,
        claimed_security_bits=100,
        notes="Starknet Stone high-blowup prover (Felt252, blowup 16, q=20, pow=20)",
    ),
    DeployedPCSConfig(
        name="Plonky2_Goldilocks_b8",
        protocol="FRI",
        system="Plonky2",
        field_name="Goldilocks",
        ext_degree=2,
        field_ext_bits=GOLDILOCKS.ext_bits(2),
        log2_domain_n=20,
        log_blowup=3,
        num_queries=28,
        query_pow_bits=16,
        folding_factor=4,
        claimed_security_bits=100,
        notes="Plonky2 Goldilocks ext2 FRI (blowup 8, q=28, pow=16)",
    ),
    DeployedPCSConfig(
        name="STIR_Goldilocks_4round",
        protocol="STIR",
        system="STIR (ACFY24)",
        field_name="Goldilocks",
        ext_degree=2,
        field_ext_bits=GOLDILOCKS.ext_bits(2),
        log2_domain_n=22,
        log_blowup=2,
        num_queries=28,
        query_pow_bits=16,
        folding_factor=4,
        # 4 shifting rounds with rates 1/4, 1/8, 1/16, 1/32
        round_schedule=((2, 10), (3, 7), (4, 6), (5, 5)),
        claimed_security_bits=100,
        notes="STIR 4-round rate-shifting schedule (rho=1/4..1/32, total q=28, pow=16)",
    ),
    DeployedPCSConfig(
        name="WHIR_BabyBear_ext4_4round",
        protocol="WHIR",
        system="WHIR (ACFY25)",
        field_name="BabyBear",
        ext_degree=4,
        field_ext_bits=BABYBEAR.ext_bits(4),
        log2_domain_n=22,
        log_blowup=2,
        num_queries=28,
        query_pow_bits=16,
        folding_factor=4,
        # Multilinear folding + STIR shifting: rates 1/4, 1/8, 1/16, 1/32
        round_schedule=((2, 10), (3, 7), (4, 6), (5, 5)),
        claimed_security_bits=100,
        notes="WHIR multilinear PCS (BabyBear ext4, MCA up-to-capacity DISPROVED by 2025/2046)",
    ),
    DeployedPCSConfig(
        name="BaseFold_BabyBear_b4",
        protocol="BaseFold",
        system="BaseFold (ZCF24)",
        field_name="BabyBear",
        ext_degree=4,
        field_ext_bits=BABYBEAR.ext_bits(4),
        log2_domain_n=22,
        log_blowup=2,
        num_queries=50,
        query_pow_bits=16,
        folding_factor=2,
        claimed_security_bits=100,
        notes="BaseFold multilinear RS PCS (BabyBear ext4, blowup 4, q=50, pow=16)",
    ),
]


def query_bits_per_sample(log_blowup: int, regime: str, m: float | None = None) -> float:
    """Return exact soundness bits gained per single query at rate rho = 2^(-log_blowup)."""
    rho = 2.0 ** (-log_blowup)
    if regime == "capacity":
        return float(log_blowup)
    if regime == "johnson_asymptotic":
        return 0.5 * log_blowup
    if regime == "johnson_finite_m":
        assert m is not None and m > 0.0
        p_survive = math.sqrt(rho) * (1.0 + 1.0 / (2.0 * m))
        if p_survive >= 1.0:
            return 0.0
        return -math.log2(p_survive)
    if regime == "udr":
        p_survive = 0.5 * (1.0 + rho)
        return -math.log2(p_survive)
    raise ValueError(f"Unknown regime: {regime}")


def _schedule_query_bits(
    schedule: tuple[tuple[int, int], ...],
    pow_bits: int,
    regime: str,
    m: float | None = None,
) -> float:
    total = float(pow_bits)
    for lb, q in schedule:
        total += q * query_bits_per_sample(lb, regime, m=m)
    return total


def _commit_phase_bits(
    cfg: DeployedPCSConfig,
    regime: str,
    m: float = 16.0,
) -> float:
    """Compute exact commit/folding/OOD phase soundness bits = -log2(eps_commit).

    Accounts for:
      - capacity (conjectured BCIKS 8.4):   R_fold * N / |K|
      - johnson_bciks (classic J.ACM'23):   ((m+0.5)^7 / (3 * rho^(3/2))) * (N^2 / |K|) * geom
      - johnson_tight (linear-N / DKT26):   ((m+0.5)^3 / rho) * (N / |K|) * geom + OOD list term
      - udr (BCIKS Thm 1.1):                (N / |K|) * geom
    All terms are shifted by +commit_pow_bits.
    """
    log2_k = cfg.field_ext_bits
    log2_n = float(cfg.log2_domain_n)
    k_fold = cfg.folding_factor
    log_b = cfg.log_blowup
    rho = cfg.rho0
    n_rounds = max(1, (cfg.log2_domain_n - cfg.log_blowup) // max(1, int(math.log2(k_fold))))

    if regime == "capacity":
        log2_eps = math.log2(n_rounds) + log2_n - log2_k - cfg.commit_pow_bits
        return max(0.0, -log2_eps)

    if regime == "udr":
        # Geometric sum of domain sizes N + N/k_fold + ... <= (k_fold/(k_fold-1))*N
        geom = k_fold / (k_fold - 1.0)
        log2_eps = math.log2(geom) + log2_n - log2_k - cfg.commit_pow_bits
        return max(0.0, -log2_eps)

    if regime == "johnson_bciks":
        # Classic BCIKS Thm 1.2: ((m+0.5)^7 / (3 * rho^(3/2))) * N^2 / |K|
        # Geometric series over folding rounds: sum N_i^2 <= N^2 / (1 - k_fold^-2)
        geom2 = 1.0 / (1.0 - 1.0 / (k_fold * k_fold))
        log2_num = (
            7.0 * math.log2(m + 0.5)
            - math.log2(3.0)
            + 1.5 * log_b
            + 2.0 * log2_n
            + math.log2(geom2)
        )
        log2_eps = log2_num - log2_k - cfg.commit_pow_bits
        return max(0.0, -log2_eps)

    if regime == "johnson_tight":
        # Tight linear-N / DKT26 Johnson / MCA bound:
        # CA term: ((m+0.5)^3 / rho) * N * geom / |K|
        # OOD list collision term (WHIR/STIR): L(m)^2 * d / |K|, L(m) = (m+0.5)/sqrt(rho)
        geom = k_fold / (k_fold - 1.0)
        log2_ca = (
            3.0 * math.log2(m + 0.5)
            + float(log_b)
            + log2_n
            + math.log2(geom)
            - log2_k
        )
        # Degree d = N * rho = 2^(log2_n - log_b)
        log2_d = log2_n - float(log_b)
        log2_list = math.log2(m + 0.5) + 0.5 * log_b
        if cfg.protocol in ("WHIR", "STIR"):
            # Pairwise OOD list collision ~ L^2 * d / |K|
            log2_ood = 2.0 * log2_list + log2_d - log2_k
        else:
            # DEEP-FRI OOD check ~ L * d / |K|
            log2_ood = log2_list + log2_d - log2_k
        # Union bound: eps_total = eps_ca + eps_ood
        max_log = max(log2_ca, log2_ood)
        log2_eps = (
            max_log
            + math.log2(1.0 + 2.0 ** (min(log2_ca, log2_ood) - max_log))
            - cfg.commit_pow_bits
        )
        return max(0.0, -log2_eps)

    raise ValueError(f"Unknown commit regime: {regime}")


def optimize_johnson_m(
    cfg: DeployedPCSConfig,
    commit_regime: str,
    schedule: tuple[tuple[int, int], ...] | None = None,
    query_pow_bits: int | None = None,
) -> dict[str, float]:
    """Jointly optimize integer Johnson parameter m >= 3 to maximize
    min(s_query(m), s_commit(m)).
    """
    sched = cfg.effective_schedule if schedule is None else schedule
    q_pow = cfg.query_pow_bits if query_pow_bits is None else query_pow_bits
    best_total = -1.0
    best_m = 3
    best_q = 0.0
    best_c = 0.0
    for m in range(3, 257):
        sq = _schedule_query_bits(sched, q_pow, "johnson_finite_m", m=float(m))
        sc = _commit_phase_bits(cfg, commit_regime, m=float(m))
        tot = min(sq, sc)
        if tot > best_total:
            best_total = tot
            best_m = m
            best_q = sq
            best_c = sc
    return {
        "m_opt": best_m,
        "query_bits": round(best_q, 2),
        "commit_bits": round(best_c, 2),
        "total_bits": round(best_total, 2),
    }


def merkle_proof_kb(cfg: DeployedPCSConfig, num_queries: int) -> float:
    """Estimate FRI/STIR/WHIR Merkle query authentication path size in kilobytes (kB).

    Each query opens cosets along the folding tree with 32-byte hash siblings.
    """
    depth = max(1, cfg.log2_domain_n - int(math.log2(cfg.folding_factor)))
    # Approximate sibling digests + leaf field elements per query (conservative Merkle model)
    bytes_per_query = depth * 32 + cfg.folding_factor * 16
    return round((num_queries * bytes_per_query) / 1024.0, 2)


def _queries_needed_for_target(
    cfg: DeployedPCSConfig,
    target_bits: int,
    regime: str,
    m_fixed: float | None = None,
) -> int:
    """Compute exact minimum total queries needed to reach target_bits query soundness
    with current query_pow_bits (proportionally scaling STIR/WHIR round schedules).
    """
    rem = max(0.0, target_bits - cfg.query_pow_bits)
    if rem == 0.0:
        return 0
    if cfg.round_schedule is None:
        bps = query_bits_per_sample(cfg.log_blowup, regime, m=m_fixed)
        if bps <= 0.0:
            return 10**9
        return int(math.ceil(rem / bps))
    # For STIR/WHIR: scale round schedule proportionally via smallest integer multiplier / search
    base_sched = cfg.round_schedule
    base_bits_per_q = (
        sum(q * query_bits_per_sample(lb, regime, m=m_fixed) for lb, q in base_sched)
        / cfg.num_queries
    )
    if base_bits_per_q <= 0.0:
        return 10**9
    return int(math.ceil(rem / base_bits_per_q))


def _optimize_repricing_for_target(
    cfg: DeployedPCSConfig,
    target_bits: int,
    commit_regime: str = "johnson_tight",
) -> dict[str, Any]:
    """Pareto-optimal (m*, q*, commit_pow*) restoration for target_bits provable Johnson soundness.

    Finds:
      1. Zero/min-commit-PoW operating point: minimizes commit_pow_bits first (with a modest
         query overhead cap: <= 1.25x asymptotic Johnson queries), then minimizes total queries.
      2. Also reports exact queries at asymptotic Johnson (m -> inf) and UDR, plus PoW-only
         requirement if q is held fixed.
    """
    q_asymp = _queries_needed_for_target(cfg, target_bits, "johnson_asymptotic")
    q_udr = _queries_needed_for_target(cfg, target_bits, "udr")

    best_key: tuple[int, int, int] | None = None
    best_tuple: tuple[int, int, int, float] | None = None
    max_q_allowed = int(math.ceil(1.30 * max(1, q_asymp)))

    for m in range(3, 129):
        q_m = _queries_needed_for_target(cfg, target_bits, "johnson_finite_m", m_fixed=float(m))
        if q_m > max_q_allowed:
            continue
        c_bits = _commit_phase_bits(cfg, commit_regime, m=float(m))
        c_pow = max(0, int(math.ceil(target_bits - c_bits)))
        # Primary objective: minimize commit_pow_bits; secondary: minimize q_m
        key = (c_pow, q_m, m)
        if best_key is None or key < best_key:
            best_key = key
            best_tuple = (m, q_m, c_pow, c_bits)

    assert best_tuple is not None
    m_star, q_star, c_pow_star, c_bits_star = best_tuple

    # Minimum extension degree e for 0 commit PoW at m = 8 (tight linear-N Johnson)
    base_bits = cfg.field_ext_bits / cfg.ext_degree
    min_ext_deg = cfg.ext_degree
    while min_ext_deg <= 8:
        test_cfg = DeployedPCSConfig(
            **{
                **cfg.__dict__,
                "ext_degree": min_ext_deg,
                "field_ext_bits": min_ext_deg * base_bits,
            }
        )
        if _commit_phase_bits(test_cfg, commit_regime, m=8.0) >= float(target_bits):
            break
        min_ext_deg += 1

    # Also compute minimum extension degree allowing <= 16 bits commit PoW
    min_ext_deg_pow16 = cfg.ext_degree
    while min_ext_deg_pow16 <= 8:
        test_cfg = DeployedPCSConfig(
            **{
                **cfg.__dict__,
                "ext_degree": min_ext_deg_pow16,
                "field_ext_bits": min_ext_deg_pow16 * base_bits,
                "commit_pow_bits": 16,
            }
        )
        if _commit_phase_bits(test_cfg, commit_regime, m=8.0) >= float(target_bits):
            break
        min_ext_deg_pow16 += 1

    j_asymp_no_pow = _schedule_query_bits(cfg.effective_schedule, 0, "johnson_asymptotic")
    pow_if_q_fixed = max(0, int(math.ceil(target_bits - j_asymp_no_pow)))

    return {
        "m_star": m_star,
        "queries_johnson_asymp": q_asymp,
        "queries_johnson_finite_m": q_star,
        "delta_queries_finite_m": max(0, q_star - cfg.num_queries),
        "query_multiplier_finite_m": round(q_star / cfg.num_queries, 2),
        "queries_udr": q_udr,
        "pow_bits_if_q_fixed": pow_if_q_fixed,
        "pow_only_feasible": pow_if_q_fixed <= 28,
        "commit_bits_at_m_star": round(c_bits_star, 2),
        "commit_pow_bits_needed_tight": c_pow_star,
        "min_ext_degree_no_commit_pow": min_ext_deg,
        "min_ext_degree_with_16b_commit_pow": min_ext_deg_pow16,
        "merkle_proof_kb_orig": merkle_proof_kb(cfg, cfg.num_queries),
        "merkle_proof_kb_rebased": merkle_proof_kb(cfg, q_star),
    }


def evaluate_config(cfg: DeployedPCSConfig) -> dict[str, Any]:
    """Compute complete pre- and post-Crites-Stewart soundness repricing for one PCS config."""
    sched = cfg.effective_schedule

    cap_query = _schedule_query_bits(sched, cfg.query_pow_bits, "capacity")
    cap_commit = _commit_phase_bits(cfg, "capacity")
    cap_total = min(cap_query, cap_commit)

    j_asymp_query = _schedule_query_bits(sched, cfg.query_pow_bits, "johnson_asymptotic")
    j_tight = optimize_johnson_m(cfg, "johnson_tight")
    j_bciks = optimize_johnson_m(cfg, "johnson_bciks")

    udr_query = _schedule_query_bits(sched, cfg.query_pow_bits, "udr")
    udr_commit = _commit_phase_bits(cfg, "udr")
    udr_total = min(udr_query, udr_commit)

    restore_100b = _optimize_repricing_for_target(cfg, 100, "johnson_tight")
    restore_128b = _optimize_repricing_for_target(cfg, 128, "johnson_tight")

    return {
        "name": cfg.name,
        "protocol": cfg.protocol,
        "system": cfg.system,
        "field_name": cfg.field_name,
        "ext_degree": cfg.ext_degree,
        "field_ext_bits": round(cfg.field_ext_bits, 2),
        "log2_domain_n": cfg.log2_domain_n,
        "log_blowup": cfg.log_blowup,
        "rho0": cfg.rho0,
        "num_queries": cfg.num_queries,
        "query_pow_bits": cfg.query_pow_bits,
        "claimed_security_bits": cfg.claimed_security_bits,
        "capacity_query_bits": round(cap_query, 2),
        "capacity_commit_bits": round(cap_commit, 2),
        "capacity_total_bits": round(cap_total, 2),
        "johnson_asymp_query_bits": round(j_asymp_query, 2),
        "johnson_tight_opt": j_tight,
        "johnson_bciks_opt": j_bciks,
        "udr_query_bits": round(udr_query, 2),
        "udr_commit_bits": round(udr_commit, 2),
        "udr_total_bits": round(udr_total, 2),
        "soundness_drop_cap_to_j_asymp": round(cap_query - j_asymp_query, 2),
        "soundness_drop_cap_to_j_tight": round(cap_total - j_tight["total_bits"], 2),
        "soundness_drop_cap_to_udr": round(cap_total - udr_total, 2),
        "restore_100b": restore_100b,
        "restore_128b": restore_128b,
        "notes": cfg.notes,
    }


def run_soundness_repricing(
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full soundness repricing across all deployed configs + rate comparison table."""
    configs_out = [evaluate_config(cfg) for cfg in DEPLOYED_CONFIGS]

    # Rate-by-rate exact per-query bits table
    rate_table = []
    for lb in (1, 2, 3, 4, 5):
        rho = 2.0 ** (-lb)
        b_cap = query_bits_per_sample(lb, "capacity")
        b_j = query_bits_per_sample(lb, "johnson_asymptotic")
        b_j16 = query_bits_per_sample(lb, "johnson_finite_m", m=16.0)
        b_udr = query_bits_per_sample(lb, "udr")
        rate_table.append(
            {
                "log_blowup": lb,
                "blowup": 1 << lb,
                "rho": rho,
                "bits_per_query_capacity": round(b_cap, 4),
                "bits_per_query_johnson_asymp": round(b_j, 4),
                "bits_per_query_johnson_m16": round(b_j16, 4),
                "bits_per_query_udr": round(b_udr, 4),
                "query_inflation_cap_to_j_asymp": round(b_cap / b_j, 4),
                "query_inflation_cap_to_j_m16": round(b_cap / b_j16, 4),
                "query_inflation_cap_to_udr": round(b_cap / b_udr, 4),
            }
        )

    # Summary statistics
    drops_j_tight = [r["soundness_drop_cap_to_j_tight"] for r in configs_out]
    below_80_j_tight = [
        r["name"] for r in configs_out if r["johnson_tight_opt"]["total_bits"] < 80.0
    ]
    below_100_j_tight = [
        r["name"] for r in configs_out if r["johnson_tight_opt"]["total_bits"] < 100.0
    ]
    need_ext_upgrade_128 = [
        r["name"]
        for r in configs_out
        if r["restore_128b"]["min_ext_degree_no_commit_pow"] > r["ext_degree"]
    ]

    result = {
        "experiment": "pcs_soundness_repricing",
        "rate_per_query_table": rate_table,
        "deployed_configs": configs_out,
        "summary": {
            "num_configs": len(configs_out),
            "min_drop_cap_to_j_tight_bits": round(min(drops_j_tight), 2),
            "max_drop_cap_to_j_tight_bits": round(max(drops_j_tight), 2),
            "mean_drop_cap_to_j_tight_bits": round(
                sum(drops_j_tight) / len(drops_j_tight), 2
            ),
            "configs_below_80b_provable_johnson_tight": below_80_j_tight,
            "configs_below_100b_provable_johnson_tight": below_100_j_tight,
            "configs_requiring_ext_upgrade_for_128b_no_commit_pow": need_ext_upgrade_128,
        },
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")

    return result


if __name__ == "__main__":
    out_file = Path("results/pcs_soundness_repricing.json")
    res = run_soundness_repricing(out_file)
    print(f"Wrote {out_file}")
    print("\n=== Deployed zkVM & PCS Concrete Soundness Repricing ===")
    hdr = (
        f"{'Config':28s} {'Proto':10s} {'b':>2s} {'q':>3s} {'pow':>3s} | "
        f"{'Cap':>5s} {'J_q':>5s} {'J_t':>5s} {'J_B':>5s} {'UDR':>5s} | "
        f"{'q100':>4s} {'q128':>4s} {'e128':>4s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in res["deployed_configs"]:
        print(
            f"{r['name']:28s} {r['protocol']:10s} {1<<r['log_blowup']:2d} "
            f"{r['num_queries']:3d} {r['query_pow_bits']:3d} | "
            f"{r['capacity_total_bits']:5.1f} {r['johnson_asymp_query_bits']:5.1f} "
            f"{r['johnson_tight_opt']['total_bits']:5.1f} "
            f"{r['johnson_bciks_opt']['total_bits']:5.1f} "
            f"{r['udr_total_bits']:5.1f} | "
            f"{r['restore_100b']['queries_johnson_finite_m']:4d} "
            f"{r['restore_128b']['queries_johnson_finite_m']:4d} "
            f"{r['restore_128b']['min_ext_degree_no_commit_pow']:4d}"
        )
