"""Automated ablation ladder & multi-round hill climbing for APEX-SIQS."""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from research.factoring.apex_siqs import (
    APEX_V0_CONFIG,
    ApexSIQSConfig,
    apex_siqs_solve,
)
from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
DEV_SEED = 20261126


def build_dev_suite(bit_lengths: tuple[int, ...], per_bits: int = 5, seed: int = DEV_SEED) -> dict[int, list[dict[str, int]]]:
    """Generate deterministic dev semiprime suite (strictly isolated from held-out suite)."""
    rng = random.Random(seed)
    suite: dict[int, list[dict[str, int]]] = {}
    for b in bit_lengths:
        cases = []
        for idx in range(per_bits):
            n, p, q = generate_balanced_semiprime(b, rng)
            cases.append({"bits": b, "idx": idx, "n": n, "p": p, "q": q})
        suite[b] = cases
    return suite


def evaluate_config(
    cfg: ApexSIQSConfig,
    suite: dict[int, list[dict[str, int]]],
    weights: tuple[float, ...],
    timeout_s: float = 6.0,
) -> dict[str, Any]:
    """Evaluate one ApexSIQSConfig on `suite` and return weighted geometric-mean score & telemetry."""
    bit_lengths = tuple(suite.keys())
    assert len(bit_lengths) == len(weights)

    per_bit_times: dict[str, list[float]] = {}
    per_bit_median_ms: dict[str, float] = {}
    per_bit_mean_ms: dict[str, float] = {}
    per_bit_geom_s: list[float] = []
    solved_count = 0
    total_count = 0

    for b in bit_lengths:
        times_s: list[float] = []
        for item in suite[b]:
            total_count += 1
            res = apex_siqs_solve(item["n"], timeout_s=timeout_s, config=cfg)
            if res.solved and res.factors is not None and verify_factorization(item["n"], res.factors):
                solved_count += 1
                t_val = max(res.elapsed_s, 1e-5)
            else:
                t_val = 100.0 * timeout_s  # heavy penalty for any failure/timeout
            times_s.append(t_val)

        per_bit_times[str(b)] = times_s
        per_bit_median_ms[str(b)] = statistics.median(times_s) * 1000.0
        per_bit_mean_ms[str(b)] = statistics.fmean(times_s) * 1000.0
        per_bit_geom_s.append(math.exp(sum(math.log(t) for t in times_s) / len(times_s)))

    log_score = sum(w * math.log(g) for w, g in zip(weights, per_bit_geom_s))
    score_s = math.exp(log_score)
    return {
        "score_s": score_s,
        "solved_count": solved_count,
        "total_count": total_count,
        "per_bit_median_ms": per_bit_median_ms,
        "per_bit_mean_ms": per_bit_mean_ms,
        "config": asdict(cfg),
    }


def _config_key(cfg: ApexSIQSConfig) -> tuple[Any, ...]:
    return tuple(sorted(asdict(cfg).items()))


def run_ablation_ladder(
    suite: dict[int, list[dict[str, int]]],
    weights: tuple[float, ...],
    timeout_s: float = 6.0,
) -> tuple[list[dict[str, Any]], ApexSIQSConfig]:
    """Phase A: measure cumulative impact of each algorithmic innovation from v0."""
    steps: list[tuple[str, ApexSIQSConfig]] = []
    cur = APEX_V0_CONFIG
    steps.append(("v0_baseline", cur))

    cur = replace(cur, use_multiplier=True)
    steps.append(("+ks_multiplier", cur))

    cur = replace(cur, num_segments=8)
    steps.append(("+segmented_thresh", cur))

    cur = replace(cur, small_prime_skip=31)
    steps.append(("+small_skip_31", cur))

    cur = replace(cur, vectorized_td=True)
    steps.append(("+vectorized_td", cur))

    cur = replace(cur, use_1lp=True)
    steps.append(("+1lp_cycle_graph", cur))

    cur = replace(cur, use_2lp=True)
    steps.append(("+2lp_cycle_graph", cur))

    cur = replace(cur, use_sge=True)
    steps.append(("+sge_linalg", cur))

    history: list[dict[str, Any]] = []
    best_cfg = cur
    best_score = float("inf")
    v0_score = None

    print("\n=== Phase A: Component Ablation Ladder (apex_siqs_py) ===")
    for idx, (label, cfg) in enumerate(steps):
        ev = evaluate_config(cfg, suite, weights, timeout_s=timeout_s)
        if v0_score is None:
            v0_score = ev["score_s"]
        if ev["solved_count"] == ev["total_count"] and ev["score_s"] < best_score:
            best_score = ev["score_s"]
            best_cfg = cfg
        entry = {
            "step": idx,
            "phase": "phase_a_ablation",
            "label": label,
            "accepted": ev["score_s"] <= best_score,
            "speedup_vs_v0": v0_score / ev["score_s"],
            **ev,
        }
        history.append(entry)
        meds = " | ".join(f"{b}b:{ev['per_bit_median_ms'][str(b)]:.1f}ms" for b in suite)
        print(
            f"  [{idx:2d}] {label:20s}  score={ev['score_s']*1000:7.2f}ms  "
            f"x{entry['speedup_vs_v0']:.2f}  ({meds})"
        )
    return history, best_cfg


def run_hill_climb_search(
    start_cfg: ApexSIQSConfig,
    suite: dict[int, list[dict[str, int]]],
    weights: tuple[float, ...],
    param_grids: dict[str, list[Any]],
    phase_name: str,
    n_random_trials: int = 12,
    rng_seed: int = 42,
    timeout_s: float = 6.0,
    start_step_idx: int = 0,
) -> tuple[list[dict[str, Any]], ApexSIQSConfig, dict[str, Any]]:
    """Run coordinate sweeps + randomized multi-parameter hill-climb perturbations."""
    rng = random.Random(rng_seed)
    cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    history: list[dict[str, Any]] = []

    def _eval_cached(cfg: ApexSIQSConfig) -> dict[str, Any]:
        key = _config_key(cfg)
        if key in cache:
            return cache[key]
        ev = evaluate_config(cfg, suite, weights, timeout_s=timeout_s)
        cache[key] = ev
        return ev

    best_cfg = start_cfg
    best_ev = _eval_cached(best_cfg)
    best_score = best_ev["score_s"]
    step_idx = start_step_idx

    history.append({
        "step": step_idx,
        "phase": f"{phase_name}_init",
        "label": "init",
        "accepted": True,
        **best_ev,
    })
    step_idx += 1

    # Coordinate sweeps (2 passes; Sweep 1 tests wider grid, Sweep 2 refines neighbors)
    for sweep in (1, 2):
        improved_in_sweep = False
        for param_name, grid in param_grids.items():
            cur_val = getattr(best_cfg, param_name)
            # In sweep 2, focus on values adjacent to current optimum in grid
            if sweep == 2 and cur_val in grid:
                pos = grid.index(cur_val)
                candidates = [grid[i] for i in (pos - 1, pos + 1) if 0 <= i < len(grid)]
            else:
                candidates = [v for v in grid if v != cur_val]

            for cand_val in candidates:
                cand_cfg = replace(best_cfg, **{param_name: cand_val})
                if _config_key(cand_cfg) in cache:
                    continue
                ev = _eval_cached(cand_cfg)
                accepted = (
                    ev["solved_count"] == ev["total_count"]
                    and ev["score_s"] < best_score * 0.998
                )
                if accepted:
                    best_score = ev["score_s"]
                    best_cfg = cand_cfg
                    best_ev = ev
                    improved_in_sweep = True
                history.append({
                    "step": step_idx,
                    "phase": f"{phase_name}_coord_s{sweep}",
                    "label": f"{param_name}={cand_val}",
                    "accepted": accepted,
                    **ev,
                })
                tag = "ACCEPT *" if accepted else "reject  "
                meds = " | ".join(f"{b}b:{ev['per_bit_median_ms'][str(b)]:.1f}ms" for b in suite)
                print(
                    f"  [{step_idx:2d}] s{sweep} {param_name}={str(cand_val):<7s} {tag} "
                    f"score={ev['score_s']*1000:7.2f}ms  best={best_score*1000:7.2f}ms  ({meds})"
                )
                step_idx += 1
        if sweep == 1 and not improved_in_sweep:
            break

    # Randomized multi-parameter perturbations (2-3 simultaneous mutations around best_cfg)
    param_names = list(param_grids.keys())
    for r_idx in range(n_random_trials):
        k_mut = rng.choice((2, 3))
        chosen_params = rng.sample(param_names, min(k_mut, len(param_names)))
        muts: dict[str, Any] = {}
        desc_parts = []
        for pname in chosen_params:
            vals = [v for v in param_grids[pname] if v != getattr(best_cfg, pname)]
            if vals:
                pick = rng.choice(vals)
                muts[pname] = pick
                desc_parts.append(f"{pname}={pick}")
        if not muts:
            continue
        cand_cfg = replace(best_cfg, **muts)
        if _config_key(cand_cfg) in cache:
            continue
        ev = _eval_cached(cand_cfg)
        accepted = (
            ev["solved_count"] == ev["total_count"]
            and ev["score_s"] < best_score * 0.998
        )
        if accepted:
            best_score = ev["score_s"]
            best_cfg = cand_cfg
            best_ev = ev
        history.append({
            "step": step_idx,
            "phase": f"{phase_name}_rand",
            "label": ",".join(desc_parts),
            "accepted": accepted,
            **ev,
        })
        tag = "ACCEPT *" if accepted else "reject  "
        print(
            f"  [{step_idx:2d}] rand({','.join(desc_parts)}) {tag} "
            f"score={ev['score_s']*1000:7.2f}ms  best={best_score*1000:7.2f}ms"
        )
        step_idx += 1

    return history, best_cfg, best_ev


def main() -> None:
    t_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Phases A & B on pure Python+NumPy APEX-SIQS
    dev_suite_py = build_dev_suite((64, 80, 96, 112), per_bits=5, seed=DEV_SEED)
    weights_py = (0.10, 0.20, 0.35, 0.35)

    ablation_hist, phase_a_best = run_ablation_ladder(dev_suite_py, weights_py, timeout_s=6.0)

    py_param_grids: dict[str, list[Any]] = {
        "fb_scale": [0.055, 0.070, 0.085, 0.105],
        "fb_exp": [0.47, 0.50, 0.52],
        "sieve_scale": [14.0, 20.0, 28.0, 42.0],
        "sieve_exp": [0.36, 0.40, 0.43],
        "threshold_fudge": [-3.0, -2.0, -1.0, 0.0, 1.5, 3.0],
        "small_prime_skip": [13, 23, 31, 47, 67],
        "num_segments": [4, 8, 12, 16],
        "lp1_mult": [15.0, 30.0, 60.0],
        "lp2_mult": [150.0, 400.0, 1200.0],
        "ks_pen": [0.35, 0.50, 0.70, 0.90],
        "ks_max_k": [41, 83, 109],
        "oversampling": [4, 8, 14],
    }

    print("\n=== Phase B: Coordinate + Randomized Hill-Climb (apex_siqs_py) ===")
    hc_py_hist, py_champion, py_champ_ev = run_hill_climb_search(
        start_cfg=phase_a_best,
        suite=dev_suite_py,
        weights=weights_py,
        param_grids=py_param_grids,
        phase_name="phase_b_py",
        n_random_trials=12,
        rng_seed=2026,
        timeout_s=6.0,
        start_step_idx=len(ablation_hist),
    )

    v0_score = ablation_hist[0]["score_s"]
    py_payload = {
        "schema_version": "factoring_hillclimb.v1",
        "backend": "numpy",
        "dev_seed": DEV_SEED,
        "dev_bits": [64, 80, 96, 112],
        "weights": list(weights_py),
        "v0_score_s": v0_score,
        "phase_a_best_score_s": ablation_hist[-1]["score_s"],
        "champion_score_s": py_champ_ev["score_s"],
        "speedup_vs_v0": v0_score / py_champ_ev["score_s"],
        "speedup_phase_b_vs_a": ablation_hist[-1]["score_s"] / py_champ_ev["score_s"],
        "champion_config": asdict(py_champion),
        "champion_eval": py_champ_ev,
        "ablation_history": ablation_hist,
        "hillclimb_history": hc_py_hist,
    }
    py_out = RESULTS_DIR / "factoring_hillclimb_py.json"
    py_out.write_text(json.dumps(py_payload, indent=2))
    print(
        f"\nSaved {py_out}: v0={v0_score*1000:.2f}ms -> PhaseA={ablation_hist[-1]['score_s']*1000:.2f}ms "
        f"-> PhaseB Champion={py_champ_ev['score_s']*1000:.2f}ms (x{py_payload['speedup_vs_v0']:.2f} vs v0)"
    )

    # Phase C: Native L1-cache-blocked C99 sieve hill-climb on [80, 96, 112, 128] bits
    dev_suite_nat = build_dev_suite((80, 96, 112, 128), per_bits=5, seed=DEV_SEED + 1)
    weights_nat = (0.10, 0.20, 0.35, 0.35)
    nat_start = replace(py_champion, backend="native")
    nat_param_grids: dict[str, list[Any]] = {
        "block_size": [8192, 16384, 32768, 65536],
        "fb_scale": [0.045, 0.060, 0.075, 0.095],
        "fb_exp": [0.47, 0.50, 0.52],
        "sieve_scale": [18.0, 28.0, 42.0, 64.0],
        "sieve_exp": [0.36, 0.40, 0.43],
        "small_prime_skip": [13, 23, 31, 47],
        "threshold_fudge": [-2.5, -1.5, -0.5, 0.5, 2.0],
        "lp1_mult": [20.0, 40.0, 80.0],
        "lp2_mult": [200.0, 600.0, 1600.0],
        "ks_pen": [0.35, 0.50, 0.75],
        "oversampling": [4, 8, 12],
    }

    print("\n=== Phase C: Native C99 Sieve Hill-Climb (apex_siqs_native, 80-128b) ===")
    hc_nat_hist, nat_champion, nat_champ_ev = run_hill_climb_search(
        start_cfg=nat_start,
        suite=dev_suite_nat,
        weights=weights_nat,
        param_grids=nat_param_grids,
        phase_name="phase_c_native",
        n_random_trials=10,
        rng_seed=4040,
        timeout_s=6.0,
        start_step_idx=0,
    )

    nat_init_score = hc_nat_hist[0]["score_s"]
    nat_payload = {
        "schema_version": "factoring_hillclimb.v1",
        "backend": "native",
        "dev_seed": DEV_SEED + 1,
        "dev_bits": [80, 96, 112, 128],
        "weights": list(weights_nat),
        "init_score_s": nat_init_score,
        "champion_score_s": nat_champ_ev["score_s"],
        "speedup_vs_init": nat_init_score / nat_champ_ev["score_s"],
        "champion_config": asdict(nat_champion),
        "champion_eval": nat_champ_ev,
        "hillclimb_history": hc_nat_hist,
    }
    nat_out = RESULTS_DIR / "factoring_hillclimb_native.json"
    nat_out.write_text(json.dumps(nat_payload, indent=2))
    print(
        f"\nSaved {nat_out}: init={nat_init_score*1000:.2f}ms -> Champion={nat_champ_ev['score_s']*1000:.2f}ms "
        f"(x{nat_payload['speedup_vs_init']:.2f} vs init)"
    )
    print(f"Total hill-climb runtime: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
