"""Strictly held-out factoring benchmark, extrapolation stress test, and scaling fits."""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from research.factoring.apex_siqs import (
    APEX_NATIVE_DEFAULT_CONFIG,
    APEX_PY_DEFAULT_CONFIG,
    ApexSIQSConfig,
    apex_siqs_native,
    apex_siqs_py,
    apex_siqs_v0,
)
from research.factoring.baselines import (
    ecm_montgomery,
    pollard_pm1,
    pollard_rho_brent,
    qs_basic,
    schnorr_lattice,
    squfof,
    sympy_factorint,
)
from research.factoring.math_utils import (
    FactorResult,
    generate_balanced_semiprime,
    generate_structured_cases,
    verify_factorization,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
HELDOUT_SEED = 99991


def _load_champion_config(path: Path, fallback: ApexSIQSConfig) -> tuple[ApexSIQSConfig, str]:
    if path.exists():
        data = json.loads(path.read_text())
        cfg_dict = data.get("champion_config")
        if isinstance(cfg_dict, dict):
            return ApexSIQSConfig(**cfg_dict), f"loaded:{path.name}"
    return fallback, "default"


def _fit_ols(xs: list[float], ys: list[float]) -> dict[str, float] | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-18:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (sse / sst) if sst > 1e-18 else 1.0
    return {"intercept": intercept, "slope": slope, "r2": r2}


def _summarize_cell(runs: list[dict[str, Any]]) -> dict[str, Any]:
    solved_times = [r["elapsed_ms"] for r in runs if r["solved"]]
    solved_n = len(solved_times)
    total_n = len(runs)
    out: dict[str, Any] = {
        "solved": solved_n,
        "total": total_n,
        "median_ms": statistics.median(solved_times) if solved_times else None,
        "mean_ms": statistics.fmean(solved_times) if solved_times else None,
        "min_ms": min(solved_times) if solved_times else None,
        "max_ms": max(solved_times) if solved_times else None,
        "runs": runs,
    }
    # Aggregate stage breakdown if present
    stage_keys = [
        "t_setup",
        "t_sieve",
        "t_trial_div",
        "t_2lp_split",
        "t_linalg",
        "n_polys",
        "n_a_polys",
        "n_survivors",
        "n_full_direct",
        "n_1lp_cycles",
        "n_2lp_cycles",
        "fb_size",
        "sieve_M",
        "k",
        "smooth_hit_rate",
        "lll_calls",
        "candidates_tested",
        "relations_found",
    ]
    solved_stats = [r["stats"] for r in runs if r["solved"] and r.get("stats")]
    stats_source = solved_stats if solved_stats else [r["stats"] for r in runs if r.get("stats")]
    if stats_source:
        stage_meds: dict[str, float] = {}
        for sk in stage_keys:
            vals = [float(st[sk]) for st in stats_source if sk in st]
            if vals:
                stage_meds[sk] = statistics.median(vals)
        if stage_meds:
            out["median_stats"] = stage_meds
    return out


def _run_case(fn: Callable[[int, float], FactorResult], n: int, timeout_s: float) -> dict[str, Any]:
    res = fn(n, timeout_s)
    verified = bool(res.solved and res.factors is not None and verify_factorization(n, res.factors))
    if res.solved and not verified:
        raise AssertionError(f"{res.algorithm} produced invalid factorization for {n}: {res.factors}")
    stats = dict(res.stats)
    stats.pop("config", None)
    return {
        "n_bits": n.bit_length(),
        "n_digits": len(str(n)),
        "solved": verified,
        "timed_out": res.timed_out,
        "elapsed_ms": res.elapsed_s * 1000.0,
        "stats": stats,
    }


def main() -> None:
    t0_all = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    py_cfg, py_src = _load_champion_config(RESULTS_DIR / "factoring_hillclimb_py.json", APEX_PY_DEFAULT_CONFIG)
    nat_cfg, nat_src = _load_champion_config(RESULTS_DIR / "factoring_hillclimb_native.json", APEX_NATIVE_DEFAULT_CONFIG)
    print(f"Loaded champions: py={py_src}, native={nat_src}")

    # Build deterministic strictly held-out semiprime suites
    rng = random.Random(HELDOUT_SEED)
    primary_bits = [48, 64, 80, 96, 112, 128]
    primary_suite: dict[int, list[dict[str, int]]] = {}
    for b in primary_bits:
        primary_suite[b] = []
        for idx in range(5):
            n, p, q = generate_balanced_semiprime(b, rng)
            primary_suite[b].append({"bits": b, "idx": idx, "n": n, "p": p, "q": q})

    extrap_suite: dict[int, list[dict[str, int]]] = {}
    for b in (144, 160):
        extrap_suite[b] = []
        for idx in range(3):
            n, p, q = generate_balanced_semiprime(b, rng)
            extrap_suite[b].append({"bits": b, "idx": idx, "n": n, "p": p, "q": q})
    probe_176 = []
    for idx in range(2):
        n, p, q = generate_balanced_semiprime(176, rng)
        probe_176.append({"bits": 176, "idx": idx, "n": n, "p": p, "q": q})

    algorithms: list[tuple[str, Callable[[int, float], FactorResult]]] = [
        ("pollard_rho_brent", pollard_rho_brent),
        ("pollard_pm1", pollard_pm1),
        ("squfof", squfof),
        ("ecm_montgomery", ecm_montgomery),
        ("qs_basic", qs_basic),
        ("schnorr_lattice", schnorr_lattice),
        ("sympy_factorint", sympy_factorint),
        ("apex_siqs_v0", apex_siqs_v0),
        ("apex_siqs_py", lambda n, t: apex_siqs_py(n, timeout_s=t, config=py_cfg)),
        ("apex_siqs_native", lambda n, t: apex_siqs_native(n, timeout_s=t, config=nat_cfg)),
    ]

    primary_results: dict[str, dict[str, Any]] = {name: {} for name, _ in algorithms}
    cliff_hit: dict[str, bool] = {name: False for name, _ in algorithms}

    print("\n=== Held-Out Balanced Semiprimes (48–128 bit, seed=99991, timeout=10s) ===")
    for b in primary_bits:
        print(f"\n--- {b}-bit ---")
        for name, fn in algorithms:
            if cliff_hit[name]:
                primary_results[name][str(b)] = {
                    "solved": 0,
                    "total": len(primary_suite[b]),
                    "median_ms": None,
                    "skipped_after_cliff": True,
                }
                print(f"  {name:18s}: skipped (0 solved at smaller bit-length)")
                continue
            runs = [_run_case(fn, item["n"], timeout_s=10.0) for item in primary_suite[b]]
            cell = _summarize_cell(runs)
            primary_results[name][str(b)] = cell
            if cell["solved"] == 0:
                cliff_hit[name] = True
            med_str = f"{cell['median_ms']:8.2f} ms" if cell["median_ms"] is not None else "    TIMEOUT"
            print(f"  {name:18s}: {cell['solved']}/{cell['total']}  med={med_str}")

    # Dedicated Schnorr smoothness-cliff diagnostic across 28, 32, 40, 48 bits
    rng_lat = random.Random(HELDOUT_SEED + 7)
    schnorr_probe: dict[str, Any] = {}
    print("\n=== Schnorr Lattice Smoothness-Cliff Probe (28–48 bit, timeout=4s) ===")
    for b in (28, 32, 40, 48):
        cases_b = [generate_balanced_semiprime(b, rng_lat)[0] for _ in range(3)]
        runs = [_run_case(schnorr_lattice, n_val, timeout_s=4.0) for n_val in cases_b]
        cell = _summarize_cell(runs)
        schnorr_probe[str(b)] = cell
        hit = cell.get("median_stats", {}).get("smooth_hit_rate", 0.0)
        med_str = f"{cell['median_ms']:7.2f}ms" if cell["median_ms"] is not None else " TIMEOUT"
        print(f"  {b:2d}-bit: {cell['solved']}/{cell['total']}  med={med_str}  smooth_hit_rate={hit:.5f}")

    # Extrapolation Stress Test (144, 160, optional 176 bit)
    print("\n=== Extrapolation Stress Test (144–160+ bit, timeout=30s) ===")
    extrap_algos: list[tuple[str, Callable[[int, float], FactorResult], tuple[int, ...]]] = [
        ("sympy_factorint", sympy_factorint, (144,)),
        ("apex_siqs_py", lambda n, t: apex_siqs_py(n, timeout_s=t, config=py_cfg), (144, 160)),
        ("apex_siqs_native", lambda n, t: apex_siqs_native(n, timeout_s=t, config=nat_cfg), (144, 160)),
    ]
    extrap_results: dict[str, dict[str, Any]] = {name: {} for name, _, _ in extrap_algos}
    for b in (144, 160):
        print(f"\n--- {b}-bit extrapolation ---")
        for name, fn, bit_list in extrap_algos:
            if b not in bit_list:
                continue
            runs = [_run_case(fn, item["n"], timeout_s=30.0) for item in extrap_suite[b]]
            cell = _summarize_cell(runs)
            extrap_results[name][str(b)] = cell
            med_str = f"{cell['median_ms']:9.2f} ms" if cell["median_ms"] is not None else "    TIMEOUT"
            print(f"  {name:18s}: {cell['solved']}/{cell['total']}  med={med_str}")

    nat_160_med = extrap_results["apex_siqs_native"].get("160", {}).get("median_ms")
    if nat_160_med is not None and nat_160_med < 5000.0:
        print("\n--- 176-bit (53-digit) apex_siqs_native probe (timeout=45s) ---")
        runs_176 = [
            _run_case(lambda n, t: apex_siqs_native(n, timeout_s=t, config=nat_cfg), item["n"], timeout_s=45.0)
            for item in probe_176
        ]
        cell_176 = _summarize_cell(runs_176)
        extrap_results["apex_siqs_native"]["176"] = cell_176
        med_str = f"{cell_176['median_ms']:9.2f} ms" if cell_176["median_ms"] is not None else "    TIMEOUT"
        print(f"  apex_siqs_native  : {cell_176['solved']}/{cell_176['total']}  med={med_str}")

    # Structured Diagnostic Suite (never mixed into balanced leaderboard)
    structured_cases = generate_structured_cases(seed=HELDOUT_SEED)
    struct_algos: list[tuple[str, Callable[[int, float], FactorResult]]] = [
        ("pollard_rho_brent", pollard_rho_brent),
        ("pollard_pm1", pollard_pm1),
        ("ecm_montgomery", ecm_montgomery),
        ("sympy_factorint", sympy_factorint),
        ("apex_siqs_py", lambda n, t: apex_siqs_py(n, timeout_s=t, config=py_cfg)),
        ("apex_siqs_native", lambda n, t: apex_siqs_native(n, timeout_s=t, config=nat_cfg)),
    ]
    structured_results: list[dict[str, Any]] = []
    print("\n=== Structured Diagnostic Cases (separate from balanced semiprimes) ===")
    for sc in structured_cases:
        row: dict[str, Any] = {
            "category": sc["category"],
            "label": sc["label"],
            "bits": sc["bits"],
            "results": {},
        }
        parts = []
        for name, fn in struct_algos:
            r = _run_case(fn, sc["n"], timeout_s=10.0)
            row["results"][name] = r
            parts.append(f"{name}={'%.1fms' % r['elapsed_ms'] if r['solved'] else 'FAIL'}")
        structured_results.append(row)
        print(f"  {sc['label']:22s} ({sc['bits']}b): " + " | ".join(parts))

    # Empirical Scaling Fits (on >= 3 fully/majority-solved bit-lengths >= 64 bits where sieve/algo scales)
    scaling_fits: dict[str, Any] = {}
    for name, _ in algorithms:
        combined: dict[int, dict[str, Any]] = {}
        for b_str, cell in primary_results[name].items():
            combined[int(b_str)] = cell
        if name in extrap_results:
            for b_str, cell in extrap_results[name].items():
                combined[int(b_str)] = cell

        pts_b: list[float] = []
        pts_L: list[float] = []
        pts_log2t: list[float] = []
        pts_lnt: list[float] = []
        for b_val in sorted(combined):
            cell = combined[b_val]
            if cell.get("solved", 0) >= max(1, (cell.get("total", 1) + 1) // 2) and cell.get("median_ms"):
                t_sec = cell["median_ms"] / 1000.0
                ln_n = b_val * math.log(2.0)
                L_val = math.sqrt(ln_n * math.log(max(ln_n, 2.0)))
                pts_b.append(float(b_val))
                pts_L.append(L_val)
                pts_log2t.append(math.log2(t_sec))
                pts_lnt.append(math.log(t_sec))

        exp_fit = _fit_ols(pts_b, pts_log2t)
        l_fit = _fit_ols(pts_L, pts_lnt)
        if exp_fit is not None or l_fit is not None:
            scaling_fits[name] = {
                "bits_used": [int(x) for x in pts_b],
                "exp_log2t_vs_bits": exp_fit,
                "subexp_lnt_vs_L": l_fit,
            }

    payload = {
        "schema_version": "factoring_heldout.v1",
        "heldout_seed": HELDOUT_SEED,
        "configs": {
            "apex_siqs_py": asdict(py_cfg),
            "apex_siqs_native": asdict(nat_cfg),
            "py_source": py_src,
            "native_source": nat_src,
        },
        "primary_balanced": primary_results,
        "schnorr_probe": schnorr_probe,
        "extrapolation_balanced": extrap_results,
        "structured_diagnostics": structured_results,
        "scaling_fits": scaling_fits,
        "total_wall_s": time.perf_counter() - t0_all,
    }
    out_path = RESULTS_DIR / "factoring_heldout_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {out_path} in {payload['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
