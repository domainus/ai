"""Experiments & live RSA benchmarks for automated Boneh-Durfee shift-lattice discovery."""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

from research.factoring.bench_poly_boundary import _fit_ols
from research.factoring.boneh_durfee import (
    analytic_bd_k_mins,
    boneh_durfee_factor,
    generate_small_d_rsa,
    hill_climb_shift_profile,
    score_shift_profile,
    wiener_attack,
)
from research.factoring.math_utils import verify_factorization

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _verify_attack_result(rsa: dict[str, int | float], res: dict[str, Any], label: str) -> None:
    if not res.get("solved"):
        return
    p_found = int(res["factor"])
    n = int(rsa["n"])
    if p_found <= 1 or p_found >= n or n % p_found != 0:
        raise AssertionError(f"{label} returned invalid factor {p_found} for N={n}")
    q_found = n // p_found
    if not verify_factorization(n, {p_found: 1, q_found: 1}):
        raise AssertionError(f"{label} failed verify_factorization")


def _binary_search_max_delta(m: int, slack_key: str, eval_fn: Any) -> float:
    lo, hi = 0.20, 0.30
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if eval_fn(m, mid)[slack_key] > 0.0:
            lo = mid
        else:
            hi = mid
    return round(lo, 6)


def run_exp_a_discovery() -> dict[str, Any]:
    print("\n=== Exp A: Automated Shift-Lattice Discovery Curve & Grid ===")
    m_values = [3, 4, 5, 6, 7, 8, 10, 12, 16, 20]
    curves: list[dict[str, Any]] = []

    def eval_x_only(m_val: int, d: float) -> dict[str, Any]:
        return score_shift_profile(m_val, d, 512, [])

    def eval_full_hm(m_val: int, d: float) -> dict[str, Any]:
        return score_shift_profile(m_val, d, 512, list(range(1, m_val + 1)))

    def eval_analytic(m_val: int, d: float) -> dict[str, Any]:
        return score_shift_profile(m_val, d, 512, analytic_bd_k_mins(m_val, d))

    def eval_hill_climbed(m_val: int, d: float) -> dict[str, Any]:
        return hill_climb_shift_profile(m_val, d, 512)["best_eval"]

    for m_val in m_values:
        hc_ref = hill_climb_shift_profile(m_val, 0.265, 512)
        row = {
            "m": m_val,
            "x_only_asym_max": _binary_search_max_delta(m_val, "asymptotic_slack", eval_x_only),
            "x_only_finite_max": _binary_search_max_delta(m_val, "finite_slack", eval_x_only),
            "full_hm_asym_max": _binary_search_max_delta(m_val, "asymptotic_slack", eval_full_hm),
            "full_hm_finite_max": _binary_search_max_delta(m_val, "finite_slack", eval_full_hm),
            "analytic_asym_max": _binary_search_max_delta(m_val, "asymptotic_slack", eval_analytic),
            "analytic_finite_max": _binary_search_max_delta(m_val, "finite_slack", eval_analytic),
            "hill_climbed_asym_max": _binary_search_max_delta(m_val, "asymptotic_slack", eval_hill_climbed),
            "hill_climbed_finite_max": _binary_search_max_delta(m_val, "finite_slack", eval_hill_climbed),
            "ref_delta_0265": {
                "x_only": {
                    "dim": hc_ref["x_only_eval"]["dim"],
                    "finite_slack": hc_ref["x_only_eval"]["finite_slack"],
                    "k_mins": [],
                },
                "full_hm": {
                    "dim": hc_ref["full_hm_eval"]["dim"],
                    "finite_slack": hc_ref["full_hm_eval"]["finite_slack"],
                    "k_mins": list(range(1, m_val + 1)),
                },
                "hill_climbed": {
                    "dim": hc_ref["best_eval"]["dim"],
                    "finite_slack": hc_ref["best_eval"]["finite_slack"],
                    "k_mins": hc_ref["best_k_mins"],
                },
            },
        }
        curves.append(row)
        print(
            f"  m={m_val:2d}: max_asym(x_only={row['x_only_asym_max']:.4f}, "
            f"full_hm={row['full_hm_asym_max']:.4f}, hc={row['hill_climbed_asym_max']:.4f}) | "
            f"@0.265 dim(hc={row['ref_delta_0265']['hill_climbed']['dim']} vs "
            f"full={row['ref_delta_0265']['full_hm']['dim']})"
        )

    # Shift-polynomial grid map at m=8, delta=0.275, n_bits=512
    grid_m = 8
    grid_delta = 0.275
    hc_grid = hill_climb_shift_profile(grid_m, grid_delta, 512)
    best_km = hc_grid["best_k_mins"]
    x_shifts = [
        {
            "i": i,
            "k": k,
            "diag_exp": grid_m + grid_delta * i + (grid_delta - 0.5) * k,
        }
        for k in range(grid_m + 1)
        for i in range(grid_m - k + 1)
    ]
    y_shifts = [
        {
            "j": j,
            "k": k,
            "kept": bool(j <= len(best_km) and k >= best_km[j - 1]),
            "in_full_hm": bool(k >= j),
            "k_min_threshold": j / (1.0 - 2.0 * grid_delta),
            "diag_exp": grid_m + 0.5 * j + (grid_delta - 0.5) * k,
        }
        for j in range(1, grid_m + 1)
        for k in range(1, grid_m + 1)
    ]

    hc_traj = hill_climb_shift_profile(8, 0.272, 512)

    return {
        "asymptotic_bd_limit": round(1.0 - 1.0 / math.sqrt(2.0), 6),
        "curves": curves,
        "grid_m8_delta0275": {
            "m": grid_m,
            "delta": grid_delta,
            "n_bits": 512,
            "k_mins": best_km,
            "analytic_k_mins": hc_grid["analytic_eval"]["k_mins"],
            "hill_climbed_dim": hc_grid["best_eval"]["dim"],
            "full_hm_dim": hc_grid["full_hm_eval"]["dim"],
            "x_only_dim": hc_grid["x_only_eval"]["dim"],
            "finite_slack": hc_grid["best_eval"]["finite_slack"],
            "full_hm_slack": hc_grid["full_hm_eval"]["finite_slack"],
            "threshold_slope": 1.0 / (1.0 - 2.0 * grid_delta),
            "x_shifts": x_shifts,
            "y_shifts": y_shifts,
        },
        "trajectory_m8_delta0272": {
            "m": 8,
            "delta": 0.272,
            "n_bits": 512,
            "best_k_mins": hc_traj["best_k_mins"],
            "history": hc_traj["history"],
        },
    }


def _select_hillclimb_params(delta: float, n_bits: int = 512) -> tuple[int, list[int]]:
    for m_cand in (4, 5, 6):
        hc = hill_climb_shift_profile(m_cand, delta, n_bits)
        if hc["best_eval"]["finite_slack"] > 0.002:
            return m_cand, hc["best_k_mins"]
    hc6 = hill_climb_shift_profile(6, delta, n_bits)
    return 6, hc6["best_k_mins"]


def _summarize_method(records: list[dict[str, Any]], total: int) -> dict[str, Any]:
    solved_recs = [r for r in records if r["solved"]]
    solved = len(solved_recs)
    med_ms = statistics.median(r["elapsed_ms"] for r in records) if records else 0.0
    med_lll = statistics.median(r.get("t_lll_ms", 0.0) for r in records) if records else 0.0
    med_res = statistics.median(r.get("t_res_ms", 0.0) for r in records) if records else 0.0
    return {
        "solved": solved,
        "total": total,
        "solve_rate": solved / total if total else 0.0,
        "median_ms": med_ms,
        "median_lll_ms": med_lll,
        "median_res_ms": med_res,
        "m_used": records[0].get("m"),
        "dim": records[0].get("dim"),
        "k_mins": records[0].get("k_mins"),
    }


def run_exp_b_live_sweep() -> dict[str, Any]:
    print("\n=== Exp B: Live Held-Out 512-bit RSA Sweep Across 0.250 Wall ===")
    deltas = [0.220, 0.235, 0.245, 0.252, 0.256, 0.260, 0.263, 0.266]
    n_keys = 3
    rows: list[dict[str, Any]] = []

    for d_idx, delta in enumerate(deltas):
        m_hc, km_hc = _select_hillclimb_params(delta, n_bits=512)
        recs: dict[str, list[dict[str, Any]]] = {
            "wiener": [],
            "x_only": [],
            "full_hm": [],
            "hill_climbed": [],
        }
        for k_idx in range(n_keys):
            rsa = generate_small_d_rsa(512, delta, random.Random(51200 + d_idx * 10 + k_idx))
            n, e = int(rsa["n"]), int(rsa["e"])

            r_w = wiener_attack(n, e)
            _verify_attack_result(rsa, r_w, f"wiener d={delta}")
            recs["wiener"].append(r_w)

            r_x = boneh_durfee_factor(n, e, delta, m=4, k_mins=[])
            _verify_attack_result(rsa, r_x, f"x_only d={delta}")
            recs["x_only"].append(r_x)

            r_f = boneh_durfee_factor(n, e, delta, m=4, k_mins=[1, 2, 3, 4])
            _verify_attack_result(rsa, r_f, f"full_hm d={delta}")
            recs["full_hm"].append(r_f)

            r_h = boneh_durfee_factor(n, e, delta, m=m_hc, k_mins=km_hc)
            _verify_attack_result(rsa, r_h, f"hill_climbed d={delta}")
            recs["hill_climbed"].append(r_h)

        summary_row = {
            "delta": delta,
            "bits": 512,
            "methods": {
                name: _summarize_method(lst, n_keys) for name, lst in recs.items()
            },
        }
        rows.append(summary_row)
        m_map = summary_row["methods"]
        print(
            f"  delta={delta:.3f}: wiener={m_map['wiener']['solved']}/{n_keys} "
            f"x_only={m_map['x_only']['solved']}/{n_keys} "
            f"full_hm(m=4,d=25)={m_map['full_hm']['solved']}/{n_keys}({m_map['full_hm']['median_ms']:.0f}ms) "
            f"hill_climbed(m={m_hc},d={m_map['hill_climbed']['dim']})={m_map['hill_climbed']['solved']}/{n_keys}({m_map['hill_climbed']['median_ms']:.0f}ms)"
        )

    print("\n=== Exp B2: Deep High-Delta Live Breakthrough Showcase ===")
    showcase_specs = [
        (1024, 0.265, 5),
        (512, 0.268, 6),
        (512, 0.270, 7),
    ]
    showcase_rows: list[dict[str, Any]] = []
    for bits, delta, m_val in showcase_specs:
        seed = 900 + bits + int(round(delta * 1000))
        rsa = generate_small_d_rsa(bits, delta, random.Random(seed))
        n, e = int(rsa["n"]), int(rsa["e"])

        hc = hill_climb_shift_profile(m_val, delta, bits)
        km = hc["best_k_mins"]
        r_w = wiener_attack(n, e)
        _verify_attack_result(rsa, r_w, f"showcase wiener {bits}b@{delta}")

        r_x = boneh_durfee_factor(n, e, delta, m=m_val, k_mins=[])
        _verify_attack_result(rsa, r_x, f"showcase x_only {bits}b@{delta}")

        r_h = boneh_durfee_factor(n, e, delta, m=m_val, k_mins=km)
        _verify_attack_result(rsa, r_h, f"showcase hill_climbed {bits}b@{delta}")
        if not r_h["solved"]:
            raise AssertionError(f"Showcase target ({bits}, {delta}, m={m_val}) failed to solve!")

        entry = {
            "bits": bits,
            "digits": len(str(n)),
            "delta": delta,
            "m": m_val,
            "k_mins": km,
            "dim": r_h["dim"],
            "finite_slack": hc["best_eval"]["finite_slack"],
            "wiener_solved": bool(r_w["solved"]),
            "x_only_solved": bool(r_x["solved"]),
            "x_only_ms": r_x["elapsed_ms"],
            "hill_climbed_solved": bool(r_h["solved"]),
            "elapsed_ms": r_h["elapsed_ms"],
            "t_lll_ms": r_h["t_lll_ms"],
            "t_res_ms": r_h["t_res_ms"],
            "pair_used": r_h["pair_used"],
        }
        showcase_rows.append(entry)
        print(
            f"  {bits:4d}b ({entry['digits']}d) delta={delta:.3f} m={m_val} km={km} dim={entry['dim']}: "
            f"wiener={entry['wiener_solved']} x_only={entry['x_only_solved']} "
            f"hill_climbed={entry['hill_climbed_solved']} in {entry['elapsed_ms']:.1f}ms "
            f"(LLL={entry['t_lll_ms']:.1f} res={entry['t_res_ms']:.1f})"
        )

    return {"sweep_512b": rows, "high_delta_showcase": showcase_rows}


def run_exp_c_poly_scaling() -> dict[str, Any]:
    print("\n=== Exp C: Classical Polynomial-Time Scaling Past 0.250 Wall (delta=0.260) ===")
    delta = 0.260
    m_val = 4
    k_mins = [3]
    bit_lengths = [256, 512, 1024, 2048]
    n_keys = 3
    rows: list[dict[str, Any]] = []
    xs_log2b: list[float] = []
    ys_total: list[float] = []
    ys_lll: list[float] = []

    for bits in bit_lengths:
        trials: list[dict[str, Any]] = []
        w_solved = 0
        for k_idx in range(n_keys):
            rsa = generate_small_d_rsa(bits, delta, random.Random(26000 + bits + k_idx))
            n, e = int(rsa["n"]), int(rsa["e"])
            rw = wiener_attack(n, e)
            if rw["solved"]:
                w_solved += 1
            rh = boneh_durfee_factor(n, e, delta, m=m_val, k_mins=k_mins)
            _verify_attack_result(rsa, rh, f"exp_c {bits}b idx={k_idx}")
            if not rh["solved"]:
                raise AssertionError(f"Exp C failed at {bits}b delta={delta} idx={k_idx}")
            trials.append({
                "idx": k_idx,
                "digits": len(str(n)),
                "elapsed_ms": rh["elapsed_ms"],
                "t_lll_ms": rh["t_lll_ms"],
                "t_res_ms": rh["t_res_ms"],
                "pair_used": rh["pair_used"],
            })

        if w_solved != 0:
            raise AssertionError(f"Expected Wiener 0/{n_keys} at delta={delta}, got {w_solved}")

        med_ms = statistics.median(t["elapsed_ms"] for t in trials)
        med_lll = statistics.median(t["t_lll_ms"] for t in trials)
        med_res = statistics.median(t["t_res_ms"] for t in trials)
        xs_log2b.append(math.log2(bits))
        ys_total.append(math.log2(med_ms))
        ys_lll.append(math.log2(med_lll))

        row = {
            "bits": bits,
            "digits": trials[0]["digits"],
            "solved": len(trials),
            "total": len(trials),
            "wiener_solved": w_solved,
            "dim": 17,
            "median_ms": med_ms,
            "median_lll_ms": med_lll,
            "median_res_ms": med_res,
            "trials": trials,
        }
        rows.append(row)
        print(
            f"  {bits:4d}b ({row['digits']:3d}d): {row['solved']}/{n_keys} (Wiener=0/{n_keys}) | "
            f"med={med_ms:7.1f}ms (LLL={med_lll:6.1f}ms, res={med_res:6.1f}ms)"
        )

    fit_total = _fit_ols(xs_log2b, ys_total)
    fit_lll = _fit_ols(xs_log2b, ys_lll)
    if fit_total and fit_lll:
        print(
            f"  Polynomial fit: Total T ~ b^{fit_total['slope']:.2f} (R^2={fit_total['r2']:.4f}) | "
            f"LLL T ~ b^{fit_lll['slope']:.2f} (R^2={fit_lll['r2']:.4f})"
        )

    return {
        "delta": delta,
        "m": m_val,
        "k_mins": k_mins,
        "rows": rows,
        "poly_fit_total": fit_total,
        "poly_fit_lll": fit_lll,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    exp_a = run_exp_a_discovery()
    exp_b = run_exp_b_live_sweep()
    exp_c = run_exp_c_poly_scaling()
    total_s = time.perf_counter() - t0

    payload = {
        "total_runtime_s": round(total_s, 2),
        "exp_a_discovery": exp_a,
        "exp_b_live_sweep": exp_b,
        "exp_c_poly_scaling": exp_c,
    }
    out_path = RESULTS_DIR / "factoring_boneh_durfee.json"
    tmp_path = RESULTS_DIR / "factoring_boneh_durfee.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2))
    tmp_path.replace(out_path)
    print(f"\nSaved {out_path} in {total_s:.1f}s")


if __name__ == "__main__":
    main()
