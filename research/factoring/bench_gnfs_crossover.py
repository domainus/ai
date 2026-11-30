"""Benchmark suite: GNFS Sqrt Ablation, 160b-320b Poly Ladder, and Live SIQS Turbo v2 vs GNFS v2 Crossover."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sympy import integer_nthroot

from research.factoring.classical_titans_lab import (
    _make_primitive,
    compute_skewed_log_norm,
    falsify_scaling_claim,
    gnfs_base_m_poly,
)
from research.factoring.gnfs_engine import (
    bench_alg_sqrt_ablation_c,
    gnfs_factor,
    gnfs_gpu_available,
    kleinjung_deg4_evolved,
    kleinjung_deg5_evolved,
    montgomery_two_quadratics_evolved,
)
from research.factoring.math_utils import generate_balanced_semiprime, verify_factorization
from research.factoring.moonshot_nonsmooth_lab import gnfs_root_sieve_evolved_poly
from research.factoring.siqs_turbo import apex_siqs_turbo
RESULTS_PATH = ROOT / "results" / "factoring_gnfs_crossover.json"

BASELINE_580CAF6_160B = {
    "commit": "580caf6",
    "bits": 160,
    "mode": "montgomery_22_sq",
    "total_ms": 20820.0,
    "t_sieve_ms": 6000.0,
    "t_linalg_ms": 67.0,
    "t_sqrt_ms": 14526.0,
}

BASELINE_39DCCD0_REF = {
    "commit": "39dccd0",
    "mode": "kleinjung_14_sq",
    "wall_ms_by_bits": {
        "256": 71598.8,
        "264": 87024.1,
        "272": 152575.4,
    },
    "m_act_272b": 110524,
}

BASELINE_2F20BEF_REF = {
    "commit": "2f20bef",
    "mode": "kleinjung_14_sq",
    "wall_ms_by_bits": {
        "264": 46859.4,
        "272": 88089.0,
        "280": 111782.0,
    },
    "m_act_272b": 89605,
}

BASELINE_B91CEAB_REF = {
    "commit": "b91ceab",
    "mode": "kleinjung_14_sq",
    "wall_ms_by_bits": {
        "256": 26682.5,
        "264": 41740.8,
        "272": 66809.9,
        "280": 80045.3,
        "288": 182934.0,
    },
}

BASELINE_080BD9C_REF = {
    "commit": "080bd9c",
    "mode": "kleinjung_14_sq_gpu",
    "wall_ms_by_bits": {
        "288": 47960.0,
        "320": 215200.0,
    },
    "t_sieve_ms_320b": 149410.0,
    "t_linalg_ms_320b": 48510.0,
    "t_sqrt_ms_320b": 13980.0,
}

BASELINE_A26717F_REF = {
    "commit": "a26717f",
    "mode": "kleinjung_auto_sq_gpu",
    "contended_wall_ms_by_bits": {
        "320": 104683.4,
        "332": 257546.9,
    },
    "wall_ms_by_bits": {
        "288": 19330.0,
        "320": 68550.0,
        "332": 156240.0,
    },
    "t_sieve_ms_332b": 116090.0,
    "t_linalg_ms_332b": 4940.0,
    "t_sqrt_ms_332b": 27572.9,
}

BASELINE_4C0ABF2_REF = {
    "commit": "4c0abf2",
    "mode": "kleinjung_auto_sq_gpu",
    "wall_ms_by_bits": {
        "288": 9518.8,
        "320": 47416.6,
        "332": 110707.7,
        "344": 253444.7,
    },
    "t_sieve_ms_344b": 199723.4,
    "t_linalg_ms_344b": 13632.0,
    "t_sqrt_ms_344b": 31549.7,
}

BASELINE_3B72E45_REF = {
    "commit": "3b72e45",
    "mode": "kleinjung_auto_sq_gpu",
    "wall_ms_by_bits": {
        "288": 6724.59,
        "320": 31248.47,
        "332": 61924.56,
        "344": 103732.86,
        "352": 215151.98,
    },
    "t_sieve_ms_352b": 170001.89,
    "t_linalg_ms_352b": 16372.33,
    "t_sqrt_ms_352b": 26789.92,
    "m_act_352b": 543139,
}

BASELINE_ABB7BEA_REF = {
    "commit": "abb7bea",
    "mode": "kleinjung_auto_sq_gpu",
    "wall_ms_by_bits": {
        "288": 6056.54,
        "300": 8734.93,
        "312": 19273.55,
        "320": 24710.98,
        "332": 47654.05,
        "344": 78486.16,
        "352": 145839.15,
        "368": 333711.32,
    },
    "t_sieve_ms_368b": 274650.0,
    "t_linalg_ms_368b": 26410.0,
    "t_sqrt_ms_368b": 29680.0,
    "m_act_368b": 684828,
}

BASELINE_2F85CA0_REF = {
    "commit": "2f85ca0",
    "mode": "kleinjung_auto_sq_gpu",
    "wall_ms_by_bits": {
        "288": 6468.47,
        "300": 9945.54,
        "312": 22645.55,
        "320": 25702.66,
        "332": 57472.35,
        "344": 65505.31,
        "352": 136288.94,
        "368": 190362.87,
        "384": 436049.67,
    },
    "t_sieve_ms_384b": 327774.77,
    "t_linalg_ms_384b": 62752.1,
    "t_sqrt_ms_384b": 39260.07,
    "m_act_384b": 1130854,
}

BASELINE_F6A09BC_REF = {
    "commit": "f6a09bc",
    "mode": "kleinjung_auto_sq_gpu",
    "wall_ms_by_bits": {
        "288": 5752.76,
        "300": 10785.5,
        "312": 18061.64,
        "320": 21545.73,
        "332": 39089.41,
        "344": 62839.3,
        "352": 142656.65,
        "368": 197443.38,
        "384": 552102.87,
        "400": 808282.37,
    },
    "t_sieve_ms_400b": 595116.51,
    "t_linalg_ms_400b": 138591.46,
    "t_sqrt_ms_400b": 67854.96,
    "m_act_400b": 1754406,
}


def _load_existing() -> dict[str, Any]:
    if RESULTS_PATH.exists():
        try:
            return json.loads(RESULTS_PATH.read_text())
        except Exception:
            return {}
    return {}


def _base_m_poly_raw(n: int, deg: int) -> tuple[list[int], int]:
    """Exact base-m polynomial using sympy.integer_nthroot (safe above 150b)."""
    m, _ = integer_nthroot(n, deg)
    tmp = n
    coeffs: list[int] = []
    for _ in range(deg + 1):
        coeffs.append(tmp % m)
        tmp //= m
    if tmp != 0 or len(coeffs) != deg + 1 or coeffs[-1] == 0:
        raise RuntimeError(f"Base-m construction failed for {n.bit_length()}b deg={deg}")
    return coeffs, int(m)


def run_sqrt_ablation() -> dict[str, Any]:
    """Benchmark binary-tree Hensel vs Montgomery ideal-LLL across synthetic stress & real deps."""
    synthetic_rows: list[dict[str, Any]] = []
    for bits in (128, 160, 224, 256):
        n, _, _ = generate_balanced_semiprime(bits, random.Random(9500 + bits))
        p2 = montgomery_two_quadratics_evolved(n, n_primes=60, b_alpha=80)
        poly_by_deg: dict[int, tuple[list[int], int]] = {
            2: (_make_primitive(p2["f"]), int(p2["m"])),
            3: _base_m_poly_raw(n, 3),
            4: _base_m_poly_raw(n, 4),
        }
        for deg in (2, 3, 4):
            f_coeffs, m_root = poly_by_deg[deg]
            for n_pairs in (500, 2000, 4000):
                half = n_pairs // 2
                pairs: list[tuple[int, int]] = []
                for k in range(1, half + 1):
                    b = (k % 97) + 1
                    a = ((k * 131 + 7) % 50000) - 25000
                    while math.gcd(abs(a), b) != 1 or a == 0:
                        a += 1
                    pairs.extend([(a, b), (a, b)])
                ab = bench_alg_sqrt_ablation_c(n, f_coeffs, m_root, pairs, b_alg_hint=2000)
                if not ab["ok"] or (deg == 2 and not ab["match_ok"]):
                    raise RuntimeError(f"Sqrt ablation failed: bits={bits}, deg={deg}, n_pairs={n_pairs}: {ab}")
                synthetic_rows.append({
                    "bits": bits,
                    "deg": deg,
                    "n_pairs": n_pairs,
                    "hensel_ms": ab["hensel_ms"],
                    "mont_ms": ab["mont_ms"] if deg == 2 else None,
                    "hensel_peak_bits": ab["hensel_peak_bits"],
                    "mont_peak_bits": ab["mont_peak_bits"] if deg == 2 else None,
                    "match_ok": ab["match_ok"] if deg == 2 else None,
                })

    real_rows: list[dict[str, Any]] = []
    for bits in (128, 160, 192):
        n, _, _ = generate_balanced_semiprime(bits, random.Random(9550 + bits))
        timeout_s = 35.0 if bits <= 160 else 60.0
        for use_mont in (False, True):
            res = gnfs_factor(n, mode="montgomery_22_sq", timeout_s=timeout_s, use_mont_sqrt=use_mont)
            ok = bool(res.solved and verify_factorization(n, res.factors))
            st = res.stats
            real_rows.append({
                "bits": bits,
                "use_mont_sqrt": use_mont,
                "solved": ok,
                "elapsed_ms": round(res.elapsed_s * 1000.0, 2),
                "t_sqrt_ms": float(st.get("t_sqrt_ms", 0.0)),
                "t_sieve_ms": float(st.get("t_sieve_ms", 0.0)),
                "t_linalg_ms": float(st.get("t_linalg_ms", 0.0)),
                "n_rels": int(st.get("n_rels", 0)),
                "m_act": int(st.get("m_act", 0)),
                "n_act": int(st.get("n_act", 0)),
            })

    return {
        "baseline_580caf6_ref": BASELINE_580CAF6_160B,
        "synthetic_paired": synthetic_rows,
        "real_dependency_ablation": real_rows,
    }


def run_poly_ladder(
    bits_list: tuple[int, ...] = (
        160, 192, 224, 240, 256, 264, 272, 280, 288, 300, 312, 320, 332, 344, 352, 368, 384, 400, 416
    ),
    n_seeds: int = 3,
) -> dict[str, Any]:
    """Compare polynomial log-norms, skew, l1, Murphy alpha, and K=128 Murphy-E from 160b to 416b."""
    rows: list[dict[str, Any]] = []
    inv_ln2 = 1.0 / math.log(2.0)

    for bits in bits_list:
        per_m: dict[str, list[dict[str, float]]] = {
            "base_m_13": [],
            "evolved_13": [],
            "montgomery_22": [],
            "kleinjung_14": [],
        }
        if bits >= 224:
            per_m["kleinjung_15"] = []
        if bits >= 280:
            per_m["kleinjung_auto"] = []
        for s_idx in range(n_seeds):
            n, _, _ = generate_balanced_semiprime(bits, random.Random(9700 + bits * 10 + s_idx))

            t0 = time.perf_counter()
            pb = gnfs_base_m_poly(n, degree=3)
            dtb = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            pe = gnfs_root_sieve_evolved_poly(n, degree=3)
            dte = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            pm = montgomery_two_quadratics_evolved(n, n_primes=60)
            dtm = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            pk = kleinjung_deg4_evolved(n)
            dtk = (time.perf_counter() - t0) * 1000.0

            cand_list: list[tuple[str, dict[str, Any], float]] = [
                ("base_m_13", pb, dtb),
                ("evolved_13", pe, dte),
                ("montgomery_22", pm, dtm),
                ("kleinjung_14", pk, dtk),
            ]
            if bits >= 224:
                t0 = time.perf_counter()
                pk5 = kleinjung_deg5_evolved(n)
                dtk5 = (time.perf_counter() - t0) * 1000.0
                cand_list.append(("kleinjung_15", pk5, dtk5))

            seed_recs: dict[str, dict[str, float]] = {}
            for mkey, pdict, dt_ms in cand_list:
                sk = max(1e-3, float(pdict.get("skew", 1.0)))
                f_p = _make_primitive(pdict["f"])
                g_p = _make_primitive(pdict["g"])
                ln_sum_nats = compute_skewed_log_norm(f_p, sk) + compute_skewed_log_norm(g_p, sk)
                al = float(pdict.get("alpha", 0.0))
                rec: dict[str, float] = {
                    "skewed_log2_norm_sum": ln_sum_nats * inv_ln2,
                    "score": ln_sum_nats + al,
                    "skew": sk,
                    "alpha": al,
                    "max_coeff_bits": float(max(abs(c).bit_length() for c in f_p + g_p)),
                    "poly_ms": dt_ms,
                }
                if "murphy_e" in pdict:
                    rec["murphy_e"] = float(pdict["murphy_e"])
                if mkey in ("kleinjung_14", "kleinjung_15"):
                    rec["l1"] = float(int(pdict.get("l1", g_p[1] if len(g_p) > 1 else 1)))
                per_m[mkey].append(rec)
                seed_recs[mkey] = rec

            if bits >= 280:
                r4 = seed_recs["kleinjung_14"]
                r5 = seed_recs["kleinjung_15"]
                cdeg = 5 if float(r5.get("murphy_e", 0.0)) > float(r4.get("murphy_e", 0.0)) else 4
                rpick = r5 if cdeg == 5 else r4
                per_m["kleinjung_auto"].append({
                    **rpick,
                    "poly_ms": r4["poly_ms"] + r5["poly_ms"],
                    "chosen_degree": float(cdeg),
                })

        summary: dict[str, Any] = {"bits": bits, "n_seeds": n_seeds}
        for mkey, vals in per_m.items():
            entry: dict[str, Any] = {
                "skewed_log2_norm_sum": round(statistics.median(v["skewed_log2_norm_sum"] for v in vals), 2),
                "score": round(statistics.median(v["score"] for v in vals), 2),
                "skew": round(statistics.median(v["skew"] for v in vals), 1),
                "alpha": round(statistics.median(v["alpha"] for v in vals), 3),
                "max_coeff_bits": round(statistics.median(v["max_coeff_bits"] for v in vals), 1),
                "poly_ms": round(statistics.median(v["poly_ms"] for v in vals), 1),
            }
            if "murphy_e" in vals[0]:
                entry["murphy_e"] = float(f"{statistics.median(v['murphy_e'] for v in vals):.4e}")
            if "l1" in vals[0]:
                entry["l1"] = int(round(statistics.median(v["l1"] for v in vals)))
            if "chosen_degree" in vals[0]:
                entry["chosen_degree"] = int(round(statistics.median(v["chosen_degree"] for v in vals)))
            summary[mkey] = entry
        rows.append(summary)
    return {"bits_list": list(bits_list), "n_seeds": n_seeds, "rows": rows}


def _fit_line(xs: list[float], ys: list[float]) -> tuple[float, float] | None:
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return None
    b = num / den
    a = my - b * mx
    return a, b


def run_siqs_vs_gnfs_crossover(
    existing_xover: dict[str, Any] | None = None,
    rerun_siqs: bool = False,
) -> dict[str, Any]:
    """Run apples-to-apples SIQS Turbo v2 vs GNFS CPU (to 300b) & RTX 5080 GPU (to 416b)."""
    gpu_avail = gnfs_gpu_available()
    specs: dict[str, list[tuple[int, int, float]]] = {
        "apex_siqs_turbo": [
            (160, 2, 30.0),
            (192, 2, 45.0),
            (224, 2, 60.0),
            (240, 1, 90.0),
            (256, 1, 120.0),
            (264, 1, 160.0),
            (272, 1, 200.0),
            (280, 1, 360.0),
            (288, 1, 360.0),
        ],
        "gnfs_montgomery_22_sq": [
            (160, 2, 30.0),
            (192, 2, 45.0),
            (224, 1, 90.0),
        ],
        "gnfs_kleinjung_14_sq": [
            (160, 2, 30.0),
            (192, 2, 45.0),
            (224, 2, 60.0),
            (240, 1, 90.0),
            (256, 1, 120.0),
            (264, 1, 140.0),
            (272, 1, 140.0),
            (280, 1, 140.0),
            (288, 1, 200.0),
            (300, 1, 300.0),
        ],
    }
    if gpu_avail:
        specs["gnfs_kleinjung_14_sq_gpu"] = [
            (224, 2, 30.0),
            (240, 1, 45.0),
            (256, 1, 60.0),
            (264, 1, 60.0),
            (272, 1, 90.0),
            (280, 1, 120.0),
            (288, 1, 150.0),
            (300, 1, 180.0),
            (312, 1, 300.0),
            (320, 1, 360.0),
            (332, 1, 420.0),
            (344, 1, 480.0),
            (352, 1, 480.0),
            (368, 1, 540.0),
            (384, 1, 900.0),
            (400, 1, 1500.0),
            (416, 1, 2400.0),
        ]

    solvers: dict[str, list[dict[str, Any]]] = {k: [] for k in specs}
    falsifiers: dict[str, Any] = {}

    cached_siqs = ((existing_xover or {}).get("solvers") or {}).get("apex_siqs_turbo")
    for solver_name, bit_specs in specs.items():
        if solver_name == "apex_siqs_turbo" and (not rerun_siqs) and cached_siqs and len(cached_siqs) >= len(bit_specs):
            solvers[solver_name] = list(cached_siqs)
            b_all = [int(r["bits"]) for r in cached_siqs]
            w_all = [float(r["wall_ms"]) for r in cached_siqs]
            sr_all = [float(r["solve_rate"]) for r in cached_siqs]
            falsifiers[solver_name] = falsify_scaling_claim(
                b_all, w_all, solve_rates=sr_all, name=solver_name, work_unit="ms"
            )
            continue

        b_all = []
        w_all = []
        sr_all = []
        for bits, n_seeds, timeout_s in bit_specs:
            ok_cnt = 0
            walls: list[float] = []
            last_st: dict[str, Any] = {}
            solved_stats: list[dict[str, Any]] = []
            for s_idx in range(n_seeds):
                n, _, _ = generate_balanced_semiprime(bits, random.Random(9600 + bits * 10 + s_idx))
                if solver_name == "apex_siqs_turbo":
                    res = apex_siqs_turbo(n, timeout_s=timeout_s, n_threads=0)
                elif solver_name == "gnfs_montgomery_22_sq":
                    res = gnfs_factor(n, mode="montgomery_22_sq", timeout_s=timeout_s, n_threads=0, use_mont_sqrt=False)
                elif solver_name == "gnfs_kleinjung_14_sq_gpu":
                    res = gnfs_factor(n, mode="kleinjung_auto_sq", timeout_s=timeout_s, n_threads=0, use_mont_sqrt=False, use_gpu=True)
                else:
                    res = gnfs_factor(n, mode="kleinjung_14_sq", timeout_s=timeout_s, n_threads=0, use_mont_sqrt=False, use_gpu=False)
                last_st = dict(res.stats)
                ok = bool(res.solved and verify_factorization(n, res.factors))
                if ok:
                    ok_cnt += 1
                    ms = res.elapsed_s * 1000.0
                    walls.append(ms)
                    solved_stats.append(last_st)
                else:
                    walls.append(timeout_s * 1000.0)
                print(
                    f"  [{solver_name:21s} {bits}b s{s_idx}] ok={ok} wall={res.elapsed_s*1000:.1f}ms "
                    f"sieve={last_st.get('t_sieve_ms', 0):.0f} LA={last_st.get('t_linalg_ms', 0):.0f} "
                    f"sqrt={last_st.get('t_sqrt_ms', 0):.0f} rels={last_st.get('n_rels', 0)}",
                    flush=True,
                )

            ref_st = solved_stats[-1] if solved_stats else last_st
            med_ms = statistics.median(walls)
            sr = ok_cnt / float(n_seeds)
            row_d: dict[str, Any] = {
                "bits": bits,
                "n_seeds": n_seeds,
                "solved": ok_cnt,
                "solve_rate": round(sr, 3),
                "timeout_s": timeout_s,
                "wall_ms": round(med_ms, 2),
                "t_setup_ms": round(float(ref_st.get("t_setup_ms", 0.0)), 2),
                "t_sieve_ms": round(float(ref_st.get("t_sieve_ms", 0.0)), 2),
                "t_linalg_ms": round(float(ref_st.get("t_linalg_ms", 0.0)), 2),
                "t_sqrt_ms": round(float(ref_st.get("t_sqrt_ms", 0.0)), 2),
                "n_rels": int(ref_st.get("n_rels", 0)),
                "m_act": int(ref_st.get("m_act", 0)),
                "n_act": int(ref_st.get("n_act", 0)),
            }
            if "poly_degree" in ref_st:
                row_d["poly_degree"] = int(ref_st["poly_degree"])
            if "poly_l1" in ref_st:
                row_d["poly_l1"] = int(ref_st["poly_l1"])
            solvers[solver_name].append(row_d)
            b_all.append(bits)
            w_all.append(med_ms)
            sr_all.append(sr)

        falsifiers[solver_name] = falsify_scaling_claim(
            b_all, w_all, solve_rates=sr_all, name=solver_name, work_unit="ms"
        )

    siqs_by_b = {r["bits"]: r for r in solvers["apex_siqs_turbo"] if r["solve_rate"] > 0.0}
    gnfs_names = ["gnfs_montgomery_22_sq", "gnfs_kleinjung_14_sq"]
    if "gnfs_kleinjung_14_sq_gpu" in solvers:
        gnfs_names.append("gnfs_kleinjung_14_sq_gpu")
    for gname in gnfs_names:
        for row in solvers[gname]:
            sr = siqs_by_b.get(row["bits"])
            if sr and row["solve_rate"] > 0.0 and sr["wall_ms"] > 0:
                row["gnfs_to_siqs_ratio"] = round(float(row["wall_ms"]) / float(sr["wall_ms"]), 3)
            else:
                row["gnfs_to_siqs_ratio"] = None

    k14_solved = [r for r in solvers["gnfs_kleinjung_14_sq"] if r["solve_rate"] > 0.0]
    k14_gpu_solved = [r for r in solvers.get("gnfs_kleinjung_14_sq_gpu", []) if r["solve_rate"] > 0.0]
    siqs_solved = [r for r in solvers["apex_siqs_turbo"] if r["solve_rate"] > 0.0]
    siqs_map = {r["bits"]: r for r in siqs_solved}

    def _sustained_crossover(rows: list[dict[str, Any]]) -> int | None:
        paired = [r for r in rows if r["bits"] in siqs_map]
        for idx, r in enumerate(paired):
            if all(p["wall_ms"] <= siqs_map[p["bits"]]["wall_ms"] for p in paired[idx:]):
                return int(r["bits"])
        return None

    live_crossover_bits = _sustained_crossover(k14_solved)
    gpu_live_crossover_bits = _sustained_crossover(k14_gpu_solved)

    ratios = [r["gnfs_to_siqs_ratio"] for r in k14_solved if r.get("gnfs_to_siqs_ratio") is not None]
    min_ratio = min(ratios) if ratios else None
    gpu_ratios = [r["gnfs_to_siqs_ratio"] for r in k14_gpu_solved if r.get("gnfs_to_siqs_ratio") is not None]
    gpu_min_ratio = min(gpu_ratios) if gpu_ratios else None

    # Log-linear fit on bits >= 192
    siqs_192 = [r for r in siqs_solved if r["bits"] >= 192]
    k14_192 = [r for r in k14_solved if r["bits"] >= 192]
    fit_siqs_ll = _fit_line([float(r["bits"]) for r in siqs_192], [math.log10(float(r["wall_ms"])) for r in siqs_192])
    fit_k14_ll = _fit_line([float(r["bits"]) for r in k14_192], [math.log10(float(r["wall_ms"])) for r in k14_192])
    ll_cross_bits: float | None = None
    if fit_siqs_ll and fit_k14_ll and abs(fit_k14_ll[1] - fit_siqs_ll[1]) > 1e-6:
        xb = (fit_siqs_ll[0] - fit_k14_ll[0]) / (fit_k14_ll[1] - fit_siqs_ll[1])
        if 150.0 <= xb <= 1000.0:
            ll_cross_bits = round(xb, 1)

    # L[1/2] vs L[1/3] complexity fit
    def l_half(b: float) -> float:
        ln_n = b * math.log(2.0)
        return math.sqrt(ln_n * math.log(ln_n))

    def l_third(b: float) -> float:
        ln_n = b * math.log(2.0)
        return (ln_n ** (1.0 / 3.0)) * (math.log(ln_n) ** (2.0 / 3.0))

    fit_siqs_l = _fit_line([l_half(float(r["bits"])) for r in siqs_192], [math.log(float(r["wall_ms"])) for r in siqs_192])
    fit_k14_l = _fit_line([l_third(float(r["bits"])) for r in k14_192], [math.log(float(r["wall_ms"])) for r in k14_192])
    l_cross_bits: float | None = None
    if fit_siqs_l and fit_k14_l:
        a_s, b_s = fit_siqs_l
        a_g, b_g = fit_k14_l
        for i in range(400, 1400):
            bt = i * 0.5
            ps = a_s + b_s * l_half(bt)
            pg = a_g + b_g * l_third(bt)
            if pg <= ps and b_s > 0 and b_g > 0:
                l_cross_bits = round(bt, 1)
                break

    return {
        "solvers": solvers,
        "falsifiers": falsifiers,
        "crossover_analysis": {
            "live_crossover_observed": live_crossover_bits is not None,
            "live_crossover_bits": live_crossover_bits,
            "min_gnfs_to_siqs_ratio": min_ratio,
            "log_linear_crossover_bits_ge192": ll_cross_bits,
            "l_notation_crossover_bits": l_cross_bits,
            "l_half_fit_siqs": [round(v, 5) for v in fit_siqs_l] if fit_siqs_l else None,
            "l_third_fit_k14": [round(v, 5) for v in fit_k14_l] if fit_k14_l else None,
            "highest_k14_solved_bits": max((r["bits"] for r in k14_solved), default=None),
            "highest_k14_gpu_solved_bits": max((r["bits"] for r in k14_gpu_solved), default=None),
            "gpu_available": gpu_avail,
            "gpu_live_crossover_bits": gpu_live_crossover_bits,
            "gpu_min_gnfs_to_siqs_ratio": gpu_min_ratio,
            "highest_siqs_solved_bits": max((r["bits"] for r in siqs_solved), default=None),
            "baseline_39dccd0_ref": BASELINE_39DCCD0_REF,
            "baseline_2f20bef_ref": BASELINE_2F20BEF_REF,
            "baseline_b91ceab_ref": BASELINE_B91CEAB_REF,
            "baseline_080bd9c_ref": BASELINE_080BD9C_REF,
            "baseline_a26717f_ref": BASELINE_A26717F_REF,
            "baseline_4c0abf2_ref": BASELINE_4C0ABF2_REF,
            "baseline_3b72e45_ref": BASELINE_3B72E45_REF,
            "baseline_abb7bea_ref": BASELINE_ABB7BEA_REF,
            "baseline_2f85ca0_ref": BASELINE_2F85CA0_REF,
            "baseline_f6a09bc_ref": BASELINE_F6A09BC_REF,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GNFS Sqrt Ablation, Poly Ladder (160b-416b), and SIQS vs GNFS Crossover.")
    parser.add_argument("--only", choices=["all", "sqrt", "poly", "crossover"], default="all")
    parser.add_argument("--rerun-siqs", action="store_true", help="Re-run SIQS Turbo v2 ladder instead of reusing cached SIQS rows.")
    args = parser.parse_args()

    out = _load_existing() if args.only != "all" else {}
    out["meta"] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cpu_count": os.cpu_count(),
        "description": "GNFS Sqrt Ablation, 160b-416b Poly Norm Ladder, and SIQS Turbo v2 vs GNFS (CPU + RTX 5080 GPU to 416b) Crossover",
    }

    if args.only in ("all", "sqrt"):
        print("[1/3] Running GNFS Algebraic Sqrt Ablation (synthetic + real deps)...", flush=True)
        t0 = time.perf_counter()
        out["sqrt_ablation"] = run_sqrt_ablation()
        print(f"      Done in {time.perf_counter() - t0:.2f}s", flush=True)

    if args.only in ("all", "poly"):
        print("[2/3] Running 160b-416b Polynomial Norm Ladder (base_m, evolved_13, montgomery_22, kleinjung_14, kleinjung_15, kleinjung_auto)...", flush=True)
        t0 = time.perf_counter()
        out["poly_ladder"] = run_poly_ladder()
        print(f"      Done in {time.perf_counter() - t0:.2f}s", flush=True)

    if args.only in ("all", "crossover"):
        print("[3/3] Running Apples-to-Apples SIQS Turbo v2 vs GNFS CPU (to 300b) & RTX 5080 GPU (to 416b) Crossover...", flush=True)
        t0 = time.perf_counter()
        out["siqs_vs_gnfs_crossover"] = run_siqs_vs_gnfs_crossover(
            existing_xover=out.get("siqs_vs_gnfs_crossover"),
            rerun_siqs=args.rerun_siqs,
        )
        print(f"      Done in {time.perf_counter() - t0:.2f}s", flush=True)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
