"""Held-out benchmark campaign for Automated 3D/4D Multivariate Coppersmith Discovery."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

from research.factoring.math_utils import verify_factorization
from research.factoring.mv_frontiers import (
    common_prime_3d_unravelled_lp_bound,
    common_prime_mixed_gm_factor,
    common_prime_mixed_gm_lp_bound,
    common_prime_modg_1var_factor,
    common_prime_wiener_factor,
    crt_rsa_3d_pke_lp_bound,
    crt_rsa_bm_linear_factor,
    crt_rsa_modp_lp_bound,
    crt_rsa_tightness_audit,
    generate_common_prime_rsa,
    generate_crt_rsa,
    generate_multipower_rsa,
    make_centered_p_approx,
    multipower_3d_pke_factor,
    multipower_3d_pke_lp_bound,
    multipower_may_1var_factor,
    multipower_mixed_lp_bound,
    multipower_mixed_pq_factor,
    multipower_wiener_factor,
)
from research.factoring.mv_polytope import (
    evaluate_subset_gram_slack,
    int_pow_frac,
    mv_schur_gram_search,
    poly_mul_mv,
    poly_pow_mv,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "results" / "factoring_mv_polytope.json"
HELD_OUT_SEEDS = (5001, 5002, 5003, 5004, 5005)


def _med(vals: list[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


def run_exp1_multipower() -> dict[str, Any]:
    print("=== Exp 1: Multi-Power RSA N = p^r q Frontier ===", flush=True)
    # 1A: Finite-to-asymptotic LP convergence on N = p^2 q
    convergence_r2: list[dict[str, Any]] = []
    for tp in (6, 8, 10, 12, 14, 16, 20, 24, 30, 40):
        best = None
        tq_range = range(max(0, int(0.28 * tp)), min(tp, int(0.44 * tp) + 2)) if tp >= 16 else range(0, tp)
        for tq in tq_range:
            cand = multipower_mixed_lp_bound(2, tp, tq)
            if best is None or cand["delta_max"] > best["delta_max"]:
                best = cand
        assert best is not None
        may_finite = multipower_mixed_lp_bound(2, tp, 0)
        row = {
            "tp": tp,
            "best_tq": best["tq"],
            "tq_over_tp": best["tq"] / tp,
            "delta_max": best["delta_max"],
            "dim": best["dim"],
            "may_1var_finite": may_finite["delta_max"],
            "may_1var_asymptotic": best["may_1var_asymptotic"],
            "bd_asymptotic": best["bd_asymptotic"],
            "wiener_asymptotic": best["wiener_asymptotic"],
        }
        convergence_r2.append(row)
        print(
            f"  [r=2 conv] tp={tp:2d} best_tq={row['best_tq']:2d} (ratio={row['tq_over_tp']:.3f}): "
            f"mixed={row['delta_max']:.4f} (dim={row['dim']:3d}) vs May-1var={row['may_1var_asymptotic']:.4f}",
            flush=True,
        )

    # 1B: Higher r in {2, 3, 4}
    higher_r: list[dict[str, Any]] = []
    for r in (2, 3, 4):
        best = None
        for tq in range(0, 14):
            cand = multipower_mixed_lp_bound(r, 24, tq)
            if best is None or cand["delta_max"] > best["delta_max"]:
                best = cand
        may_fin = multipower_mixed_lp_bound(r, 24, 0)
        assert best is not None
        row = {
            "r": r,
            "tp": 24,
            "best_tq": best["tq"],
            "mixed_delta_max": best["delta_max"],
            "mixed_dim": best["dim"],
            "may_finite": may_fin["delta_max"],
            "may_asymptotic": best["may_1var_asymptotic"],
            "bd_asymptotic": best["bd_asymptotic"],
            "wiener_asymptotic": best["wiener_asymptotic"],
        }
        higher_r.append(row)
        print(
            f"  [r={r}] tp=24 best_tq={row['best_tq']}: mixed={row['mixed_delta_max']:.4f}, "
            f"May={row['may_asymptotic']:.4f}, BD={row['bd_asymptotic']:.4f}",
            flush=True,
        )

    # 1C: Unbalanced prime ratio alpha_p on N = p^2 q
    unbalanced_r2: list[dict[str, Any]] = []
    for ap in (0.22, 0.25, 0.28, 0.30, 1.0 / 3.0, 0.36, 0.39, 0.42):
        best = None
        for tq in range(0, 11):
            cand = multipower_mixed_lp_bound(2, 20, tq, alpha_p=ap)
            if best is None or cand["delta_max"] > best["delta_max"]:
                best = cand
        assert best is not None
        may_asym = 2.0 * (ap ** 2)
        unbalanced_r2.append(
            {
                "tp": 20,
                "alpha_p": ap,
                "alpha_q": 1.0 - 2.0 * ap,
                "best_tq": best["tq"],
                "mixed_delta_max": best["delta_max"],
                "mixed_dim": best["dim"],
                "may_1var_asymptotic": may_asym,
                "gain": best["delta_max"] - may_asym,
            }
        )

    # 1D: Exact polytope geometries for visualization
    shape_mixed = multipower_mixed_lp_bound(2, 14, 5)
    shape_may = multipower_mixed_lp_bound(2, 14, 0)
    polytope_shape_r2 = {
        "mixed_14_5": [{"a": a, "b": b, "cn": cn} for a, b, cn in shape_mixed["shift_meta"]],
        "may_14_0": [{"a": a, "b": b, "cn": cn} for a, b, cn in shape_may["shift_meta"]],
        "delta_max": shape_mixed["delta_max"],
        "dim": shape_mixed["dim"],
    }

    # 1E: Live held-out factoring (5 seeds each)
    live_regimes = [
        {"label": "r2_512_d195", "bits": 512, "r": 2, "delta": 0.195, "tp": 8, "tq": 3},
        {"label": "r2_512_d212", "bits": 512, "r": 2, "delta": 0.212, "tp": 10, "tq": 4},
        {"label": "r2_512_d224", "bits": 512, "r": 2, "delta": 0.224, "tp": 14, "tq": 5},
        {"label": "r3_384_d295", "bits": 384, "r": 3, "delta": 0.295, "tp": 24, "tq": 2},
    ]
    live_heldout: list[dict[str, Any]] = []
    for cfg in live_regimes:
        wiener_ok = 0
        may_ok = 0
        mixed_ok = 0
        all_verified = True
        dims: list[int] = []
        lll_times: list[float] = []
        res_times: list[float] = []
        tot_times: list[float] = []
        may_dims: list[int] = []
        may_times: list[float] = []

        for seed in HELD_OUT_SEEDS:
            inst = generate_multipower_rsa(bits=cfg["bits"], r=cfg["r"], delta=cfg["delta"], seed=seed)
            n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
            exp_fac = {p: cfg["r"], q: 1}

            w_res = multipower_wiener_factor(n, e, r=cfg["r"])
            if w_res["solved"] and w_res["factors"] == exp_fac and verify_factorization(n, w_res["factors"]):
                wiener_ok += 1

            m_res = multipower_may_1var_factor(n, e, r=cfg["r"], delta_target=cfg["delta"], tp=min(14, cfg["tp"]))
            may_dims.append(m_res["dim"])
            may_times.append(m_res["elapsed_ms"])
            if m_res["solved"] and m_res["factors"] == exp_fac and verify_factorization(n, m_res["factors"]):
                may_ok += 1

            o_res = multipower_mixed_pq_factor(
                n, e, r=cfg["r"], delta_target=cfg["delta"], tp=cfg["tp"], tq=cfg["tq"]
            )
            dims.append(o_res["dim"])
            lll_times.append(o_res["lll_ms"])
            res_times.append(o_res["res_ms"])
            tot_times.append(o_res["elapsed_ms"])
            ver = bool(o_res["solved"] and o_res["factors"] == exp_fac and verify_factorization(n, o_res["factors"]))
            if ver:
                mixed_ok += 1
            else:
                all_verified = False

        rec = {
            **cfg,
            "n_seeds": len(HELD_OUT_SEEDS),
            "wiener_solved": wiener_ok,
            "may_1var_solved": may_ok,
            "mixed_solved": mixed_ok,
            "all_verified": all_verified,
            "dim": dims[0] if dims else 0,
            "may_dim": may_dims[0] if may_dims else 0,
            "median_lll_ms": _med(lll_times),
            "median_res_ms": _med(res_times),
            "median_elapsed_ms": _med(tot_times),
            "median_may_ms": _med(may_times),
        }
        live_heldout.append(rec)
        print(
            f"  [Live {cfg['label']}] Wiener={wiener_ok}/5, May-1var={may_ok}/5, "
            f"Mixed-PQ={mixed_ok}/5 (verified={all_verified}, dim={rec['dim']}, "
            f"LLL={rec['median_lll_ms']:.0f}ms, Res={rec['median_res_ms']:.1f}ms)",
            flush=True,
        )

    return {
        "convergence_r2": convergence_r2,
        "higher_r": higher_r,
        "unbalanced_r2": unbalanced_r2,
        "polytope_shape_r2": polytope_shape_r2,
        "live_heldout": live_heldout,
    }


def run_exp2_common_prime() -> dict[str, Any]:
    print("\n=== Exp 2: Common-Prime RSA Mixed-(G, M) Safe-Valley Frontier ===", flush=True)
    gamma_sweep: list[dict[str, Any]] = []
    for gamma in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        best = None
        for tg in (3, 6, 9, 12, 15):
            for tm in (3, 6, 9, 12, 15):
                cand = common_prime_mixed_gm_lp_bound(gamma, tg, tm)
                if best is None or cand["delta_max"] > best["delta_max"]:
                    best = cand
        assert best is not None
        unrav = common_prime_3d_unravelled_lp_bound(gamma, m=5)
        row = {
            "gamma": gamma,
            "wiener_asymptotic": best["wiener_asymptotic"],
            "modg_1var_asymptotic": best["modg_1var_asymptotic"],
            "unravelled_3d_delta_max": unrav["delta_max"],
            "unravelled_3d_dim": unrav["dim"],
            "mixed_gm_delta_max": best["delta_max"],
            "mixed_gm_tg": best["tg"],
            "mixed_gm_tm": best["tm"],
            "mixed_gm_dim": best["dim"],
        }
        gamma_sweep.append(row)
        print(
            f"  [gamma={gamma:.2f}] Wiener={row['wiener_asymptotic']:.4f}, ModG={row['modg_1var_asymptotic']:.4f}, "
            f"3D-modE={row['unravelled_3d_delta_max']:.4f}, Mixed-(G,M)={row['mixed_gm_delta_max']:.4f} "
            f"at ({row['mixed_gm_tg']},{row['mixed_gm_tm']})",
            flush=True,
        )

    shape_cp = common_prime_mixed_gm_lp_bound(0.30, 3, 3)
    shape_cp_1d = common_prime_mixed_gm_lp_bound(0.30, 3, 0)
    polytope_shape_cp = {
        "mixed_3_3": [{"a": a, "b": b, "cn": cn} for a, b, cn in shape_cp["shift_meta"]],
        "modg_3_0": [{"a": a, "b": b, "cn": cn} for a, b, cn in shape_cp_1d["shift_meta"]],
        "gamma": 0.30,
        "delta_max": shape_cp["delta_max"],
        "dim": shape_cp["dim"],
    }

    live_regimes = [
        {"label": "cp_512_g25_d138", "bits": 512, "gamma": 0.25, "delta": 0.138, "tg": 3, "tm": 3},
        {"label": "cp_512_g30_d145", "bits": 512, "gamma": 0.30, "delta": 0.145, "tg": 3, "tm": 3},
        {"label": "cp_512_g35_d150", "bits": 512, "gamma": 0.35, "delta": 0.150, "tg": 3, "tm": 2},
    ]
    live_heldout: list[dict[str, Any]] = []
    for cfg in live_regimes:
        wiener_ok = 0
        modg_ok = 0
        mixed_ok = 0
        all_verified = True
        dims: list[int] = []
        lll_times: list[float] = []
        res_times: list[float] = []
        tot_times: list[float] = []

        for seed in HELD_OUT_SEEDS:
            inst = generate_common_prime_rsa(bits=cfg["bits"], gamma=cfg["gamma"], delta=cfg["delta"], seed=seed)
            n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
            exp_fac = {p: 1, q: 1}

            w_res = common_prime_wiener_factor(n, e)
            if w_res["solved"] and w_res["factors"] == exp_fac and verify_factorization(n, w_res["factors"]):
                wiener_ok += 1

            g_res = common_prime_modg_1var_factor(n, e, gamma=cfg["gamma"], delta_target=cfg["delta"], tg=4)
            if g_res["solved"] and g_res["factors"] == exp_fac and verify_factorization(n, g_res["factors"]):
                modg_ok += 1

            o_res = common_prime_mixed_gm_factor(
                n, e, gamma=cfg["gamma"], delta_target=cfg["delta"], tg=cfg["tg"], tm=cfg["tm"]
            )
            dims.append(o_res["dim"])
            lll_times.append(o_res["lll_ms"])
            res_times.append(o_res["res_ms"])
            tot_times.append(o_res["elapsed_ms"])
            ver = bool(o_res["solved"] and o_res["factors"] == exp_fac and verify_factorization(n, o_res["factors"]))
            if ver:
                mixed_ok += 1
            else:
                all_verified = False

        rec = {
            **cfg,
            "n_seeds": len(HELD_OUT_SEEDS),
            "wiener_solved": wiener_ok,
            "modg_1var_solved": modg_ok,
            "mixed_gm_solved": mixed_ok,
            "all_verified": all_verified,
            "dim": dims[0] if dims else 0,
            "median_lll_ms": _med(lll_times),
            "median_res_ms": _med(res_times),
            "median_elapsed_ms": _med(tot_times),
        }
        live_heldout.append(rec)
        print(
            f"  [Live {cfg['label']}] Wiener={wiener_ok}/5, ModG-1var={modg_ok}/5, "
            f"Mixed-(G,M)={mixed_ok}/5 (verified={all_verified}, dim={rec['dim']}, "
            f"LLL={rec['median_lll_ms']:.0f}ms, Res={rec['median_res_ms']:.1f}ms)",
            flush=True,
        )

    return {
        "gamma_sweep": gamma_sweep,
        "polytope_shape_cp": polytope_shape_cp,
        "live_heldout": live_heldout,
    }


def run_exp3_3d_pke_and_crt() -> dict[str, Any]:
    print("\n=== Exp 3: 3D Multi-Power Double-Impossible Zone, CRT-RSA & LP Audit ===", flush=True)
    mp_3d_pke_sweep: list[dict[str, Any]] = []
    for beta in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        best = None
        for tq in (0, 2, 3):
            cand = multipower_3d_pke_lp_bound(8, tq, beta)
            if best is None or cand["delta_max"] > best["delta_max"]:
                best = cand
        assert best is not None
        mp_3d_pke_sweep.append(
            {
                "beta": beta,
                "z_exp": best["z_exp"],
                "best_tq": best["tq"],
                "delta_max": best["delta_max"],
                "dim": best["dim"],
                "may_asymptotic": 2.0 / 9.0,
                "coppersmith_prime_threshold": 1.0 / 3.0,
            }
        )
        print(f"  [3D MP-PKE beta={beta:.2f}] delta_max={best['delta_max']:.4f} (tq={best['tq']}, dim={best['dim']})", flush=True)

    mp_3d_live: list[dict[str, Any]] = []
    for cfg in (
        {"label": "mp3d_384_b30_d226", "bits": 384, "beta": 0.30, "delta": 0.226, "tp": 6, "tq": 0},
        {"label": "mp3d_384_b32_d232", "bits": 384, "beta": 0.32, "delta": 0.232, "tp": 6, "tq": 0},
    ):
        solved_cnt = 0
        all_ver = True
        dims: list[int] = []
        lll_ms: list[float] = []
        res_ms: list[float] = []
        for seed in HELD_OUT_SEEDS:
            inst = generate_multipower_rsa(bits=cfg["bits"], r=2, delta=cfg["delta"], seed=seed)
            n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
            p_approx, z_half = make_centered_p_approx(p, cfg["beta"])
            res = multipower_3d_pke_factor(n, e, p_approx, z_half, cfg["beta"], cfg["delta"], cfg["tp"], cfg["tq"])
            dims.append(res["dim"])
            lll_ms.append(res["lll_ms"])
            res_ms.append(res["res_ms"])
            if res["solved"] and res["factors"] == {p: 2, q: 1} and verify_factorization(n, res["factors"]):
                solved_cnt += 1
            else:
                all_ver = False
        rec = {
            **cfg,
            "n_seeds": len(HELD_OUT_SEEDS),
            "solved": solved_cnt,
            "all_verified": all_ver,
            "dim": dims[0] if dims else 0,
            "median_lll_ms": _med(lll_ms),
            "median_res_ms": _med(res_ms),
        }
        mp_3d_live.append(rec)
        print(
            f"  [Live {cfg['label']}] solved={solved_cnt}/5 (verified={all_ver}, LLL={rec['median_lll_ms']:.0f}ms)",
            flush=True,
        )

    crt_sweep: list[dict[str, Any]] = []
    for alpha in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        modp = crt_rsa_modp_lp_bound(alpha, m=8)
        pke3 = crt_rsa_3d_pke_lp_bound(alpha, 0.40, m=5)
        crt_sweep.append(
            {
                "alpha": alpha,
                "bm_linear": modp["bm_linear"],
                "modp_lp_m8": modp["delta_max"],
                "modp_dim": modp["dim"],
                "pke3_b40_m5": pke3["delta_max"],
                "pke3_dim": pke3["dim"],
            }
        )

    crt_live: list[dict[str, Any]] = []
    for cfg in (
        {"label": "crt_512_a65_d115", "bits": 512, "alpha": 0.65, "delta": 0.115},
        {"label": "crt_512_a75_d085", "bits": 512, "alpha": 0.75, "delta": 0.085},
    ):
        solved_cnt = 0
        all_ver = True
        lll_ms = []
        tot_ms = []
        for seed in HELD_OUT_SEEDS:
            inst = generate_crt_rsa(bits=cfg["bits"], alpha=cfg["alpha"], delta=cfg["delta"], seed=seed)
            n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
            res = crt_rsa_bm_linear_factor(n, e, alpha=cfg["alpha"], delta_target=cfg["delta"])
            lll_ms.append(res["lll_ms"])
            tot_ms.append(res["elapsed_ms"])
            if res["solved"] and res["factors"] == {p: 1, q: 1} and verify_factorization(n, res["factors"]):
                solved_cnt += 1
            else:
                all_ver = False
        rec = {
            **cfg,
            "n_seeds": len(HELD_OUT_SEEDS),
            "solved": solved_cnt,
            "all_verified": all_ver,
            "median_lll_ms": _med(lll_ms),
            "median_elapsed_ms": _med(tot_ms),
        }
        crt_live.append(rec)
        print(f"  [Live CRT {cfg['label']}] solved={solved_cnt}/5 (LLL={rec['median_lll_ms']:.2f}ms)", flush=True)

    tightness = crt_rsa_tightness_audit()
    return {
        "mp_3d_pke_sweep": mp_3d_pke_sweep,
        "mp_3d_live_heldout": mp_3d_live,
        "crt_rsa_alpha_sweep": crt_sweep,
        "crt_rsa_live_heldout": crt_live,
        "lp_tightness_audit": tightness,
    }


def _build_pool_rows_2var(
    pool_nodes: list[tuple[int, int]],
    g1: dict[tuple[int, int], int],
    g2: dict[tuple[int, int], int],
    scale_mod: int,
    cn_fn: Any,
    x_bound: int,
    y_bound: int,
) -> list[list[int]]:
    max_a = max(a for a, _ in pool_nodes)
    max_b = max(b for _, b in pool_nodes)
    g1p = [poly_pow_mv(g1, a, 2) for a in range(max_a + 1)]
    g2p = [poly_pow_mv(g2, b, 2) for b in range(max_b + 1)]
    xp = [pow(x_bound, a) for a in range(max_a + 1)]
    yp = [pow(y_bound, b) for b in range(max_b + 1)]
    col_idx = {v: i for i, v in enumerate(pool_nodes)}
    rows: list[list[int]] = []
    for a, b in pool_nodes:
        cn = cn_fn(a, b)
        sm = pow(scale_mod, cn)
        row = [0] * len(pool_nodes)
        for (ca, cb), coeff in poly_mul_mv(g1p[a], g2p[b]).items():
            if (ca, cb) not in col_idx:
                raise ValueError(f"Shift pool is not multiplicatively closed: missing {(ca, cb)} for shift {(a, b)}")
            row[col_idx[(ca, cb)]] = coeff * sm * xp[ca] * yp[cb]
        rows.append(row)
    return rows


def run_exp4_schur_gram() -> dict[str, Any]:
    print("\n=== Exp 4: Exact mpmath Schur Gram-Volume Non-Triangular Search ===", flush=True)
    comparisons: list[dict[str, Any]] = []

    # 4A: Multi-Power N = p^2 q (tp=8, tq=3) at delta in {0.200, 0.212}
    for delta in (0.200, 0.212):
        inst = generate_multipower_rsa(bits=256, r=2, delta=delta, seed=9001)
        n, e, p, q = inst["n"], inst["e"], inst["p"], inst["q"]
        tp, tq = 8, 3
        lp = multipower_mixed_lp_bound(2, tp, tq)
        lp_set = set(lp["active_monoms"])
        pool_nodes = sorted(
            {(a, b) for a in range(tp + 2) for b in range(tq + 2) if a + b <= tp + 1},
            key=lambda v: (v[0] + v[1], v[1]),
        )
        d0 = pow(e, -1, n)
        x_b = int_pow_frac(n, delta)
        y_b = int_pow_frac(n, delta + 2.0 / 3.0)
        rows = _build_pool_rows_2var(
            pool_nodes,
            {(1, 0): 1, (0, 0): -d0},
            {(0, 1): 1, (1, 0): e, (0, 0): -1},
            n,
            lambda a, b: max(0, tq - b, math.ceil((tp - a - 2 * b) / 2)),
            x_b,
            y_b,
        )
        core = [i for i, v in enumerate(pool_nodes) if v[0] + v[1] <= 2 and v in lp_set]
        core_set = set(core)
        cand = [i for i in range(len(pool_nodes)) if i not in core_set]
        target_log2_w = tp * math.log2(p) + tq * math.log2(q)
        lp_idx = [i for i, v in enumerate(pool_nodes) if v in lp_set]
        lp_init_cand = [i for i in lp_idx if i not in core_set]
        lp_eval = evaluate_subset_gram_slack(rows, lp_idx, target_log2_w, n.bit_length())
        schur = mv_schur_gram_search(
            rows, core, cand, target_log2_w, n.bit_length(), n_steps=160, seed=42, init_cand_indices=lp_init_cand
        )
        rec = {
            "frontier": "Multi-Power N=p^2 q (8,3)",
            "delta": delta,
            "bits": n.bit_length(),
            "lp_dim": lp_eval["n_rows"],
            "lp_gram_slack": lp_eval["finite_slack"],
            "schur_n_rows": schur["n_rows"],
            "schur_n_cols": schur["n_cols"],
            "is_square": schur["is_square"],
            "schur_gram_slack": schur["gram_finite_slack"],
            "delta_slack": schur["gram_finite_slack"] - lp_eval["finite_slack"],
        }
        comparisons.append(rec)
        print(
            f"  [MP delta={delta:.3f}] LP(dim={rec['lp_dim']}) slack={rec['lp_gram_slack']:+.4f} vs "
            f"Schur({rec['schur_n_rows']}x{rec['schur_n_cols']}) slack={rec['schur_gram_slack']:+.4f} "
            f"(diff={rec['delta_slack']:+.4f})",
            flush=True,
        )

    # 4B: Common-Prime RSA (gamma=0.30, tg=3, tm=3) at delta in {0.145, 0.160}
    for delta in (0.145, 0.160):
        inst = generate_common_prime_rsa(bits=256, gamma=0.30, delta=delta, seed=9001)
        n, e, big_g = inst["n"], inst["e"], inst["big_g"]
        k_mod = (n - 1) // math.gcd(e, n - 1)
        m_mod = k_mod // big_g
        tg, tm = 3, 3
        lp = common_prime_mixed_gm_lp_bound(0.30, tg, tm)
        lp_set = set(lp["active_monoms"])
        pool_nodes = sorted(
            {(a, b) for a in range(tg + tm + 3) for b in range(tg + tm + 3) if a + b <= tg + tm + 2},
            key=lambda v: (v[0] + v[1], v[1]),
        )
        d0 = pow(e, -1, k_mod)
        x_b = int_pow_frac(n, delta)
        v_b = max(4, (260 * e * x_b) // (100 * math.isqrt(n)))
        rows = _build_pool_rows_2var(
            pool_nodes,
            {(1, 0): 1, (0, 0): -d0},
            {(0, 1): 1, (1, 0): e, (0, 0): -1},
            k_mod,
            lambda a, b: max(0, tg - a, tm - b),
            x_b,
            v_b,
        )
        core = [i for i, v in enumerate(pool_nodes) if v[0] + v[1] <= 2 and v in lp_set]
        core_set = set(core)
        cand = [i for i in range(len(pool_nodes)) if i not in core_set]
        target_log2_w = tg * math.log2(big_g) + tm * math.log2(m_mod)
        lp_idx = [i for i, v in enumerate(pool_nodes) if v in lp_set]
        lp_init_cand = [i for i in lp_idx if i not in core_set]
        lp_eval = evaluate_subset_gram_slack(rows, lp_idx, target_log2_w, n.bit_length())
        schur = mv_schur_gram_search(
            rows, core, cand, target_log2_w, n.bit_length(), n_steps=160, seed=42, init_cand_indices=lp_init_cand
        )
        rec = {
            "frontier": "Common-Prime g=0.30 (3,3)",
            "delta": delta,
            "bits": n.bit_length(),
            "lp_dim": lp_eval["n_rows"],
            "lp_gram_slack": lp_eval["finite_slack"],
            "schur_n_rows": schur["n_rows"],
            "schur_n_cols": schur["n_cols"],
            "is_square": schur["is_square"],
            "schur_gram_slack": schur["gram_finite_slack"],
            "delta_slack": schur["gram_finite_slack"] - lp_eval["finite_slack"],
        }
        comparisons.append(rec)
        print(
            f"  [CP delta={delta:.3f}] LP(dim={rec['lp_dim']}) slack={rec['lp_gram_slack']:+.4f} vs "
            f"Schur({rec['schur_n_rows']}x{rec['schur_n_cols']}) slack={rec['schur_gram_slack']:+.4f} "
            f"(diff={rec['delta_slack']:+.4f})",
            flush=True,
        )

    return {"comparisons": comparisons}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multivariate Coppersmith Polytope Discovery Benchmarks")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of experiments to run (exp1,exp2,exp3,exp4).",
    )
    args = parser.parse_args()
    selected = (
        {s.strip().lower() for s in args.only.split(",") if s.strip()}
        if args.only
        else {"exp1", "exp2", "exp3", "exp4"}
    )
    valid = {"exp1", "exp2", "exp3", "exp4"}
    unknown = selected - valid
    if unknown:
        raise ValueError(f"Unknown --only experiment keys: {sorted(unknown)}")

    t_start = time.perf_counter()
    if args.only and RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text())
        results["meta"]["held_out_seeds"] = list(HELD_OUT_SEEDS)
        results["meta"]["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    else:
        results = {
            "meta": {
                "held_out_seeds": list(HELD_OUT_SEEDS),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        }

    if "exp1" in selected:
        results["exp1_multipower_frontier"] = run_exp1_multipower()
    if "exp2" in selected:
        results["exp2_common_prime_frontier"] = run_exp2_common_prime()
    if "exp3" in selected:
        results["exp3_3d_double_impossible_and_crt"] = run_exp3_3d_pke_and_crt()
    if "exp4" in selected:
        results["exp4_schur_gram_nontriangular"] = run_exp4_schur_gram()

    results["meta"]["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {RESULTS_PATH} in {results['meta']['total_elapsed_s']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
