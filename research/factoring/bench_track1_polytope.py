"""Track 1 benchmark: C99 CRT resultant, LP & Gram-volume polytopes, BKZ, & open frontiers."""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

from research.factoring.boneh_durfee import (
    boneh_durfee_factor,
    generate_small_d_rsa,
    wiener_attack,
)
from research.factoring.coppersmith import coppersmith_high_bits
from research.factoring.math_utils import verify_factorization
from research.factoring.native_lll import bkz_gmp_c, lll_gmp_c
from research.factoring.polytope_discover import (
    compare_unravellings,
    crt_small_dp_factor,
    discover_crt_dp_shifts,
    generate_crt_rsa,
    hill_climb_general_bd,
    joint_partial_bd_factor,
    lp_max_delta,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def run_exp1_1_native_speedup() -> dict[str, Any]:
    print("\n=== Exp 1.1: C99 Multi-Modular CRT Resultant vs SymPy dmp_resultant ===")
    configs = [
        (256, 0.260, 4, [3]),
        (512, 0.265, 5, [3, 5]),
        (1024, 0.260, 4, [3]),
        (2048, 0.260, 4, [3]),
        (512, 0.268, 6, [3, 5]),
    ]
    rows: list[dict[str, Any]] = []
    for bits, delta, m_val, km in configs:
        rsa = generate_small_d_rsa(bits, delta, random.Random(1100 + bits + int(round(delta * 1000))))
        n, e = int(rsa["n"]), int(rsa["e"])

        r_sym = boneh_durfee_factor(
            n, e, delta, m=m_val, k_mins=km, use_native_resultant=False
        )
        r_c99 = boneh_durfee_factor(
            n, e, delta, m=m_val, k_mins=km, use_native_resultant=True
        )
        if not (r_sym["solved"] and r_c99["solved"]):
            raise AssertionError(f"Expected both solvers to solve {(bits, delta, m_val)}")
        if r_c99["factor"] not in (rsa["p"], rsa["q"]):
            raise AssertionError(f"Invalid factor for {(bits, delta, m_val)}")
        speedup = r_sym["t_res_ms"] / max(0.01, r_c99["t_res_ms"])
        row = {
            "bits": bits,
            "digits": len(str(n)),
            "delta": delta,
            "m": m_val,
            "dim": r_c99["dim"],
            "k_mins": km,
            "solved": bool(r_c99["solved"]),
            "sympy_res_ms": r_sym["t_res_ms"],
            "c99_res_ms": r_c99["t_res_ms"],
            "res_speedup_x": speedup,
            "t_lll_ms": r_c99["t_lll_ms"],
            "total_sympy_ms": r_sym["elapsed_ms"],
            "total_c99_ms": r_c99["elapsed_ms"],
        }
        rows.append(row)
        print(
            f"  {bits:4d}b @ δ={delta:.3f} m={m_val}: SymPy_res={row['sympy_res_ms']:7.1f}ms -> "
            f"C99_res={row['c99_res_ms']:6.1f}ms ({speedup:5.1f}x) | Total={row['total_c99_ms']:7.1f}ms"
        )
    return {"rows": rows}


def run_exp1_2_lp_and_nontriangular() -> dict[str, Any]:
    print("\n=== Exp 1.2: Continuous LP Bounds & Non-Triangular Gram-Volume Discovery ===")
    lp_rows: list[dict[str, Any]] = []
    for m_val in [3, 4, 5, 6, 7, 8, 10]:
        lp_raw = lp_max_delta(m_val, eta=0.5, use_unravel=False)
        lp_unr = lp_max_delta(m_val, eta=0.5, use_unravel=True)
        lo, hi = 0.20, 0.30
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if hill_climb_general_bd(m_val, mid, 0.5, 1_000_000)["best_eval"]["asymptotic_slack"] > 0.0:
                lo = mid
            else:
                hi = mid
        tri_asym = round(lo, 6)
        row = {
            "m": m_val,
            "lp_raw": lp_raw,
            "tri_asym": tri_asym,
            "lp_unravel": lp_unr,
            "gap_lp_vs_tri": round(lp_unr - tri_asym, 6),
        }
        lp_rows.append(row)
        print(
            f"  m={m_val:2d}: lp_raw={lp_raw:.4f} | tri_asym={tri_asym:.4f} | "
            f"lp_unravel={lp_unr:.4f} (gap={row['gap_lp_vs_tri']:+.4f})"
        )

    gram_comparisons: list[dict[str, Any]] = []
    for delta, m_val in [(0.255, 4), (0.260, 5)]:
        rsa = generate_small_d_rsa(512, delta, random.Random(1200 + m_val))
        cmp_res = compare_unravellings(int(rsa["n"]), int(rsa["e"]), delta, m=m_val)
        gram_comparisons.append(cmp_res)
        tri = cmp_res["triangular_unravelled"]
        nt_u = cmp_res["nontriangular_unravelled"]
        nt_r = cmp_res["nontriangular_raw_xy"]
        print(
            f"  512b @ δ={delta:.3f} m={m_val}: tri({tri['dim']}x{tri['dim']}, slack={tri['gram_finite_slack']:+.4f}) | "
            f"nt_unravel({nt_u['n_rows']}x{nt_u['n_cols']}, sq={nt_u['is_square']}, slack={nt_u['gram_finite_slack']:+.4f}) | "
            f"nt_raw_xy({nt_r['n_rows']}x{nt_r['n_cols']}, sq={nt_r['is_square']}, slack={nt_r['gram_finite_slack']:+.4f})"
        )

    return {"lp_curves": lp_rows, "gram_comparisons": gram_comparisons}


def run_exp1_3_live_record_and_bkz() -> dict[str, Any]:
    print("\n=== Exp 1.3: Live m=7 Records with C99 CRT & LLL vs BKZ Benchmark ===")
    record_rows: list[dict[str, Any]] = []
    for delta in [0.270, 0.272]:
        rsa = generate_small_d_rsa(512, delta, random.Random(7000 + int(round(delta * 1000))))
        res = boneh_durfee_factor(
            int(rsa["n"]),
            int(rsa["e"]),
            delta,
            m=7,
            k_mins=[3, 5, 7],
            use_native_resultant=True,
        )
        ok = bool(
            res["solved"]
            and verify_factorization(int(rsa["n"]), {res["factor"]: 1, int(rsa["n"]) // res["factor"]: 1})
        )
        row = {
            "bits": 512,
            "delta": delta,
            "m": 7,
            "dim": res["dim"],
            "k_mins": res["k_mins"],
            "solved": ok,
            "elapsed_ms": res["elapsed_ms"],
            "t_lll_ms": res["t_lll_ms"],
            "t_res_ms": res["t_res_ms"],
        }
        record_rows.append(row)
        print(
            f"  512b δ={delta:.3f} m=7 dim={res['dim']}: solved={ok} "
            f"elapsed={res['elapsed_ms']:.1f}ms (LLL={res['t_lll_ms']:.1f}ms, C99_res={res['t_res_ms']:.1f}ms)"
        )

    # Hard 28-dim knapsack SVP basis: LLL vs BKZ-8 vs BKZ-12
    rng = random.Random(2026)
    dim = 28
    weights = [rng.randint(1 << 28, 1 << 32) for _ in range(dim - 1)]
    sol = [rng.choice([0, 1]) for _ in range(dim - 1)]
    target = sum(w * s for w, s in zip(weights, sol))
    basis = []
    for i, w in enumerate(weights):
        row = [0] * (dim + 1)
        row[i] = 2
        row[-1] = 100 * w
        basis.append(row)
    basis.append([1] * (dim - 1) + [1, 100 * target])

    knapsack_rows: list[dict[str, Any]] = []
    for beta_val in [0, 8, 12]:
        t0 = time.perf_counter()
        if beta_val == 0:
            red = lll_gmp_c(basis, delta=0.99)
        else:
            red = bkz_gmp_c(basis, beta=beta_val, max_tours=3, delta=0.99)
        ms = (time.perf_counter() - t0) * 1000.0
        nrm = math.sqrt(sum(v * v for v in red[0]))
        knapsack_rows.append({"beta": beta_val, "norm_row0": nrm, "elapsed_ms": ms})
        print(f"  Knapsack 28-dim beta={beta_val:2d}: ||b_0||={nrm:8.2f}, time={ms:.1f}ms")

    # 512b delta=0.265 m=5 (dim=25) LLL vs BKZ-8 vs BKZ-10
    rsa_b = generate_small_d_rsa(512, 0.265, random.Random(51265))
    bd_bkz_rows: list[dict[str, Any]] = []
    for beta_val in [0, 8, 10]:
        res_b = boneh_durfee_factor(
            int(rsa_b["n"]),
            int(rsa_b["e"]),
            0.265,
            m=5,
            k_mins=[3, 5],
            use_bkz_beta=beta_val,
            bkz_tours=2,
            use_native_resultant=True,
        )
        bd_bkz_rows.append(
            {
                "beta": beta_val,
                "solved": bool(res_b["solved"]),
                "t_reduce_ms": res_b["t_lll_ms"],
                "t_res_ms": res_b["t_res_ms"],
                "elapsed_ms": res_b["elapsed_ms"],
            }
        )
        print(
            f"  BD 512b δ=0.265 m=5 (dim=25) beta={beta_val:2d}: solved={res_b['solved']} "
            f"reduce={res_b['t_lll_ms']:.1f}ms total={res_b['elapsed_ms']:.1f}ms"
        )

    return {"m7_records": record_rows, "knapsack_bkz": knapsack_rows, "bd_bkz": bd_bkz_rows}


def run_exp1_4_open_frontiers() -> dict[str, Any]:
    print("\n=== Exp 1.4A: Double-Impossible Zone (Joint Partial-Prime + Small-d) ===")
    joint_specs = [
        (512, 0.00, 0.260, 5, 2),
        (512, 0.10, 0.290, 4, 2),
        (512, 0.15, 0.310, 4, 2),
        (512, 0.20, 0.330, 4, 2),
        (512, 0.30, 0.370, 5, 2),
        (512, 0.40, 0.415, 5, 2),
        (1024, 0.20, 0.330, 4, 1),
    ]
    joint_rows: list[dict[str, Any]] = []
    for bits, leak, delta, m_j, n_keys in joint_specs:
        copp_s = 0
        bd_s = 0
        joint_s = 0
        times: list[float] = []
        eta_val = 0.5 * (1.0 - leak)
        asym_lim = 1.0 - math.sqrt(eta_val)
        for k_i in range(n_keys):
            rsa = generate_small_d_rsa(bits, delta, random.Random(9000 + bits + int(leak * 1000) + k_i))
            n, e, p, q = int(rsa["n"]), int(rsa["e"]), int(rsa["p"]), int(rsa["q"])
            p_bits = p.bit_length()
            u_bits = round(p_bits * (1.0 - leak))
            p_hi = (p >> u_bits) << u_bits

            if leak > 0.0:
                c_res = coppersmith_high_bits(n, p_hi, u_bits, m=3, t=3, centered=True)
                if c_res["solved"]:
                    copp_s += 1
            b_res = boneh_durfee_factor(n, e, delta, m=m_j, use_hillclimb=True)
            if b_res["solved"]:
                bd_s += 1

            j_res = joint_partial_bd_factor(n, e, p_hi, u_bits, delta, m=m_j)
            if j_res["solved"] and verify_factorization(n, {j_res["factor"]: 1, n // j_res["factor"]: 1}):
                joint_s += 1
            else:
                raise AssertionError(f"Joint solver failed on {(bits, leak, delta, m_j)}")
            times.append(j_res["elapsed_ms"])

        med_ms = statistics.median(times)
        row = {
            "bits": bits,
            "leak_pct": round(leak * 100, 1),
            "delta": delta,
            "m": m_j,
            "eta": eta_val,
            "theoretical_limit": asym_lim,
            "total": n_keys,
            "coppersmith_solved": copp_s,
            "bd_solved": bd_s,
            "joint_solved": joint_s,
            "median_ms": med_ms,
        }
        joint_rows.append(row)
        print(
            f"  {bits:4d}b leak={int(leak*100):2d}% δ={delta:.3f} (lim={asym_lim:.3f}): "
            f"Copp={copp_s}/{n_keys} BD={bd_s}/{n_keys} Joint={joint_s}/{n_keys} ({med_ms:.1f}ms)"
        )

    print("\n=== Exp 1.4B: CRT-RSA Small-d_p Frontier (512-bit, Cooperative GCD Extraction) ===")
    crt_specs = [
        (0.52, 0.055, 6, 3),
        (0.55, 0.045, 6, 3),
        (0.58, 0.032, 6, 3),
    ]
    crt_rows: list[dict[str, Any]] = []
    for alpha, delta_dp, m_c, n_keys in crt_specs:
        w_s = 0
        c_s = 0
        times: list[float] = []
        methods: list[str] = []
        cfg = discover_crt_dp_shifts(m_c, alpha, delta_dp, 512)
        for k_i in range(n_keys):
            rsa = generate_crt_rsa(512, alpha=alpha, delta_dp=delta_dp, rng=random.Random(3000 + int(alpha * 100) + k_i))
            n, e, p, q = int(rsa["n"]), int(rsa["e"]), int(rsa["p"]), int(rsa["q"])
            if wiener_attack(n, e)["solved"]:
                w_s += 1
            res_c = crt_small_dp_factor(n, e, delta_dp + 0.003, m=m_c, s=cfg["s"], t=cfg["t"])
            if res_c["solved"] and verify_factorization(n, {res_c["factor"]: 1, n // res_c["factor"]: 1}):
                c_s += 1
                methods.append(str(res_c["method_used"]))
            else:
                raise AssertionError(f"CRT-RSA failed at alpha={alpha}, delta_dp={delta_dp}")
            times.append(res_c["elapsed_ms"])
        row = {
            "bits": 512,
            "alpha": alpha,
            "delta_dp": delta_dp,
            "m": m_c,
            "s": cfg["s"],
            "t": cfg["t"],
            "dim": cfg["dim"],
            "finite_slack": cfg["finite_slack"],
            "total": n_keys,
            "wiener_solved": w_s,
            "crt_solved": c_s,
            "methods_used": methods,
            "median_ms": statistics.median(times),
        }
        crt_rows.append(row)
        print(
            f"  α={alpha:.2f} δ_dp={delta_dp:.3f} (m={m_c}, s={cfg['s']}, t={cfg['t']}, dim={cfg['dim']}): "
            f"Wiener={w_s}/{n_keys} CRT={c_s}/{n_keys} med={row['median_ms']:.1f}ms ({methods})"
        )

    return {"joint_partial_bd": joint_rows, "crt_rsa": crt_rows}


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "exp1_1_native_speedup": run_exp1_1_native_speedup(),
        "exp1_2_lp_and_nontriangular": run_exp1_2_lp_and_nontriangular(),
        "exp1_3_live_record_and_bkz": run_exp1_3_live_record_and_bkz(),
        "exp1_4_open_frontiers": run_exp1_4_open_frontiers(),
    }
    total_s = time.perf_counter() - t0
    payload["total_runtime_s"] = round(total_s, 2)

    out_path = RESULTS_DIR / "factoring_track1_polytope.json"
    tmp_path = RESULTS_DIR / "factoring_track1_polytope.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2))
    tmp_path.replace(out_path)
    print(f"\nSaved {out_path} in {total_s:.1f}s")


if __name__ == "__main__":
    main()
