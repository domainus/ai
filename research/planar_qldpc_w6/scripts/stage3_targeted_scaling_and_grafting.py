"""Stage 3C/3D: Analytical Sweet-Spot Scaling + Multi-Start Lattice Grafting + Triple-Oracle Falsification.

1. Tests analytical sweet-spot heights (M_y = 12, 13, 15) for Family 1 (3x4, k=12, period-3 vertical string)
   and top 4x4 k=15 / k=18 families from `results/stage3_certified_ungrafted.json`.
2. Selects the strongest Pareto-dominating ungrafted codes across n bands [90..350].
3. Applies multi-start strict r=1 locality- & weight-preserving lattice grafting (w <= 6, bbox <= (Bx, By)).
4. Runs Hostile Falsification:
     - Exact structural & 2D open-boundary bounding-box audit
     - Oracle 1: CryptoMiniSat 5 (exact UNSAT below d + SAT witness at d)
     - Oracle 2: PySAT CaDiCaL 1.9.5 (independent pure CNF exact proof)
     - Oracle 3: HiGHS zero-gap MILP (independent LP branch-and-bound proof on flagship compact codes)
5. Saves self-contained JSON artifacts in `artifacts/codes/`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.css_code import CSSCode, build_tile_code
from src.distance import (
    exact_distance_cryptominisat,
    exact_distance_highs,
    verify_exact_min_distance_pysat,
)
from src.grafting import graft_code_randomized
from scripts.stage3_certify_and_graft import compare_against_sota
from scripts.stage3_graft_and_falsify import (
    hostile_audit,
    is_in_liang_restricted_ansatz,
    save_artifact_code,
)


def _graft_worker(args):
    base_code, d_target, Bx, By, seed = args
    g = graft_code_randomized(
        base_code,
        d_target=d_target,
        max_weight=6,
        max_bbox=(Bx, By),
        allow_r2=False,
        fast_trials=60,
        seed=seed,
        exact_check_every_step=False,
        threads=1,
    )
    return g.n, g


def main() -> None:
    sota = json.loads(Path("results/published_sota_frontier.json").read_text())
    ungrafted = json.loads(Path("results/stage3_certified_ungrafted.json").read_text())

    # 1. Test analytical sweet-spot M_y=12 (L_y=15, d_predicted=10) for Family 1 (3x4, k=12)
    f1 = [(0, 0), (1, 1), (2, 3)]
    g1 = [(0, 3), (1, 1), (2, 0)]
    print("=== Testing Analytical Period-3 Sweet Spots for Family 1 (3x4, k=12) ===")
    for mx, my in [(6, 12), (7, 12), (8, 12)]:
        c = build_tile_code(3, 4, mx, my, f1, g1, prune=True)
        res = exact_distance_cryptominisat(c, threads=8, seed_trials=150, min_distance_only=True)
        cmp = compare_against_sota(c.n, c.k, res.d, sota)
        print(
            f"  Fam1 M={mx}x{my} -> EXACT [[{c.n:3d},{c.k:2d},{res.d:2d}]] "
            f"(dx={res.dx},dz={res.dz}) kd2/n={cmp['kd2_n']:.3f} [{res.elapsed_sec:.2f}s] "
            f"beats_T1={cmp['beats_table1_same_kd']} (T1={cmp['pub_ungrafted_n_at_same_kd']})"
        )
        ungrafted.append({
            "Bx": 3, "By": 4, "Mx": mx, "My": my,
            "n": c.n, "k": c.k, "d": res.d, "dx": res.dx, "dz": res.dz,
            "kd2_n": cmp["kd2_n"],
            "max_check_weight": c.max_check_weight,
            "max_qubit_degree": c.max_qubit_degree,
            "bbox": list(c.max_bounding_box()),
            "outside_liang_ansatz": True,
            "f": [list(t) for t in f1],
            "g": [list(t) for t in g1],
            "cms5_sec": round(res.elapsed_sec, 3),
            "comparison": cmp,
        })

    # Re-save enriched ungrafted table
    ungrafted.sort(key=lambda x: x["kd2_n"], reverse=True)
    Path("results/stage3_certified_ungrafted.json").write_text(json.dumps(ungrafted, indent=2))

    # 2. Pick top diverse Pareto-dominating codes across n-bands & families
    # Deduplicate by (n, k, d) keeping smallest bounding box
    unique = {}
    for e in ungrafted:
        key = (e["n"], e["k"], e["d"])
        if key not in unique or (e["Bx"] * e["By"] < unique[key]["Bx"] * unique[key]["By"]):
            unique[key] = e

    # Select Pareto-undominated entries with kd2_n >= 3.30 (plus best per n-band)
    cands = sorted(unique.values(), key=lambda x: x["kd2_n"], reverse=True)
    selected = []
    seen_nk = set()
    for e in cands:
        # Must beat published ungrafted record OR beat Table 1 at same (k, d) OR be a new k>=15 family with high kd2/n
        cmp = e["comparison"]
        is_breakthrough = (
            cmp["beats_table1_same_kd"]
            or cmp["kd2_n"] > cmp["best_pub_ungrafted_kd2n_at_n_le"]
            or (e["k"] >= 14 and e["kd2_n"] >= 3.2)
        )
        if not is_breakthrough:
            continue
        nk_key = (e["Bx"], e["By"], e["k"], e["d"])
        if nk_key in seen_nk:
            continue
        seen_nk.add(nk_key)
        selected.append(e)
        if len(selected) >= 7:
            break

    print(f"\n=== Grafting & Multi-Oracle Falsification on {len(selected)} Flagship Codes ===")
    final_winners = []

    for idx, e in enumerate(selected):
        Bx, By, Mx, My = e["Bx"], e["By"], e["Mx"], e["My"]
        f_terms = [tuple(t) for t in e["f"]]
        g_terms = [tuple(t) for t in e["g"]]
        base_name = f"PlanarW6_{Bx}x{By}_n{e['n']}_k{e['k']}_d{e['d']}"
        base_code = build_tile_code(Bx, By, Mx, My, f_terms, g_terms, prune=True, name=base_name)
        outside = not is_in_liang_restricted_ansatz(e["f"], e["g"])

        print(
            f"\n[{idx+1}/{len(selected)}] {base_name} | kd2/n={e['kd2_n']:.3f} | "
            f"outside_Liang={outside} | box={Bx}x{By}"
        )

        # Ungrafted hostile audit + independent CaDiCaL195 (+ HiGHS if n<=160 and d<=7)
        audit_u = hostile_audit(base_code, e["dx"], e["dz"], (Bx, By))
        cad_u = None
        if e["d"] <= 10:
            res_cu = verify_exact_min_distance_pysat(base_code, e["d"])
            cad_u = {"exact_ok": res_cu.proven_exact, "sec": round(res_cu.elapsed_sec, 3)}
            print(f"   Ungrafted CaDiCaL195: {cad_u}")
        highs_u = None
        if base_code.n <= 150 and e["d"] <= 7:
            res_hu = exact_distance_highs(base_code, time_limit_per_logical=60.0, threads=4, seed_trials=60)
            highs_u = {
                "exact_ok": res_hu.proven_exact and (res_hu.d == e["d"]),
                "d": res_hu.d,
                "sec": round(res_hu.elapsed_sec, 3),
            }
            print(f"   Ungrafted HiGHS-MILP: {highs_u}")

        # Multi-start parallel strict r=1 lattice grafting (preserves w <= 6, bbox <= Bx x By, k, exact d)
        n_starts = 48 if e["d"] <= 9 else 24
        g_tasks = [(base_code, e["d"], Bx, By, 200 + s_i) for s_i in range(n_starts)]
        best_g = base_code
        best_g_n = base_code.n
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 8)) as ex:
            for gn, g_cand in ex.map(_graft_worker, g_tasks):
                if gn < best_g_n:
                    best_g = g_cand
                    best_g_n = gn

        res_gc = exact_distance_cryptominisat(best_g, threads=8, seed_trials=120, min_distance_only=True)
        audit_g = hostile_audit(best_g, res_gc.dx, res_gc.dz, (Bx, By))
        cad_g = None
        if res_gc.d <= 10:
            res_cg = verify_exact_min_distance_pysat(best_g, res_gc.d)
            cad_g = {"exact_ok": res_cg.proven_exact, "sec": round(res_cg.elapsed_sec, 3)}
        highs_g = None
        if best_g.n <= 150 and res_gc.d <= 7:
            res_hg = exact_distance_highs(best_g, time_limit_per_logical=60.0, threads=4, seed_trials=60)
            highs_g = {
                "exact_ok": res_hg.proven_exact and (res_hg.d == res_gc.d),
                "d": res_hg.d,
                "sec": round(res_hg.elapsed_sec, 3),
            }

        g_cmp = compare_against_sota(best_g.n, best_g.k, res_gc.d, sota)
        best_g.name = f"GraftedW6_{Bx}x{By}_n{best_g.n}_k{best_g.k}_d{res_gc.d}"
        print(
            f"   GRAFTED -> [[{best_g.n:3d},{best_g.k:2d},{res_gc.d:2d}]] (saved {base_code.n - best_g.n} qubits) "
            f"kd2/n={g_cmp['kd2_n']:.3f} | audit={audit_g['passed']} | CaDiCaL={cad_g} | HiGHS={highs_g} "
            f"| dominates_pub_grafted={g_cmp['strictly_dominates_grafted']}"
        )

        # Save JSON artifacts
        save_artifact_code(
            base_code,
            {
                "d": e["d"],
                "dx": e["dx"],
                "dz": e["dz"],
                "outside_liang_ansatz": outside,
                "audit": audit_u,
                "cms5_sec": e["cms5_sec"],
                "cadical195": cad_u,
                "highs_milp": highs_u,
                "sota_comparison": e["comparison"],
            },
            Path(f"artifacts/codes/{base_code.name}.json"),
        )
        if best_g.n < base_code.n:
            save_artifact_code(
                best_g,
                {
                    "d": res_gc.d,
                    "dx": res_gc.dx,
                    "dz": res_gc.dz,
                    "parent_ungrafted": [base_code.n, base_code.k, e["d"]],
                    "qubits_saved": base_code.n - best_g.n,
                    "outside_liang_ansatz": outside,
                    "audit": audit_g,
                    "cms5_sec": round(res_gc.elapsed_sec, 3),
                    "cadical195": cad_g,
                    "highs_milp": highs_g,
                    "sota_comparison": g_cmp,
                },
                Path(f"artifacts/codes/{best_g.name}.json"),
            )

        final_winners.append({
            "ungrafted": {
                "name": base_code.name,
                "n": base_code.n,
                "k": base_code.k,
                "d": e["d"],
                "dx": e["dx"],
                "dz": e["dz"],
                "kd2_n": e["kd2_n"],
                "bbox": list(base_code.max_bounding_box()),
                "outside_liang_ansatz": outside,
                "audit_passed": audit_u["passed"],
                "cadical195": cad_u,
                "highs_milp": highs_u,
                "comparison": e["comparison"],
            },
            "grafted": {
                "name": best_g.name,
                "n": best_g.n,
                "k": best_g.k,
                "d": res_gc.d,
                "dx": res_gc.dx,
                "dz": res_gc.dz,
                "kd2_n": g_cmp["kd2_n"],
                "bbox": list(best_g.max_bounding_box()),
                "qubits_saved": base_code.n - best_g.n,
                "audit_passed": audit_g["passed"],
                "cadical195": cad_g,
                "highs_milp": highs_g,
                "comparison": g_cmp,
            },
            "f": e["f"],
            "g": e["g"],
        })

    Path("results/stage3_final_winners.json").write_text(json.dumps(final_winners, indent=2))
    print("\nSaved final winners to results/stage3_final_winners.json")


if __name__ == "__main__":
    main()
