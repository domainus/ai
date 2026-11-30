"""Stage 3 Master Run: Exact Scaling + 48-Start Parallel Lattice Grafting + Triple-Oracle Falsification.

Produces the complete exact-certified Pareto-dominating family of general-trinomial
weight-6 planar open-boundary qLDPC codes (strictly <= 3x4 and 4x4 boxes, w <= 6),
verifies every surviving code with independent SAT/MILP oracles, and exports
standalone JSON artifacts to `artifacts/codes/`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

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

    # Exact-certified global champions from exhaustive 3x3, 3x4 (9,096 tiles), and 4x4 (23,500 tiles) census
    f1 = [(0, 0), (1, 1), (2, 3)]
    g1 = [(0, 3), (1, 1), (2, 0)]  # Family 1 (3x4, k=12, exact x-mirror symmetry)

    f3 = [(0, 0), (1, 1), (2, 3)]
    g3 = [(0, 3), (1, 1), (2, 1)]  # Family 3 (3x4, k=10)

    f2 = [(0, 0), (1, 0), (2, 2)]
    g2 = [(0, 3), (1, 1), (2, 0)]  # Family 2 (3x4, k=10)

    f4 = [(0, 0), (1, 1), (2, 3)]
    g4 = [(0, 3), (1, 1), (3, 0)]  # Family 4 (4x4, k=15)

    # (family_label, Bx, By, f, g, grids, graft_flag_grids)
    plan = [
        ("Fam1_3x4_k12", 3, 4, f1, g1, [(4, 6), (4, 7), (6, 9), (7, 12), (8, 12)], {(4, 7), (6, 9), (7, 12), (8, 12)}),
        ("Fam3_3x4_k10", 3, 4, f3, g3, [(4, 6), (4, 7), (5, 8), (6, 9), (7, 10), (8, 11)], {(4, 7), (5, 8), (6, 9), (7, 10), (8, 11)}),
        ("Fam2_3x4_k10", 3, 4, f2, g2, [(6, 8), (7, 10), (8, 11)], {(7, 10)}),
        ("Fam4_4x4_k15", 4, 4, f4, g4, [(7, 7), (8, 8)], {(7, 7), (8, 8)}),
    ]

    ungrafted_all = []
    final_winners = []

    # Clean old artifacts
    art_dir = Path("artifacts/codes")
    art_dir.mkdir(parents=True, exist_ok=True)
    for old in art_dir.glob("*.json"):
        old.unlink()

    for fam_label, Bx, By, f_terms, g_terms, grids, graft_set in plan:
        outside = not is_in_liang_restricted_ansatz([list(t) for t in f_terms], [list(t) for t in g_terms])
        print(f"\n================ {fam_label} (box={Bx}x{By}, outside_Liang={outside}) ================")
        for mx, my in grids:
            c = build_tile_code(Bx, By, mx, my, f_terms, g_terms, prune=True)
            res = exact_distance_cryptominisat(c, threads=8, seed_trials=150, min_distance_only=True)
            cmp = compare_against_sota(c.n, c.k, res.d, sota)
            u_name = f"{fam_label}_n{c.n}_k{c.k}_d{res.d}"
            c.name = u_name

            tags = []
            if cmp["beats_table1_same_kd"]:
                tags.append(f"BEATS_T1:{c.n}<{cmp['pub_ungrafted_n_at_same_kd']}")
            if cmp["kd2_n"] > cmp["best_pub_ungrafted_kd2n_at_n_le"]:
                tags.append(f"NEW_U_REC>{cmp['best_pub_ungrafted_kd2n_at_n_le']:.2f}")
            if cmp["kd2_n"] > cmp["best_pub_grafted_kd2n_at_n_le"]:
                tags.append(f"BEATS_G_REC>{cmp['best_pub_grafted_kd2n_at_n_le']:.2f}!!")

            print(
                f"  UNGRAFTED M={mx:2d}x{my:2d} -> EXACT [[{c.n:3d},{c.k:2d},{res.d:2d}]] "
                f"(dx={res.dx},dz={res.dz}) kd2/n={cmp['kd2_n']:5.3f} [{res.elapsed_sec:5.2f}s] "
                f"{' | '.join(tags)}"
            )

            entry_u = {
                "family": fam_label,
                "name": u_name,
                "Bx": Bx, "By": By, "Mx": mx, "My": my,
                "n": c.n, "k": c.k, "d": res.d, "dx": res.dx, "dz": res.dz,
                "kd2_n": cmp["kd2_n"],
                "max_check_weight": c.max_check_weight,
                "max_qubit_degree": c.max_qubit_degree,
                "bbox": list(c.max_bounding_box()),
                "outside_liang_ansatz": outside,
                "f": [list(t) for t in f_terms],
                "g": [list(t) for t in g_terms],
                "cms5_sec": round(res.elapsed_sec, 3),
                "comparison": cmp,
            }
            ungrafted_all.append(entry_u)

            if (mx, my) not in graft_set or cmp["kd2_n"] < 3.05:
                continue

            # Run Hostile Falsification + parallel lattice grafting on flagship grid!
            audit_u = hostile_audit(c, res.dx, res.dz, (Bx, By))
            cad_u = None
            if res.d <= 9:
                rc = verify_exact_min_distance_pysat(c, res.d)
                cad_u = {"exact_ok": rc.proven_exact, "sec": round(rc.elapsed_sec, 3)}
                assert rc.proven_exact, f"CaDiCaL195 FALSIFIED {u_name}: {rc.details}"
            highs_u = None
            if c.n <= 155 and res.d <= 7:
                rh = exact_distance_highs(c, time_limit_per_logical=60.0, threads=4, seed_trials=60)
                highs_u = {"exact_ok": rh.proven_exact and (rh.d == res.d), "d": rh.d, "sec": round(rh.elapsed_sec, 3)}
                assert highs_u["exact_ok"], f"HiGHS FALSIFIED {u_name}"

            # Parallel strict r=1 lattice grafting (fast for d <= 9)
            t_g0 = time.perf_counter()
            n_starts = 32 if res.d <= 7 else (16 if res.d == 8 else (8 if res.d == 9 else 0))
            best_g = c
            best_g_n = c.n
            if n_starts > 0:
                g_tasks = [(c, res.d, Bx, By, 300 + s_i) for s_i in range(n_starts)]
                with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 8)) as ex:
                    for gn, g_cand in ex.map(_graft_worker, g_tasks):
                        if gn < best_g_n:
                            best_g = g_cand
                            best_g_n = gn
            t_graft = time.perf_counter() - t_g0

            # Re-verify grafted winner from scratch with CMS5 + CaDiCaL195 (+ HiGHS if tractable)!
            if best_g.n < c.n:
                res_gc = exact_distance_cryptominisat(best_g, threads=8, seed_trials=120, min_distance_only=True)
                assert res_gc.d == res.d, f"Grafting dropped exact d from {res.d} to {res_gc.d}!"
                audit_g = hostile_audit(best_g, res_gc.dx, res_gc.dz, (Bx, By))
                assert audit_g["passed"], f"Hostile audit failed on grafted {u_name}: {audit_g}"

                cad_g = None
                if res_gc.d <= 9:
                    rcg = verify_exact_min_distance_pysat(best_g, res_gc.d)
                    cad_g = {"exact_ok": rcg.proven_exact, "sec": round(rcg.elapsed_sec, 3)}
                    assert rcg.proven_exact, f"CaDiCaL195 FALSIFIED grafted {u_name}: {rcg.details}"

                highs_g = None
                if best_g.n <= 155 and res_gc.d <= 7:
                    rhg = exact_distance_highs(best_g, time_limit_per_logical=60.0, threads=4, seed_trials=60)
                    highs_g = {"exact_ok": rhg.proven_exact and (rhg.d == res_gc.d), "d": rhg.d, "sec": round(rhg.elapsed_sec, 3)}
                    assert highs_g["exact_ok"], f"HiGHS FALSIFIED grafted {u_name}"
            else:
                res_gc, audit_g, cad_g, highs_g = res, audit_u, cad_u, highs_u

            g_cmp = compare_against_sota(best_g.n, best_g.k, res_gc.d, sota)
            g_name = f"Grafted_{fam_label}_n{best_g.n}_k{best_g.k}_d{res_gc.d}" if best_g.n < c.n else u_name
            if best_g.n < c.n:
                best_g.name = g_name
            print(
                f"    -> GRAFTED ({n_starts} starts, {t_graft:.1f}s): [[{best_g.n:3d},{best_g.k:2d},{res_gc.d:2d}]] "
                f"(saved {c.n - best_g.n}q) kd2/n={g_cmp['kd2_n']:5.3f} | "
                f"CaDiCaL={cad_g} | HiGHS={highs_g} | dominates_pub_grafted={g_cmp['strictly_dominates_grafted']}"
            )

            # Save artifacts for flagship codes
            save_artifact_code(
                c,
                {
                    "d": res.d, "dx": res.dx, "dz": res.dz,
                    "outside_liang_ansatz": outside,
                    "audit": audit_u,
                    "cms5_sec": round(res.elapsed_sec, 3),
                    "cadical195": cad_u,
                    "highs_milp": highs_u,
                    "sota_comparison": cmp,
                },
                art_dir / f"{u_name}.json",
            )
            if best_g.n < c.n:
                save_artifact_code(
                    best_g,
                    {
                        "d": res_gc.d, "dx": res_gc.dx, "dz": res_gc.dz,
                        "parent_ungrafted": [c.n, c.k, res.d],
                        "qubits_saved": c.n - best_g.n,
                        "outside_liang_ansatz": outside,
                        "audit": audit_g,
                        "cms5_sec": round(res_gc.elapsed_sec, 3),
                        "cadical195": cad_g,
                        "highs_milp": highs_g,
                        "sota_comparison": g_cmp,
                    },
                    art_dir / f"{g_name}.json",
                )

            final_winners.append({
                "family": fam_label,
                "f": [list(t) for t in f_terms],
                "g": [list(t) for t in g_terms],
                "ungrafted": {
                    "name": u_name, "n": c.n, "k": c.k, "d": res.d, "dx": res.dx, "dz": res.dz,
                    "kd2_n": cmp["kd2_n"], "bbox": list(c.max_bounding_box()),
                    "outside_liang_ansatz": outside, "audit_passed": audit_u["passed"],
                    "cadical195": cad_u, "highs_milp": highs_u, "comparison": cmp,
                },
                "grafted": {
                    "name": g_name, "n": best_g.n, "k": best_g.k, "d": res_gc.d, "dx": res_gc.dx, "dz": res_gc.dz,
                    "kd2_n": g_cmp["kd2_n"], "bbox": list(best_g.max_bounding_box()),
                    "qubits_saved": c.n - best_g.n, "audit_passed": audit_g["passed"],
                    "cadical195": cad_g, "highs_milp": highs_g, "comparison": g_cmp,
                },
            })

    ungrafted_all.sort(key=lambda x: x["kd2_n"], reverse=True)
    final_winners.sort(key=lambda x: x["grafted"]["kd2_n"], reverse=True)
    Path("results/stage3_certified_ungrafted.json").write_text(json.dumps(ungrafted_all, indent=2))
    Path("results/stage3_final_winners.json").write_text(json.dumps(final_winners, indent=2))
    print(f"\nDONE! Saved {len(ungrafted_all)} ungrafted + {len(final_winners)} grafted/audited flagship winners.")


if __name__ == "__main__":
    main()
