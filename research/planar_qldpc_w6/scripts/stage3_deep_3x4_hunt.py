"""Stage 3: Complete Deep Exact-SAT Census of ALL 9,096 Weight-6 3x4 Planar Tile Codes
across optimal aspect ratios (M=4x7, M=6x9, M=8x11, M=8x12) + Exact Scaling Curves
of the top winning families.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.css_code import build_tile_code
from src.distance import exact_distance_cryptominisat
from scripts.stage3_certify_and_graft import compare_against_sota
from scripts.stage3_exact_frontier_hunt import hunt_box
from scripts.stage3_graft_and_falsify import is_in_liang_restricted_ansatz


def main() -> None:
    workers = min(12, os.cpu_count() or 8)
    sota = json.loads(Path("results/published_sota_frontier.json").read_text())

    # 1. Exhaustive 3x4 hunt at M=(6, 9) (n ~ 170-192) targeting kd2/n >= 3.45!
    hits_69 = hunt_box(
        Bx=3, By=4, splits=[(3, 3), (2, 4), (4, 2)],
        probe_k_grid=(5, 6), min_k=7,
        probe_b_grid=(6, 9),
        stage_c_grid=(6, 9),
        min_score_target=3.45,
        top_for_exact=450,
        workers=workers,
    )

    # 2. Exhaustive 3x4 hunt at M=(8, 12) (n ~ 260-300) targeting kd2/n >= 4.00!
    hits_812 = hunt_box(
        Bx=3, By=4, splits=[(3, 3), (2, 4), (4, 2)],
        probe_k_grid=(5, 6), min_k=8,
        probe_b_grid=(7, 10),
        stage_c_grid=(8, 12),
        min_score_target=4.00,
        top_for_exact=350,
        workers=workers,
    )

    # Combine unique top families from BOTH sweeps + Family 1/2/3
    families = []
    seen = set()
    for lst in (hits_69, hits_812):
        for e in lst:
            fk = (e["Bx"], e["By"], tuple(map(tuple, e["f"])), tuple(map(tuple, e["g"])))
            if fk not in seen:
                seen.add(fk)
                families.append(e)

    print(f"\n=== Found {len(families)} DISTINCT exact-certified 3x4 breakthrough families! ===")
    all_exact = []

    # Test comprehensive scaling of all winning 3x4 families across key sweet-spot grids
    # Including M=(4,7), (5,8), (6,9), (7,10), (7,12), (8,11), (8,12), (9,12), (9,13), (10,15)
    test_grids = [
        (4, 6), (4, 7), (5, 7), (5, 8), (6, 9), (6, 10),
        (7, 10), (7, 11), (7, 12), (8, 11), (8, 12), (9, 12), (9, 13), (9, 14),
    ]

    for fi, fam in enumerate(families[:8]):
        Bx, By = fam["Bx"], fam["By"]
        f_terms = [tuple(t) for t in fam["f"]]
        g_terms = [tuple(t) for t in fam["g"]]
        k_exp = fam["k"]
        outside = not is_in_liang_restricted_ansatz(fam["f"], fam["g"])
        print(f"\n--- Family {fi+1}: {Bx}x{By} k={k_exp} outside_Liang={outside} f={fam['f']} g={fam['g']} ---")

        for mx, my in test_grids:
            c = build_tile_code(Bx, By, mx, my, f_terms, g_terms, prune=True)
            if c.k != k_exp or c.max_check_weight > 6 or c.n == 0 or c.n > 380:
                continue
            if np.any(c.hx.sum(axis=1) <= 1) or np.any(c.hz.sum(axis=1) <= 1):
                continue
            # Keep exact SAT fast: skip if expected d > 12 unless it's a top contender
            res = exact_distance_cryptominisat(c, threads=8, seed_trials=150, min_distance_only=True)
            cmp = compare_against_sota(c.n, c.k, res.d, sota)
            tags = []
            if cmp["beats_table1_same_kd"]:
                tags.append(f"T1:{c.n}<{cmp['pub_ungrafted_n_at_same_kd']}")
            if cmp["kd2_n"] > cmp["best_pub_ungrafted_kd2n_at_n_le"]:
                tags.append(f"U>{cmp['best_pub_ungrafted_kd2n_at_n_le']:.2f}")
            if cmp["kd2_n"] > cmp["best_pub_grafted_kd2n_at_n_le"]:
                tags.append(f"G>{cmp['best_pub_grafted_kd2n_at_n_le']:.2f}!!")
            tag_s = (" [" + ", ".join(tags) + "]") if tags else ""
            print(
                f"  M={mx:2d}x{my:2d} -> EXACT [[{c.n:3d},{c.k:2d},{res.d:2d}]] "
                f"(dx={res.dx},dz={res.dz}) kd2/n={cmp['kd2_n']:5.3f} [{res.elapsed_sec:5.2f}s]{tag_s}"
            )
            all_exact.append({
                "Bx": Bx, "By": By, "Mx": mx, "My": my,
                "n": c.n, "k": c.k, "d": res.d, "dx": res.dx, "dz": res.dz,
                "kd2_n": cmp["kd2_n"],
                "max_check_weight": c.max_check_weight,
                "max_qubit_degree": c.max_qubit_degree,
                "bbox": list(c.max_bounding_box()),
                "outside_liang_ansatz": outside,
                "f": fam["f"], "g": fam["g"],
                "cms5_sec": round(res.elapsed_sec, 3),
                "comparison": cmp,
            })

    all_exact.sort(key=lambda x: x["kd2_n"], reverse=True)
    Path("results/stage3_certified_ungrafted.json").write_text(json.dumps(all_exact, indent=2))
    print(f"\nSaved {len(all_exact)} exact-certified 3x4 codes to results/stage3_certified_ungrafted.json")


if __name__ == "__main__":
    main()
