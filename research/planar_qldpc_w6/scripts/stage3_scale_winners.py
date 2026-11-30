"""Stage 3B-bis: Sweep rectangular lattice dimensions (Mx, My) for every exact-certified
breakthrough tile family discovered in `results/stage3_exact_hunt.json`, certifying exact
[[n, k, d]] scaling curves against Liang et al. (PRX Quantum 2025, Table 1 & Appendix E)
and Steffan et al. (PRL 2025).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.css_code import build_tile_code
from src.distance import exact_distance_cryptominisat
from scripts.stage3_certify_and_graft import compare_against_sota
from scripts.stage3_graft_and_falsify import is_in_liang_restricted_ansatz
from scripts.stage3_search_planar_w6 import fast_distance_ub_cpp


def main() -> None:
    hunt = json.loads(Path("results/stage3_exact_hunt.json").read_text())
    sota = json.loads(Path("results/published_sota_frontier.json").read_text())

    # Collect unique top families across 3x4, 4x4_M8, and 4x4
    families = []
    seen = set()
    for bkey in ("3x4", "4x4_M8", "4x4"):
        hits = hunt.get(bkey, [])
        for e in hits:
            fkey = (e["Bx"], e["By"], tuple(map(tuple, e["f"])), tuple(map(tuple, e["g"])))
            if fkey not in seen:
                seen.add(fkey)
                families.append(e)
            if len([x for x in families if x["Bx"] == e["Bx"] and x["By"] == e["By"]]) >= 10:
                break

    # Also include top k=18 4x4 candidate from initial census for explicit k=18 scaling test
    k18_seed = {
        "Bx": 4, "By": 4, "k": 18,
        "f": [[0, 0], [1, 2], [3, 3]], "g": [[0, 3], [1, 1], [3, 0]],
    }
    k18_key = (4, 4, tuple(map(tuple, k18_seed["f"])), tuple(map(tuple, k18_seed["g"])))
    if k18_key not in seen:
        seen.add(k18_key)
        families.append(k18_seed)

    print(f"Sweeping {len(families)} exact-certified breakthrough families across rectangular grids...")
    all_exact = []

    for fi, fam in enumerate(families):
        Bx, By = fam["Bx"], fam["By"]
        f_terms = [tuple(t) for t in fam["f"]]
        g_terms = [tuple(t) for t in fam["g"]]
        k_exp = fam["k"]
        outside = not is_in_liang_restricted_ansatz(fam["f"], fam["g"])
        print(
            f"\n=== Family {fi+1}: {Bx}x{By} k={k_exp} outside_Liang={outside} "
            f"f={fam['f']} g={fam['g']} ==="
        )

        # Build sweep of (Mx, My) covering n from ~80 to ~380
        grids: List[Tuple[int, int]] = []
        for mx in range(4, 13):
            for my in range(4, 14):
                if abs(mx - my) > 3:
                    continue
                n_est = 2 * (mx + Bx - 1) * (my + By - 1)
                if 70 <= n_est <= 430:
                    grids.append((mx, my))

        # Fast QDistRnd(150) pre-rank per (d_ub) bucket so we pick the minimal-n grid for each distance d!
        best_by_dub = {}
        for mx, my in grids:
            c = build_tile_code(Bx, By, mx, my, f_terms, g_terms, prune=True)
            if c.k != k_exp or c.max_check_weight > 6 or c.n == 0:
                continue
            if np.any(c.hx.sum(axis=1) <= 1) or np.any(c.hz.sum(axis=1) <= 1):
                continue
            d_ub, dx_ub, dz_ub = fast_distance_ub_cpp(c, trials=160, seed=42)
            if d_ub < 5 or d_ub > 14:
                continue
            if d_ub not in best_by_dub or c.n < best_by_dub[d_ub][0]:
                best_by_dub[d_ub] = (c.n, mx, my, d_ub, c)

        # Certify EXACT distance for each distance bucket (up to d_ub <= 12 first for crisp speed!)
        for d_ub in sorted(best_by_dub.keys()):
            if d_ub > 12:
                continue
            n_val, mx, my, _, code = best_by_dub[d_ub]
            res = exact_distance_cryptominisat(code, threads=8, seed_trials=150, min_distance_only=True)
            cmp = compare_against_sota(code.n, code.k, res.d, sota)
            flag = ""
            if cmp["beats_table1_same_kd"]:
                flag += f" [BEATS T1: {code.n} < {cmp['pub_ungrafted_n_at_same_kd']}]"
            if cmp["kd2_n"] > cmp["best_pub_ungrafted_kd2n_at_n_le"]:
                flag += f" [NEW UNGRAFTED kd2/n RECORD vs {cmp['best_pub_ungrafted_kd2n_at_n_le']}]"
            if cmp["kd2_n"] > cmp["best_pub_grafted_kd2n_at_n_le"]:
                flag += f" [BEATS EVEN GRAFTED kd2/n {cmp['best_pub_grafted_kd2n_at_n_le']}!!]"
            print(
                f"  M={mx:2d}x{my:2d} -> EXACT [[{code.n:3d},{code.k:2d},{res.d:2d}]] "
                f"(dx={res.dx},dz={res.dz}) kd2/n={cmp['kd2_n']:5.3f} [{res.elapsed_sec:5.2f}s]{flag}"
            )
            all_exact.append({
                "Bx": Bx,
                "By": By,
                "Mx": mx,
                "My": my,
                "n": code.n,
                "k": code.k,
                "d": res.d,
                "dx": res.dx,
                "dz": res.dz,
                "kd2_n": cmp["kd2_n"],
                "max_check_weight": code.max_check_weight,
                "max_qubit_degree": code.max_qubit_degree,
                "bbox": list(code.max_bounding_box()),
                "outside_liang_ansatz": outside,
                "f": fam["f"],
                "g": fam["g"],
                "cms5_sec": round(res.elapsed_sec, 3),
                "comparison": cmp,
            })

    all_exact.sort(key=lambda x: x["kd2_n"], reverse=True)
    Path("results/stage3_certified_ungrafted.json").write_text(json.dumps(all_exact, indent=2))
    print(f"\nSaved {len(all_exact)} exact-certified scaled codes to results/stage3_certified_ungrafted.json")


if __name__ == "__main__":
    main()
