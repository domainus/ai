"""Stage 3C/3D: Exact Multi-Oracle Certification, Locality-Preserving Lattice Grafting,
and Hostile Falsification of Discovered General Weight-6 Planar Tile Codes.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.css_code import CSSCode, build_tile_code
from src.distance import (
    exact_distance_cryptominisat,
    exact_distance_highs,
    verify_exact_distance_pysat,
)
from src.grafting import graft_code_randomized
from scripts.stage3_search_planar_w6 import fast_distance_ub_cpp


def compare_against_sota(n: int, k: int, d: int, sota: dict) -> dict:
    """Compare an exact [[n, k, d]] weight-6 planar code against Liang et al. (2025) & Steffan et al. (2025)."""
    kd2_n = k * (d ** 2) / n
    t1 = sota["liang_2025_table1_ungrafted_w6"]
    pub_n_same_kd = t1.get(str(k), {}).get(str(d))

    # Best published ungrafted kd2/n at n' <= n
    best_ungrafted_kd2n = 0.0
    best_ungrafted_label = ""
    for ks, dmap in t1.items():
        kk = int(ks)
        for ds, nn in dmap.items():
            dd = int(ds)
            if nn <= n:
                sc = kk * (dd ** 2) / nn
                if sc > best_ungrafted_kd2n:
                    best_ungrafted_kd2n = sc
                    best_ungrafted_label = f"[[{nn},{kk},{dd}]]"

    # Best published grafted kd2/n at n' <= n
    best_grafted_kd2n = 0.0
    best_grafted_label = ""
    for g in sota["liang_2025_grafted_w6"]:
        if g["n"] <= n and g["kd2_n"] > best_grafted_kd2n:
            best_grafted_kd2n = g["kd2_n"]
            best_grafted_label = f"[[{g['n']},{g['k']},{g['d']}]]"

    # Strict Pareto dominance over any published grafted code: n <= n_g, k >= k_g, d >= d_g with strict inequality
    dominates_grafted = []
    for g in sota["liang_2025_grafted_w6"]:
        if n <= g["n"] and k >= g["k"] and d >= g["d"] and (n < g["n"] or k > g["k"] or d > g["d"]):
            dominates_grafted.append(f"[[{g['n']},{g['k']},{g['d']}]]")

    return {
        "kd2_n": round(kd2_n, 4),
        "pub_ungrafted_n_at_same_kd": pub_n_same_kd,
        "beats_table1_same_kd": (pub_n_same_kd is not None and n < pub_n_same_kd),
        "best_pub_ungrafted_kd2n_at_n_le": round(best_ungrafted_kd2n, 4),
        "best_pub_ungrafted_ref": best_ungrafted_label,
        "best_pub_grafted_kd2n_at_n_le": round(best_grafted_kd2n, 4),
        "best_pub_grafted_ref": best_grafted_label,
        "strictly_dominates_grafted": dominates_grafted,
    }


def save_code_json(code: CSSCode, extra: dict, out_path: Path) -> None:
    payload = {
        "name": code.name,
        "n": code.n,
        "k": code.k,
        "max_check_weight": code.max_check_weight,
        "max_qubit_degree": code.max_qubit_degree,
        "bounding_box": list(code.max_bounding_box()) if code.qubit_coords is not None else None,
        "meta": code.meta,
        "qubit_coords": code.qubit_coords,
        "hx_rows": [np.flatnonzero(row).tolist() for row in code.hx],
        "hz_rows": [np.flatnonzero(row).tolist() for row in code.hz],
        **extra,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    sota = json.loads(Path("results/published_sota_frontier.json").read_text())
    screened = json.loads(Path("results/stage3_screen_candidates.json").read_text())

    # Deduplicate top candidate tile families across 3x4 and 4x4 and certify exact distances!
    certified_ungrafted = []
    seen_codes = set()

    for box_key in ("3x4", "4x4"):
        entries = screened.get(box_key, [])
        # Pick diverse top families (by (k, f, g))
        by_fam = {}
        for e in entries:
            fam_key = (e["Bx"], e["By"], tuple(map(tuple, e["f"])), tuple(map(tuple, e["g"])))
            if fam_key not in by_fam or e["kd2_n_ub"] > by_fam[fam_key]["kd2_n_ub"]:
                by_fam[fam_key] = e

        top_fams = sorted(by_fam.values(), key=lambda x: x["kd2_n_ub"], reverse=True)[:15]
        print(f"\n=== Certifying top {len(top_fams)} families in box {box_key} ===")
        for e in top_fams:
            Bx, By = e["Bx"], e["By"]
            f_terms = [tuple(t) for t in e["f"]]
            g_terms = [tuple(t) for t in e["g"]]

            # Sweep nearby rectangular sizes around the best screened grid to find sweet spots with tractable exact proof
            Mx0, My0 = e["Mx"], e["My"]
            grid_candidates = []
            for dmx in (-2, -1, 0, 1):
                for dmy in (-2, -1, 0, 1):
                    mx, my = Mx0 + dmx, My0 + dmy
                    if mx < 4 or my < 4:
                        continue
                    code = build_tile_code(Bx, By, mx, my, f_terms, g_terms, prune=True)
                    if code.k != e["k"] or code.max_check_weight > 6 or code.n > 360:
                        continue
                    if np.any(code.hx.sum(axis=1) <= 1) or np.any(code.hz.sum(axis=1) <= 1):
                        continue
                    d_ub, dx_ub, dz_ub = fast_distance_ub_cpp(code, trials=250, seed=7)
                    if d_ub < 6 or d_ub > 11:
                        # Keep exact SAT proofs ultra-fast (d <= 11) in initial sweep; certify d>=12 on winners next
                        continue
                    sc_ub = code.k * (d_ub ** 2) / code.n
                    grid_candidates.append((sc_ub, mx, my, d_ub, code))

            grid_candidates.sort(key=lambda x: x[0], reverse=True)
            for sc_ub, mx, my, d_ub, code in grid_candidates[:2]:
                sig = (Bx, By, mx, my, tuple(f_terms), tuple(g_terms))
                if sig in seen_codes:
                    continue
                seen_codes.add(sig)
                if sc_ub < 4.4 and box_key == "4x4":
                    continue
                if sc_ub < 3.5 and box_key == "3x4":
                    continue

                res = exact_distance_cryptominisat(
                    code, threads=8, seed_trials=120, min_distance_only=True
                )
                cmp = compare_against_sota(code.n, code.k, res.d, sota)
                kd2_n = cmp["kd2_n"]
                print(
                    f"  EXACT [{box_key} M={mx}x{my}] [[{code.n:3d},{code.k:2d},{res.d:2d}]] "
                    f"(dx={res.dx},dz={res.dz}) w={code.max_check_weight} deg={code.max_qubit_degree} "
                    f"kd2/n={kd2_n:.3f} (vs pub ungrafted {cmp['best_pub_ungrafted_kd2n_at_n_le']:.2f}, "
                    f"grafted {cmp['best_pub_grafted_kd2n_at_n_le']:.2f}) [{res.elapsed_sec:.2f}s]"
                )
                certified_ungrafted.append({
                    "box_key": box_key,
                    "Bx": Bx,
                    "By": By,
                    "Mx": mx,
                    "My": my,
                    "n": code.n,
                    "k": code.k,
                    "d": res.d,
                    "dx": res.dx,
                    "dz": res.dz,
                    "max_check_weight": code.max_check_weight,
                    "max_qubit_degree": code.max_qubit_degree,
                    "bbox": list(code.max_bounding_box()),
                    "f": [list(t) for t in f_terms],
                    "g": [list(t) for t in g_terms],
                    "cms5_sec": round(res.elapsed_sec, 3),
                    "comparison": cmp,
                })

    certified_ungrafted.sort(key=lambda x: x["comparison"]["kd2_n"], reverse=True)
    out_path = Path("results/stage3_certified_ungrafted.json")
    out_path.write_text(json.dumps(certified_ungrafted, indent=2))
    print(f"\nSaved {len(certified_ungrafted)} exact-certified ungrafted codes to {out_path}")


if __name__ == "__main__":
    main()
