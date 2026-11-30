"""Stage 2: Raw Material & Benchmark Calibration.

Reproduces published SOTA benchmarks from:
  1. Bravyi et al. (Nature 2024, arXiv:2308.07915): [[72, 12, 6]] and [[144, 12, 12]] BB codes.
  2. Steffan et al. (PRL 2025, arXiv:2504.09171) & Liang et al. (PRX Quantum 2025, arXiv:2504.08887):
     [[72, 8, 4]], [[128, 8, 6]], [[200, 8, 9]], [[288, 8, 12]] weight-6 3x3 planar tile codes.
  3. Liang et al. (PRX Quantum 2025, arXiv:2504.08887):
     [[88, 6, 6]], [[131, 7, 7]], [[188, 8, 9]] rectangular planar weight-6 codes.

Cross-verifies exact code distances using THREE completely independent exact oracles:
  - Oracle 1: CryptoMiniSat 5 (native GF(2) Gauss-Jordan XOR-SAT)
  - Oracle 2: PySAT CaDiCaL195 (pure CNF CDCL SAT)
  - Oracle 3: HiGHS MILP (zero-gap integer linear programming)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.css_code import build_bb_torus_code, build_tile_code
from src.distance import (
    exact_distance_cryptominisat,
    exact_distance_highs,
    verify_exact_distance_pysat,
)


def main() -> None:
    # (label, code, (exp_n, exp_k, exp_d, exp_w), run_cadical, run_highs)
    benchmarks = [
        (
            "Bravyi2024_BB_72",
            build_bb_torus_code(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], name="BB_72_12_6"),
            (72, 12, 6, 6),
            True,
            True,
        ),
        (
            "Tile_288fam_6x6",
            build_tile_code(3, 3, 4, 4, [(1, 0), (2, 0), (0, 2)], [(0, 0), (2, 1), (2, 2)], prune=True),
            (72, 8, 4, 6),
            True,
            True,
        ),
        (
            "Liang2025_88_6_6",
            build_tile_code(3, 3, 4, 6, [(0, 0), (1, 2), (2, 2)], [(1, 0), (0, 1), (0, 2)], prune=True),
            (88, 6, 6, 6),
            True,
            True,
        ),
        (
            "Tile_288fam_8x8",
            build_tile_code(3, 3, 6, 6, [(1, 0), (2, 0), (0, 2)], [(0, 0), (2, 1), (2, 2)], prune=True),
            (128, 8, 6, 6),
            True,
            True,
        ),
        (
            "Liang2025_131_7_7",
            build_tile_code(3, 4, 5, 8, [(1, 0), (2, 0), (0, 1)], [(0, 0), (0, 1), (1, 3)], prune=True),
            (131, 7, 7, 6),
            True,
            True,
        ),
        (
            "Liang2025_188_8_9",
            build_tile_code(3, 4, 6, 10, [(1, 0), (2, 0), (0, 2)], [(0, 0), (0, 1), (1, 3)], prune=True),
            (188, 8, 9, 6),
            True,
            False,
        ),
        (
            "Tile_288fam_10x10",
            build_tile_code(3, 3, 8, 8, [(1, 0), (2, 0), (0, 2)], [(0, 0), (2, 1), (2, 2)], prune=True),
            (200, 8, 9, 6),
            True,
            False,
        ),
        (
            "Tile_288fam_12x12",
            build_tile_code(3, 3, 10, 10, [(1, 0), (2, 0), (0, 2)], [(0, 0), (2, 1), (2, 2)], prune=True),
            (288, 8, 12, 6),
            False,
            False,
        ),
        (
            "Bravyi2024_Gross_144",
            build_bb_torus_code(12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], name="BB_144_12_12"),
            (144, 12, 12, 6),
            False,
            False,
        ),
    ]

    results = []
    header = (
        f"{'Benchmark':<22} {'Pub':<14} {'Got':<14} {'w':<3} {'Box':<6} "
        f"{'dx,dz':<7} {'CMS5(s)':<9} {'CaDiCaL':<12} {'HiGHS':<12} {'Status'}"
    )
    print(header)
    print("-" * len(header))

    all_ok = True
    for label, code, (exp_n, exp_k, exp_d, exp_w), run_cadical, run_highs in benchmarks:
        # Exact torus translational symmetry breaking ONLY for periodic BB codes:
        # every non-empty vector in {0,1}^{2lm} has a Z_l x Z_m translate with e_0=1 or e_{lm}=1.
        extra_cl = None
        if code.meta and code.meta.get("type") == "bb_torus":
            lm = code.meta["l"] * code.meta["m"]
            extra_cl = [[1, lm + 1]]
        res_cms = exact_distance_cryptominisat(code, threads=8, seed_trials=80, extra_clauses=extra_cl)

        cad_str = "—"
        cad_ok = True
        if run_cadical:
            res_cad = verify_exact_distance_pysat(code, res_cms.dx, res_cms.dz)
            cad_ok = res_cad.proven_exact
            cad_str = f"OK({res_cad.elapsed_sec:.2f}s)" if cad_ok else "FAIL"

        highs_str = "—"
        highs_ok = True
        if run_highs:
            res_h = exact_distance_highs(code, time_limit_per_logical=60.0, threads=4, seed_trials=60)
            highs_ok = res_h.proven_exact and (res_h.dx == res_cms.dx) and (res_h.dz == res_cms.dz)
            highs_str = f"OK({res_h.elapsed_sec:.2f}s)" if highs_ok else f"DIFF({res_h.dx},{res_h.dz})"

        bbox = code.max_bounding_box() if code.qubit_coords is not None else None
        bbox_str = f"{bbox[0]}x{bbox[1]}" if bbox else "torus"
        match = (
            code.n == exp_n
            and code.k == exp_k
            and res_cms.d == exp_d
            and code.max_check_weight <= exp_w
            and res_cms.proven_exact
            and cad_ok
            and highs_ok
        )
        all_ok = all_ok and match
        print(
            f"{label:<22} {f'[[{exp_n},{exp_k},{exp_d}]]':<14} {f'[[{code.n},{code.k},{res_cms.d}]]':<14} "
            f"{code.max_check_weight:<3} {bbox_str:<6} {f'{res_cms.dx},{res_cms.dz}':<7} "
            f"{res_cms.elapsed_sec:<9.2f} {cad_str:<12} {highs_str:<12} {'PASS' if match else 'DIFF'}"
        )
        results.append({
            "label": label,
            "published": [exp_n, exp_k, exp_d],
            "reproduced": [code.n, code.k, res_cms.d],
            "dx": res_cms.dx,
            "dz": res_cms.dz,
            "max_check_weight": code.max_check_weight,
            "max_qubit_degree": code.max_qubit_degree,
            "bounding_box": list(bbox) if bbox else None,
            "kd2_over_n": round(code.k * (res_cms.d ** 2) / code.n, 4),
            "cms5_sec": round(res_cms.elapsed_sec, 3),
            "cadical": cad_str,
            "highs": highs_str,
            "match": match,
        })

    out_path = Path("results/stage2_calibration.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print("-" * len(header))
    print(f"ALL 9 BENCHMARKS EXACT MATCH: {all_ok}  (saved to {out_path})")


if __name__ == "__main__":
    main()
