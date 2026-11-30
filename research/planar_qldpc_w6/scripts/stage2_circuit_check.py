"""Stage 2 (Part B): Calibrate Stim + ldpc (BP-OSD) code-capacity and circuit-level pipeline
against the published weight-6 planar tile benchmarks ([[88, 6, 6]] and [[128, 8, 6]]).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.circuit_eval import evaluate_circuit_level_stim, evaluate_code_capacity_bposd
from src.css_code import build_tile_code


def main() -> None:
    c88 = build_tile_code(3, 3, 4, 6, [(0, 0), (1, 2), (2, 2)], [(1, 0), (0, 1), (0, 2)], prune=True, name="Liang_88_6_6")
    c128 = build_tile_code(3, 3, 6, 6, [(1, 0), (2, 0), (0, 2)], [(0, 0), (2, 1), (2, 2)], prune=True, name="Tile_128_8_6")

    out = {}
    for code in (c88, c128):
        cc = evaluate_code_capacity_bposd(code, [0.01, 0.03, 0.05], shots=1000, seed=42, osd_order=7)
        cl = evaluate_circuit_level_stim(code, rounds=6, p=0.002, shots=1000, basis="Z", seed=42, osd_order=5)
        print(f"=== {code.name} [[{code.n}, {code.k}, ?]] ===")
        for p, v in cc.items():
            print(f"  code-cap p={p:.3f}: LER_block={v['ler_total_block']:.4f}, LER/k={v['ler_per_logical']:.4f}")
        print(
            f"  circuit-level (R=6, p=0.002, Z): d_circ_ub={cl['d_circ_ub']}, "
            f"LER_block={cl['ler_block']:.4f}, LER/round/k={cl['ler_per_round_per_logical']:.5f}"
        )
        out[code.name] = {"code_capacity": cc, "circuit_level": cl}

    p = Path("results/stage2_circuit_calibration.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved circuit calibration to {p}")


if __name__ == "__main__":
    main()
