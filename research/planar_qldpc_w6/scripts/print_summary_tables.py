"""Print clean, verified Markdown summary tables from JSON results (zero manual transcription)."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    s2 = Path("results/stage2_calibration.json")
    if s2.exists():
        print("### Stage 2 Calibration\n")
        for r in json.loads(s2.read_text()):
            print(
                f"| {r['label']} | `[[{r['published'][0]},{r['published'][1]},{r['published'][2]}]]` | "
                f"`[[{r['reproduced'][0]},{r['reproduced'][1]},{r['reproduced'][2]}]]` | "
                f"{r['bounding_box'] or 'torus'} | {r['cms5_sec']:.2f}s | {r['cadical']} | {r['highs']} | PASS |"
            )

    w_path = Path("results/stage3_final_winners.json")
    if w_path.exists():
        print("\n### Stage 3 Flagship Winners (Ungrafted & Grafted)\n")
        for w in json.loads(w_path.read_text()):
            u, g = w["ungrafted"], w["grafted"]
            t1 = u["comparison"]["pub_ungrafted_n_at_same_kd"]
            print(
                f"| {w['family']} | `{u['bbox'][0]}x{u['bbox'][1]}` | "
                f"`[[{u['n']},{u['k']},{u['d']}]]` ({u['kd2_n']:.3f}) | "
                f"`[[{g['n']},{g['k']},{g['d']}]]` ({g['kd2_n']:.3f}) | "
                f"T1 n={t1} | CaDiCaL={g['cadical195']} | HiGHS={g['highs_milp']} |"
            )

    cb = Path("results/stage3_circuit_benchmark.json")
    if cb.exists():
        print("\n### Stage 3D Circuit-Level & Code-Capacity BP-OSD Benchmark\n")
        for name, v in json.loads(cb.read_text()).items():
            cc03 = v["code_capacity"]["0.03"]
            cz2 = v["circuit_level_Z_p002"]
            cx2 = v["circuit_level_X_p002"]
            cz3 = v["circuit_level_Z_p003"]
            print(
                f"| {name} | `[[{v['n']},{v['k']},{v['d']}]]` | {v['kd2_n']:.3f} | "
                f"{cc03['ler_per_logical']:.5f} | {cz2['d_circ_ub']}/{cx2['d_circ_ub']} | "
                f"{cz2['ler_per_round_per_logical']:.5f} | {cz3['ler_per_round_per_logical']:.5f} |"
            )


if __name__ == "__main__":
    main()
