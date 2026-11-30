"""Stage 3D (Part 2): Hostile Falsification — Parallel Code-Capacity & Circuit-Level
Stim + ldpc (BP-OSD) Decoding Benchmark Head-to-Head Against Published SOTA Weight-6 Planar Codes.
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

from src.circuit_eval import evaluate_circuit_level_stim, evaluate_code_capacity_bposd
from src.css_code import CSSCode, build_tile_code


def load_code_json(path: Path) -> CSSCode:
    d = json.loads(path.read_text())
    n = int(d["n"])
    hx = np.zeros((len(d["hx_rows"]), n), dtype=np.uint8)
    for i, r in enumerate(d["hx_rows"]):
        hx[i, r] = 1
    hz = np.zeros((len(d["hz_rows"]), n), dtype=np.uint8)
    for i, r in enumerate(d["hz_rows"]):
        hz[i, r] = 1
    coords = [tuple(c) for c in d["qubit_coords"]] if d.get("qubit_coords") else None
    return CSSCode(hx=hx, hz=hz, name=d["name"], qubit_coords=coords, meta=d.get("meta"))


def _bench_one(args):
    label, code, exact_d = args
    t0 = time.perf_counter()
    cc = evaluate_code_capacity_bposd(code, [0.01, 0.02, 0.03, 0.05], shots=1000, seed=42, osd_order=4)
    cl_z2 = evaluate_circuit_level_stim(
        code, rounds=6, p=0.002, shots=1000, basis="Z", seed=42, osd_order=4, search_circ_dist=True
    )
    cl_x2 = evaluate_circuit_level_stim(
        code, rounds=6, p=0.002, shots=1000, basis="X", seed=43, osd_order=4, search_circ_dist=True
    )
    cl_z3 = evaluate_circuit_level_stim(
        code, rounds=6, p=0.003, shots=1000, basis="Z", seed=44, osd_order=4, search_circ_dist=False
    )
    elapsed = time.perf_counter() - t0
    return label, {
        "n": code.n,
        "k": code.k,
        "d": exact_d,
        "kd2_n": round(code.k * (exact_d ** 2) / code.n, 4),
        "code_capacity": {str(k): v for k, v in cc.items()},
        "circuit_level_Z_p002": cl_z2,
        "circuit_level_X_p002": cl_x2,
        "circuit_level_Z_p003": cl_z3,
        "elapsed_sec": round(elapsed, 2),
    }


def main() -> None:
    winners = json.loads(Path("results/stage3_final_winners.json").read_text())

    baselines = [
        (
            "Pub_Liang2025_88_6_6",
            build_tile_code(3, 3, 4, 6, [(0, 0), (1, 2), (2, 2)], [(1, 0), (0, 1), (0, 2)], prune=True, name="Pub_88_6_6"),
            6,
        ),
        (
            "Pub_Liang2025_188_8_9",
            build_tile_code(3, 4, 6, 10, [(1, 0), (2, 0), (0, 2)], [(0, 0), (0, 1), (1, 3)], prune=True, name="Pub_188_8_9"),
            9,
        ),
        (
            "Pub_Steffan2025_288_8_12",
            build_tile_code(3, 3, 10, 10, [(1, 0), (2, 0), (0, 2)], [(0, 0), (2, 1), (2, 2)], prune=True, name="Pub_288_8_12"),
            12,
        ),
    ]

    targets = list(baselines)
    seen = {b[0] for b in baselines}
    for w in winners[:5]:
        for key in ("grafted", "ungrafted"):
            nm = w[key]["name"]
            if nm in seen:
                continue
            p = Path(f"artifacts/codes/{nm}.json")
            if p.exists():
                seen.add(nm)
                targets.append((nm, load_code_json(p), w[key]["d"]))

    print(f"Benchmarking {len(targets)} codes in parallel (Stim + ldpc BP-OSD, 1000 shots)...")
    report = {}
    with ProcessPoolExecutor(max_workers=min(8, len(targets))) as ex:
        for label, res in ex.map(_bench_one, targets):
            report[label] = res
            cc03 = res["code_capacity"]["0.03"]
            cz2 = res["circuit_level_Z_p002"]
            cx2 = res["circuit_level_X_p002"]
            cz3 = res["circuit_level_Z_p003"]
            print(
                f"  {label:<32} [[{res['n']:3d},{res['k']:2d},{res['d']:2d}]] kd2/n={res['kd2_n']:5.3f} | "
                f"cc@3%={cc03['ler_per_logical']:.5f} | "
                f"d_circ_ub(Z/X)={cz2['d_circ_ub']}/{cx2['d_circ_ub']} | "
                f"circ@0.2%={cz2['ler_per_round_per_logical']:.5f} | "
                f"circ@0.3%={cz3['ler_per_round_per_logical']:.5f} ({res['elapsed_sec']}s)"
            )

    out = Path("results/stage3_circuit_benchmark.json")
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved circuit benchmark to {out}")


if __name__ == "__main__":
    main()
