"""Stage 4 (Fast BP-LSD): Circuit-Level Threshold & Head-to-Head Decoding Study
for Weight-6 Planar Open-Boundary qLDPC Codes.

Combines the 10 verified Part 1 BP-OSD DEM circuit-level distances (R=4, coord_rev/coord,
12 CNOT layers) with a fast, memory-safe Stim + BpLsdDecoder (LSD_CS, lsd_order=2)
threshold sweep across p in {0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.004} at R=4 rounds.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.circuit_eval import build_stim_memory_circuit, dem_to_matrices
from src.css_code import CSSCode, build_tile_code
from ldpc.bplsd_decoder import BpLsdDecoder


# Verified Part 1 BP-OSD DEM circuit-level distance results (R=4, 12 CNOT layers, coord_rev/coord)
PART1_VERIFIED = {
    "Pub_Liang2025_88_6_6": {"n": 88, "k": 6, "d_exact": 6, "kd2_n": 2.4545, "d_circ_Z_ub": 6, "d_circ_X_ub": 6, "layers": 12},
    "Pub_Liang2025_188_8_9": {"n": 188, "k": 8, "d_exact": 9, "kd2_n": 3.4468, "d_circ_Z_ub": 10, "d_circ_X_ub": 9, "layers": 12},
    "Pub_Steffan2025_288_8_12": {"n": 288, "k": 8, "d_exact": 12, "kd2_n": 4.0000, "d_circ_Z_ub": 12, "d_circ_X_ub": 13, "layers": 12},
    "Fam1_3x4_k12_n120_k12_d6": {"n": 120, "k": 12, "d_exact": 6, "kd2_n": 3.6000, "d_circ_Z_ub": 6, "d_circ_X_ub": 6, "layers": 12},
    "Grafted_Fam1_3x4_k12_n117_k12_d6": {"n": 117, "k": 12, "d_exact": 6, "kd2_n": 3.6923, "d_circ_Z_ub": 6, "d_circ_X_ub": 6, "layers": 12},
    "Fam1_3x4_k12_n192_k12_d8": {"n": 192, "k": 12, "d_exact": 8, "kd2_n": 4.0000, "d_circ_Z_ub": 7, "d_circ_X_ub": 8, "layers": 12},
    "Fam1_3x4_k12_n300_k12_d10": {"n": 300, "k": 12, "d_exact": 10, "kd2_n": 4.0000, "d_circ_Z_ub": 10, "d_circ_X_ub": 10, "layers": 12},
    "Grafted_Fam3_3x4_k10_n109_k10_d6": {"n": 109, "k": 10, "d_exact": 6, "kd2_n": 3.3028, "d_circ_Z_ub": 6, "d_circ_X_ub": 5, "layers": 12},
    "Grafted_Fam3_3x4_k10_n175_k10_d8": {"n": 175, "k": 10, "d_exact": 8, "kd2_n": 3.6571, "d_circ_Z_ub": 7, "d_circ_X_ub": 8, "layers": 12},
    "Grafted_Fam2_3x4_k10_n217_k10_d9": {"n": 217, "k": 10, "d_exact": 9, "kd2_n": 3.7327, "d_circ_Z_ub": 9, "d_circ_X_ub": 9, "layers": 12},
}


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


def wilson_ci(fails: int, shots: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if shots <= 0:
        return (0.0, 1.0)
    p = fails / shots
    denom = 1.0 + z * z / shots
    center = (p + z * z / (2.0 * shots)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * shots)) / shots) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def per_round_per_logical(p_block: float, rounds: int, k: int) -> float:
    if p_block <= 0.0:
        return 0.0
    if p_block >= 1.0:
        return 1.0
    p_round = 1.0 - (1.0 - p_block) ** (1.0 / max(rounds, 1))
    return 1.0 - (1.0 - p_round) ** (1.0 / max(k, 1))


def _eval_point(args):
    label, code, rounds, p, basis, shots, sample_seed = args
    t0 = time.perf_counter()
    circuit = build_stim_memory_circuit(
        code,
        rounds=rounds,
        p=p,
        basis=basis,
        seed=0,
        x_order_mode="coord_rev",
        z_order_mode="coord",
    )
    dem = circuit.detector_error_model(decompose_errors=False)
    H_dem, L_dem, probs = dem_to_matrices(dem)
    dec = BpLsdDecoder(
        H_dem,
        error_channel=probs.tolist(),
        max_iter=30,
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        lsd_method="LSD_CS",
        lsd_order=2,
    )
    sampler = circuit.compile_detector_sampler(seed=sample_seed)
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    fails = 0
    for s_i in range(shots):
        corr = dec.decode(dets[s_i].astype(np.uint8)).astype(np.uint8)
        pred_obs = (L_dem @ corr) & 1
        if np.any(pred_obs != obs[s_i].astype(np.uint8)):
            fails += 1

    p_blk = fails / shots
    lo_blk, hi_blk = wilson_ci(fails, shots)
    num_dets = int(dem.num_detectors)
    num_errs = int(H_dem.shape[1])
    del circuit, dem, H_dem, L_dem, probs, dec, sampler, dets, obs
    gc.collect()
    return (
        label,
        basis,
        p,
        {
            "shots": shots,
            "fails": fails,
            "ler_block": p_blk,
            "ler_block_ci95": [lo_blk, hi_blk],
            "ler_per_round_per_logical": per_round_per_logical(p_blk, rounds, code.k),
            "ler_prpl_ci95": [
                per_round_per_logical(lo_blk, rounds, code.k),
                per_round_per_logical(hi_blk, rounds, code.k),
            ],
            "num_detectors": num_dets,
            "num_dem_errors": num_errs,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
    )


def main() -> None:
    t_start = time.perf_counter()
    codes: List[Tuple[str, CSSCode]] = [
        (
            "Pub_Liang2025_88_6_6",
            build_tile_code(3, 3, 4, 6, [(0, 0), (1, 2), (2, 2)], [(1, 0), (0, 1), (0, 2)], prune=True, name="Pub_88_6_6"),
        ),
        (
            "Pub_Liang2025_188_8_9",
            build_tile_code(3, 4, 6, 10, [(1, 0), (2, 0), (0, 2)], [(0, 0), (0, 1), (1, 3)], prune=True, name="Pub_188_8_9"),
        ),
        (
            "Pub_Steffan2025_288_8_12",
            build_tile_code(3, 3, 10, 10, [(1, 0), (2, 0), (0, 2)], [(0, 0), (2, 1), (2, 2)], prune=True, name="Pub_288_8_12"),
        ),
    ]
    for fn in [
        "Fam1_3x4_k12_n120_k12_d6",
        "Grafted_Fam1_3x4_k12_n117_k12_d6",
        "Fam1_3x4_k12_n192_k12_d8",
        "Fam1_3x4_k12_n300_k12_d10",
        "Grafted_Fam3_3x4_k10_n109_k10_d6",
        "Grafted_Fam3_3x4_k10_n175_k10_d8",
        "Grafted_Fam2_3x4_k10_n217_k10_d9",
    ]:
        codes.append((fn, load_code_json(ROOT / "artifacts" / "codes" / f"{fn}.json")))

    rounds = 4
    # Sub-threshold + threshold crossing grid (fast for BP-LSD, avoids percolating p>=0.005)
    p_grid = [
        (0.0010, 800),
        (0.0015, 600),
        (0.0020, 600),
        (0.0025, 500),
        (0.0030, 400),
        (0.0035, 300),
        (0.0040, 250),
    ]
    eval_tasks = []
    for idx, (lbl, c) in enumerate(codes):
        for p_idx, (p_val, base_shots) in enumerate(p_grid):
            # Scale shots modestly on n>=280 so every job finishes in <= 25s
            shots = base_shots if c.n <= 220 else max(200, base_shots // 2)
            eval_tasks.append((lbl, c, rounds, p_val, "Z", shots, 1000 + idx * 100 + p_idx))
            if p_val == 0.0020:
                eval_tasks.append((lbl, c, rounds, p_val, "X", min(shots, 400), 5000 + idx * 100 + p_idx))

    print(f"Dispatching {len(eval_tasks)} BP-LSD (order=2, R={rounds}) jobs across 6 CPU workers...", flush=True)
    sweep: Dict[str, Dict[str, Dict[str, dict]]] = {lbl: {"Z": {}, "X": {}} for lbl, _ in codes}
    done = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_eval_point, t) for t in eval_tasks]
        for fut in as_completed(futs):
            lbl, basis, p_val, res = fut.result()
            sweep[lbl][basis][f"{p_val:.4f}"] = res
            done += 1
            if done % 10 == 0 or done == len(eval_tasks):
                print(
                    f"  [{done:2d}/{len(eval_tasks)}] {lbl:<34} {basis} p={p_val:.4f} fails={res['fails']}/{res['shots']} "
                    f"prpl={res['ler_per_round_per_logical']:.2e} ({res['elapsed_sec']}s | total {time.perf_counter()-t_start:.1f}s)",
                    flush=True,
                )

    analysis = {}
    for lbl, _ in codes:
        p1 = PART1_VERIFIED[lbl]
        pts = []
        for p_str, rec in sorted(sweep[lbl]["Z"].items()):
            if rec["fails"] >= 2:
                pts.append((math.log(float(p_str)), math.log(rec["ler_per_round_per_logical"])))
        slope = None
        if len(pts) >= 2:
            xs = np.array([x for x, _ in pts])
            ys = np.array([y for _, y in pts])
            slope = float(np.polyfit(xs, ys, 1)[0])
        analysis[lbl] = {
            "effective_suppression_slope_Z": round(slope, 3) if slope is not None else None,
            "d_exact": p1["d_exact"],
            "d_circ_min_ub": min(p1["d_circ_Z_ub"], p1["d_circ_X_ub"]),
            "ratio_d_circ_to_d": round(min(p1["d_circ_Z_ub"], p1["d_circ_X_ub"]) / p1["d_exact"], 3),
        }

    crossings = {}
    for a_lbl, b_lbl, cname in [
        ("Fam1_3x4_k12_n120_k12_d6", "Fam1_3x4_k12_n192_k12_d8", "Fam1_d6_vs_d8"),
        ("Grafted_Fam1_3x4_k12_n117_k12_d6", "Fam1_3x4_k12_n192_k12_d8", "Fam1_grafted_d6_vs_d8"),
        ("Fam1_3x4_k12_n192_k12_d8", "Fam1_3x4_k12_n300_k12_d10", "Fam1_d8_vs_d10"),
        ("Grafted_Fam3_3x4_k10_n109_k10_d6", "Grafted_Fam3_3x4_k10_n175_k10_d8", "Fam3_d6_vs_d8"),
    ]:
        ps = sorted(float(k) for k in sweep[a_lbl]["Z"].keys())
        ya = [sweep[a_lbl]["Z"][f"{p:.4f}"]["ler_per_round_per_logical"] for p in ps]
        yb = [sweep[b_lbl]["Z"][f"{p:.4f}"]["ler_per_round_per_logical"] for p in ps]
        cross_p = None
        for i in range(len(ps) - 1):
            d0 = ya[i] - yb[i]
            d1 = ya[i + 1] - yb[i + 1]
            if d0 > 0 and d1 <= 0:
                frac = d0 / (d0 - d1)
                cross_p = ps[i] + frac * (ps[i + 1] - ps[i])
                break
        crossings[cname] = round(cross_p, 5) if cross_p is not None else None

    out_payload = {
        "meta": {
            "rounds": rounds,
            "schedule": "coord_rev/coord (12 CNOT layers: 6 Z + 6 X)",
            "distance_method": "randomized_bposd_dem_logical_coset_search (R=4)",
            "noise_model": "standard_uniform_circuit_level_depolarizing",
            "decoder": "ldpc_BpLsdDecoder(minimum_sum, ms_scaling=0.625, max_iter=30, LSD_CS, lsd_order=2)",
            "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "part1_circuit_distance": PART1_VERIFIED,
        "threshold_sweep": sweep,
        "analysis": analysis,
        "threshold_crossings_Z": crossings,
    }
    out_path = ROOT / "results" / "stage4_stim_circuit_study.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved full results to {out_path} in {out_payload['meta']['total_elapsed_sec']}s", flush=True)
    print("Z-basis threshold crossings:", crossings, flush=True)
    print("\n=== Summary Table (Z-basis LER per round per logical) ===", flush=True)
    for lbl, _ in codes:
        p1 = PART1_VERIFIED[lbl]
        z0015 = sweep[lbl]["Z"]["0.0015"]["ler_per_round_per_logical"]
        z0020 = sweep[lbl]["Z"]["0.0020"]["ler_per_round_per_logical"]
        z0030 = sweep[lbl]["Z"]["0.0030"]["ler_per_round_per_logical"]
        z0040 = sweep[lbl]["Z"]["0.0040"]["ler_per_round_per_logical"]
        x0020 = sweep[lbl]["X"]["0.0020"]["ler_per_round_per_logical"]
        print(
            f"  {lbl:<34} [[{p1['n']:3d},{p1['k']:2d},{p1['d_exact']:2d}]] d_circ={p1['d_circ_Z_ub']:2d}/{p1['d_circ_X_ub']:2d} | "
            f"Z@0.15%={z0015:.2e} | Z@0.2%={z0020:.2e} (X={x0020:.2e}) | Z@0.3%={z0030:.2e} | Z@0.4%={z0040:.2e} | slope={analysis[lbl]['effective_suppression_slope_Z']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
