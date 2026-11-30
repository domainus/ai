"""Stage 6 Publication Upgrade for Planar Weight-6 qLDPC (`Fam1_3x4_k12`):
  1. Scales `Fam1_3x4_k12` to `d = 12` (`[[432, 12, 12]]`, `Mx=10, My=15`, preserving `kd^2/n = 4.000`),
     synthesizing its hook-safe orthogonal-sweep (`xy`/`yx`) CaDiCaL SAT interleaved schedule (depth 8).
  2. Runs ONLY the new sub-threshold scaling points not already in `stage5_interleaved_rd_study.json`:
       - `p = 0.20%` across the full ladder (`d = 6, 8, 10, 12`), AND
       - `Fam1_3x4_k12_n432_d12` (`[[432, 12, 12]]`, `R = 12`) at `p in {0.20%, 0.25%, 0.30%}`,
     dispatched 1 `(code, p, basis)` per worker (zero duplicate `BpLsdDecoder` construction overhead!),
     and merges cleanly with Stage 5's verified `d = 6, 8, 10` (`p = 0.25%, 0.30%`) points to extract
     exact sub-threshold exponential suppression factors Lambda_Z and Lambda_X (per Delta_d = 2).
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from ldpc.bplsd_decoder import BpLsdDecoder

from research.planar_qldpc_w6.src.circuit_eval import dem_to_matrices
from research.planar_qldpc_w6.src.css_code import build_tile_code
from research.planar_qldpc_w6.src.interleaved_scheduler import (
    build_interleaved_stim_circuit,
    find_min_depth_interleaved_schedule,
)

F_FAM1 = [(0, 0), (1, 1), (2, 3)]
G_FAM1 = [(0, 3), (1, 1), (2, 0)]


def per_round_per_logical(p_blk: float, rounds: int, k: int) -> float:
    if p_blk <= 0.0:
        return 0.0
    if p_blk >= 1.0:
        return 1.0
    pr = 1.0 - (1.0 - p_blk) ** (1.0 / rounds)
    return 1.0 - (1.0 - pr) ** (1.0 / k)


def _worker_point(args: tuple) -> dict:
    name, mx, my, d_exp, layers, p, shots, basis, seed = args
    t0 = time.perf_counter()
    code = build_tile_code(3, 4, mx, my, F_FAM1, G_FAM1, prune=True, name=name)
    circuit = build_interleaved_stim_circuit(code, layers, rounds=d_exp, p=p, basis=basis)
    dem = circuit.detector_error_model(decompose_errors=False)
    H_dem, L_dem, probs = dem_to_matrices(dem)
    dec = BpLsdDecoder(
        H_dem,
        error_channel=probs.tolist(),
        max_iter=30,
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        lsd_method="LSD_0",
        lsd_order=0,
    )
    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    fails = 0
    for i in range(shots):
        corr = dec.decode(dets[i].astype(np.uint8)).astype(np.uint8)
        if np.any(((L_dem @ corr) & 1) != obs[i].astype(np.uint8)):
            fails += 1
    dt = round(time.perf_counter() - t0, 2)
    ler_b = fails / shots
    ler_p = per_round_per_logical(ler_b, d_exp, code.k)
    del circuit, dem, H_dem, L_dem, probs, dec, sampler, dets, obs
    import gc; gc.collect()
    return {
        "name": name,
        "p": p,
        "basis": basis,
        "errors": fails,
        "shots": shots,
        "ler_block": ler_b,
        "ler_prpl": ler_p,
        "elapsed_sec": dt,
    }


def main() -> None:
    t0 = time.perf_counter()
    s5_path = Path("research/planar_qldpc_w6/results/stage5_interleaved_rd_study.json")
    s5 = json.loads(s5_path.read_text())

    specs = [
        ("Fam1_3x4_k12_n120_k12_d6", 4, 7, 6),
        ("Fam1_3x4_k12_n192_k12_d8", 6, 9, 8),
        ("Fam1_3x4_k12_n300_k12_d10", 8, 12, 10),
        ("Fam1_3x4_k12_n432_k12_d12", 10, 15, 12),
    ]

    out = {"meta": {"decoder": "BP-LSD-0 (max_iter=30, lsd_order=0)", "order": "xy/yx"}, "codes": {}}
    jobs = []
    # Seed results map with existing verified Stage 5 points (p=0.25%, 0.30% for d=6,8,10)
    res_map: dict[tuple, dict] = {}
    for name, mx, my, d_exp in specs:
        code = build_tile_code(3, 4, mx, my, F_FAM1, G_FAM1, prune=True, name=name)
        depth, layers = find_min_depth_interleaved_schedule(
            code.hx, code.hz, max_depth=9, qubit_coords=code.qubit_coords, z_order="xy", x_order="yx", conf_budget=40000
        )
        print(
            f"=== {name}: [[{code.n}, {code.k}, {d_exp}]] (kd^2/n={code.k*d_exp*d_exp/code.n:.3f}) | depth={depth} ===",
            flush=True,
        )
        out["codes"][name] = {
            "n": int(code.n),
            "k": int(code.k),
            "d": d_exp,
            "kd2_n": round(code.k * d_exp * d_exp / code.n, 4),
            "mx": mx,
            "my": my,
            "depth": int(depth),
            "sweeps": [],
        }

        # Pull Stage 5 points if present
        s5_code = s5["threshold_sweep_R_eq_d"].get(name, {})
        for basis in ("Z", "X"):
            b_dict = s5_code.get(basis, {})
            for p_str, rec in b_dict.items():
                p_val = float(p_str)
                if p_val in (0.0025, 0.0030):
                    res_map[(name, p_val, basis)] = {
                        "name": name,
                        "p": p_val,
                        "basis": basis,
                        "errors": int(rec["fails"]),
                        "shots": int(rec["shots"]),
                        "ler_block": float(rec["ler_block"]),
                        "ler_prpl": float(rec["ler_per_round_per_logical"]),
                        "source": "stage5",
                    }

        # Queue ONLY the missing points with memory-safe shot budgets (<1.6 GB total RSS across 4 workers):
        # p=0.20% for all 4 sizes, plus p=0.25%, 0.30% for d=12!
        new_ps = [(0.0020, 1500 if d_exp <= 8 else (600 if d_exp == 10 else 400))]
        if d_exp == 12:
            new_ps.extend([(0.0025, 400), (0.0030, 400)])
        for p, shots in new_ps:
            for basis, b_off in (("Z", 10000), ("X", 20000)):
                jobs.append((name, mx, my, d_exp, layers, p, shots, basis, b_off + d_exp * 100 + int(p * 10000)))

    print(f"Dispatching ONLY {len(jobs)} new (code, p, basis) jobs across 4 memory-safe workers...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker_point, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            r["source"] = "stage6"
            res_map[(r["name"], r["p"], r["basis"])] = r
            print(
                f"  [done] {r['name']:26s} p={r['p']*100:.2f}% {r['basis']}: "
                f"{r['errors']:4d}/{r['shots']:4d} (prpl={r['ler_prpl']:.3e}) [{r['elapsed_sec']}s]",
                flush=True,
            )

    p_vals = [0.0020, 0.0025, 0.0030]
    for name, _, _, d_exp in specs:
        for p in p_vals:
            if (name, p, "Z") not in res_map or (name, p, "X") not in res_map:
                continue
            rz = res_map[(name, p, "Z")]
            rx = res_map[(name, p, "X")]
            out["codes"][name]["sweeps"].append({
                "p": p,
                "rounds": d_exp,
                "shots_z": rz["shots"],
                "errors_z": rz["errors"],
                "ler_block_z": rz["ler_block"],
                "ler_prpl_z": rz["ler_prpl"],
                "shots_x": rx["shots"],
                "errors_x": rx["errors"],
                "ler_block_x": rx["ler_block"],
                "ler_prpl_x": rx["ler_prpl"],
                "source": rz["source"],
            })

    # Compute exact sub-threshold Lambda (suppression factor per Delta_d = 2)
    lambdas = {}
    for p in p_vals:
        pts_z, pts_x = [], []
        for name, _, _, d_exp in specs:
            row = next((r for r in out["codes"][name]["sweeps"] if r["p"] == p), None)
            if row is None:
                continue
            if row["errors_z"] >= 2:
                pts_z.append((d_exp, row["ler_prpl_z"]))
            if row["errors_x"] >= 2:
                pts_x.append((d_exp, row["ler_prpl_x"]))
        entry = {}
        if len(pts_z) >= 2:
            ds = np.array([x[0] for x in pts_z], dtype=float)
            ys = np.log([x[1] for x in pts_z])
            slope = float(np.polyfit(ds, ys, 1)[0])
            entry["lambda_z_per_d2"] = round(math.exp(-2.0 * slope), 3)
            entry["fit_ds_z"] = [int(x[0]) for x in pts_z]
        if len(pts_x) >= 2:
            ds = np.array([x[0] for x in pts_x], dtype=float)
            ys = np.log([x[1] for x in pts_x])
            slope = float(np.polyfit(ds, ys, 1)[0])
            entry["lambda_x_per_d2"] = round(math.exp(-2.0 * slope), 3)
            entry["fit_ds_x"] = [int(x[0]) for x in pts_x]
        lambdas[f"{p:.4f}"] = entry
    out["subthreshold_lambda"] = lambdas
    out["meta"]["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)

    out_path = Path("research/planar_qldpc_w6/results/stage6_fam1_d12_subthreshold.json")
    out_path.write_text(json.dumps(out, indent=2))
    print("\nSub-threshold Lambda (per Delta_d=2):", json.dumps(lambdas, indent=2))
    print(f"Saved -> {out_path} in {out['meta']['total_elapsed_sec']}s")


if __name__ == "__main__":
    main()
