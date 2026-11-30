"""Stage 4: Memory-Bounded Stim + BP-OSD Circuit-Level Distance & Threshold Study
for Weight-6 Planar Open-Boundary qLDPC Codes.

Runs two CPU-parallel experiments with bounded memory:
  1. Circuit-level distance (d_circ_Z_ub, d_circ_X_ub) & schedule evaluation at R=4 rounds
     via randomized BP-OSD logical-coset search directly on the Stim Detector Error Model
     (DEM), explicitly freeing decoder state after every trial to keep RSS bounded.
  2. Full circuit-level depolarizing memory threshold sweep at R=6 rounds across
     p in {0.001, 0.002, 0.003, 0.004, 0.005, 0.006} (Z-basis across all codes, plus
     X-basis at p=0.002, 0.003 and full X-basis curve on Fam1_117 & Fam1_192),
     with Wilson 95% CIs, log-log error-suppression slopes, and Fam1 crossing estimates.
"""

from __future__ import annotations

import gc
import json
import math
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csc_matrix, vstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.circuit_eval import (
    build_stim_memory_circuit,
    dem_to_matrices,
    schedule_css_cnots_layered,
)
from src.css_code import CSSCode, build_tile_code
from ldpc.bposd_decoder import BpOsdDecoder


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


def bposd_dem_dist_ub(H_dem, L_dem, probs, n_trials: int = 24, seed: int = 0) -> int:
    """Find low-weight undetectable logical errors in DEM via BP-OSD coset search."""
    rng = np.random.default_rng(seed)
    m_det, n_err = H_dem.shape
    k_obs = L_dem.shape[0]
    best_w = 10**9
    for t in range(n_trials):
        if t < k_obs:
            obs_row = L_dem[t : t + 1]
        else:
            mask = rng.integers(0, 2, size=k_obs, dtype=np.uint8)
            if not mask.any():
                mask[0] = 1
            obs_row = ((mask @ L_dem) & 1).reshape(1, -1)
        p_j = np.clip(probs * rng.uniform(0.5, 1.5, size=n_err), 1e-6, 0.45)
        H_aug = vstack([H_dem, csc_matrix(obs_row)], format="csc")
        dec = BpOsdDecoder(
            H_aug,
            error_channel=p_j.tolist(),
            max_iter=30,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="OSD_CS",
            osd_order=2,
        )
        syn = np.zeros(m_det + 1, dtype=np.uint8)
        syn[-1] = 1
        e = dec.decode(syn).astype(np.uint8)
        if not np.any((H_dem @ e) & 1) and np.any((L_dem @ e) & 1):
            w = int(e.sum())
            if w < best_w:
                best_w = w
        del dec, H_aug
    gc.collect()
    return best_w


def _search_schedule_for_code(args):
    label, code, exact_d, search_rounds = args
    t0 = time.perf_counter()
    if code.n <= 200:
        candidates = [
            ("coord_rev", "coord", 0),
            ("coord", "coord_rev", 0),
            ("coord", "coord", 0),
            ("coord_rev", "coord_rev", 0),
        ]
        n_trials = 28
    else:
        candidates = [
            ("coord_rev", "coord", 0),
            ("coord", "coord", 0),
        ]
        n_trials = 20

    best = None
    all_scheds = []
    for idx, (x_mode, z_mode, seed) in enumerate(candidates):
        z_layers, x_layers = schedule_css_cnots_layered(
            code.hx, code.hz, seed=seed, x_order_mode=x_mode, z_order_mode=z_mode, qubit_coords=code.qubit_coords
        )
        depth = len(z_layers) + len(x_layers)
        cz = build_stim_memory_circuit(
            code, rounds=search_rounds, p=0.002, basis="Z", seed=seed, x_order_mode=x_mode, z_order_mode=z_mode
        )
        cx = build_stim_memory_circuit(
            code, rounds=search_rounds, p=0.002, basis="X", seed=seed, x_order_mode=x_mode, z_order_mode=z_mode
        )
        Hz, Lz, pz = dem_to_matrices(cz.detector_error_model(decompose_errors=False))
        dz = bposd_dem_dist_ub(Hz, Lz, pz, n_trials=n_trials, seed=10 * idx + 1)
        del cz, Hz, Lz, pz
        gc.collect()

        Hx, Lx, px = dem_to_matrices(cx.detector_error_model(decompose_errors=False))
        dx = bposd_dem_dist_ub(Hx, Lx, px, n_trials=n_trials, seed=10 * idx + 2)
        del cx, Hx, Lx, px
        gc.collect()

        d_min = min(dz, dx)
        rec = {
            "x_order_mode": x_mode,
            "z_order_mode": z_mode,
            "seed": seed,
            "search_rounds": search_rounds,
            "bposd_trials": n_trials,
            "z_cnot_layers": len(z_layers),
            "x_cnot_layers": len(x_layers),
            "total_cnot_layers": depth,
            "d_circ_Z_ub": dz,
            "d_circ_X_ub": dx,
            "d_circ_min_ub": d_min,
        }
        all_scheds.append(rec)
        key = (d_min, dz + dx, -depth)
        if best is None or key > best[0]:
            best = (key, rec)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return label, {
        "n": code.n,
        "k": code.k,
        "d_exact": exact_d,
        "kd2_n": round(code.k * exact_d * exact_d / code.n, 4),
        "search_rounds": search_rounds,
        "best_schedule": best[1],
        "all_schedules": all_scheds,
        "worker_peak_rss_mb": round(rss_mb, 1),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _eval_point(args):
    label, code, exact_d, sched, rounds, p, basis, shots, sample_seed, osd_order = args
    t0 = time.perf_counter()
    circuit = build_stim_memory_circuit(
        code,
        rounds=rounds,
        p=p,
        basis=basis,
        seed=sched["seed"],
        x_order_mode=sched["x_order_mode"],
        z_order_mode=sched["z_order_mode"],
    )
    dem = circuit.detector_error_model(decompose_errors=False)
    H_dem, L_dem, probs = dem_to_matrices(dem)
    dec = BpOsdDecoder(
        H_dem,
        error_channel=probs.tolist(),
        max_iter=60,
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        osd_method="OSD_CS",
        osd_order=osd_order,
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
    codes: List[Tuple[str, CSSCode, int]] = [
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
    for fn, d_val in [
        ("Fam1_3x4_k12_n120_k12_d6", 6),
        ("Grafted_Fam1_3x4_k12_n117_k12_d6", 6),
        ("Fam1_3x4_k12_n192_k12_d8", 8),
        ("Fam1_3x4_k12_n300_k12_d10", 10),
        ("Grafted_Fam3_3x4_k10_n109_k10_d6", 6),
        ("Grafted_Fam3_3x4_k10_n175_k10_d8", 8),
        ("Grafted_Fam2_3x4_k10_n217_k10_d9", 9),
    ]:
        p_json = ROOT / "artifacts" / "codes" / f"{fn}.json"
        codes.append((fn, load_code_json(p_json), d_val))

    search_rounds = 4
    rounds = 6
    print(f"=== Part 1: BP-OSD DEM Circuit-Level Distance Optimization (R={search_rounds}, workers=2) ===", flush=True)
    sched_tasks = [(lbl, c, d, search_rounds) for lbl, c, d in codes]
    sched_results: Dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for lbl, res in ex.map(_search_schedule_for_code, sched_tasks):
            sched_results[lbl] = res
            bs = res["best_schedule"]
            print(
                f"  {lbl:<34} [[{res['n']:3d},{res['k']:2d},{res['d_exact']:2d}]] kd2/n={res['kd2_n']:5.3f} | "
                f"d_circ_ub(Z/X)={bs['d_circ_Z_ub']:2d}/{bs['d_circ_X_ub']:2d} "
                f"(layers={bs['z_cnot_layers']}+{bs['x_cnot_layers']}={bs['total_cnot_layers']}, "
                f"mode={bs['x_order_mode']}/{bs['z_order_mode']}, peak={res['worker_peak_rss_mb']:.0f}MB) [{res['elapsed_sec']}s]",
                flush=True,
            )

    print("\n=== Part 2: Circuit-Level Depolarizing Threshold Sweep (Stim + BP-OSD order 4, R=6, workers=4) ===", flush=True)
    p_grid = [
        (0.001, 2500),
        (0.002, 2500),
        (0.003, 2000),
        (0.004, 1500),
        (0.005, 1200),
        (0.006, 1200),
    ]
    eval_tasks = []
    for idx, (lbl, c, d) in enumerate(codes):
        bs = sched_results[lbl]["best_schedule"]
        for p_idx, (p_val, n_shots) in enumerate(p_grid):
            eval_tasks.append((lbl, c, d, bs, rounds, p_val, "Z", n_shots, 1000 + idx * 100 + p_idx, 4))
            if p_val in (0.002, 0.003) or lbl in ("Grafted_Fam1_3x4_k12_n117_k12_d6", "Fam1_3x4_k12_n192_k12_d8"):
                eval_tasks.append((lbl, c, d, bs, rounds, p_val, "X", min(n_shots, 1500), 5000 + idx * 100 + p_idx, 4))

    print(f"Dispatching {len(eval_tasks)} circuit-level Monte Carlo jobs across 4 CPU workers...", flush=True)
    sweep: Dict[str, Dict[str, Dict[str, dict]]] = {lbl: {"Z": {}, "X": {}} for lbl, _, _ in codes}
    done = 0
    with ProcessPoolExecutor(max_workers=4) as ex:
        for lbl, basis, p_val, res in ex.map(_eval_point, eval_tasks):
            sweep[lbl][basis][f"{p_val:.4f}"] = res
            done += 1
            if done % 10 == 0 or done == len(eval_tasks):
                print(f"  Completed {done}/{len(eval_tasks)} jobs ({time.perf_counter() - t_start:.1f}s elapsed)", flush=True)

    analysis = {}
    for lbl, c, d in codes:
        pts = []
        for p_str, rec in sorted(sweep[lbl]["Z"].items()):
            if float(p_str) <= 0.0045 and rec["fails"] >= 3:
                pts.append((math.log(float(p_str)), math.log(rec["ler_per_round_per_logical"])))
        slope = None
        if len(pts) >= 2:
            xs = np.array([x for x, _ in pts])
            ys = np.array([y for _, y in pts])
            slope = float(np.polyfit(xs, ys, 1)[0])
        analysis[lbl] = {
            "effective_suppression_slope_Z": round(slope, 3) if slope is not None else None,
            "d_exact": d,
            "d_circ_min_ub": sched_results[lbl]["best_schedule"]["d_circ_min_ub"],
            "ratio_d_circ_to_d": round(sched_results[lbl]["best_schedule"]["d_circ_min_ub"] / d, 3),
        }

    crossings = {}
    for a_lbl, b_lbl, cname in [
        ("Fam1_3x4_k12_n120_k12_d6", "Fam1_3x4_k12_n192_k12_d8", "Fam1_d6_vs_d8"),
        ("Grafted_Fam1_3x4_k12_n117_k12_d6", "Fam1_3x4_k12_n192_k12_d8", "Fam1_grafted_d6_vs_d8"),
        ("Fam1_3x4_k12_n192_k12_d8", "Fam1_3x4_k12_n300_k12_d10", "Fam1_d8_vs_d10"),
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
            "search_rounds": search_rounds,
            "sweep_rounds": rounds,
            "distance_method": "randomized_bposd_dem_logical_coset_search",
            "noise_model": "standard_uniform_circuit_level_depolarizing",
            "decoder": "ldpc_BpOsdDecoder(minimum_sum, ms_scaling=0.625, max_iter=60, OSD_CS, osd_order=4)",
            "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "schedule_optimization": sched_results,
        "threshold_sweep": sweep,
        "analysis": analysis,
        "fam1_threshold_crossings_Z": crossings,
    }
    out_path = ROOT / "results" / "stage4_stim_circuit_study.json"
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved full results to {out_path} in {out_payload['meta']['total_elapsed_sec']}s", flush=True)
    print("Fam1 Z-basis threshold crossings:", crossings, flush=True)
    print("\n=== Summary Table (Z-basis LER per round per logical) ===", flush=True)
    for lbl, _, _ in codes:
        s = sched_results[lbl]["best_schedule"]
        z002 = sweep[lbl]["Z"]["0.0020"]["ler_per_round_per_logical"]
        z003 = sweep[lbl]["Z"]["0.0030"]["ler_per_round_per_logical"]
        z005 = sweep[lbl]["Z"]["0.0050"]["ler_per_round_per_logical"]
        print(
            f"  {lbl:<34} d={sched_results[lbl]['d_exact']:2d} d_circ={s['d_circ_Z_ub']:2d}/{s['d_circ_X_ub']:2d} | "
            f"p=0.2%: {z002:.2e} | p=0.3%: {z003:.2e} | p=0.5%: {z005:.2e} | slope={analysis[lbl]['effective_suppression_slope_Z']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
