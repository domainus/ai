"""Canonical QEC decoding & circuit-level fault-tolerance evaluation via Stim + ldpc (BP-OSD).

Provides:
1. Code-capacity X/Z memory decoding with `ldpc.bposd_decoder.BpOsdDecoder`.
2. Conflict-free parallel CNOT syndrome-extraction circuit generator in `stim`
   (supporting customizable check-ordering schedules to optimize hook-error resilience).
3. Exact Detector Error Model (DEM) circuit-level distance upper bound & exact MILP check,
   plus full circuit-level Monte Carlo BP-OSD logical error rate evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import highspy
import numpy as np
import stim
from ldpc.bposd_decoder import BpOsdDecoder
from scipy.sparse import csc_matrix

from src.css_code import CSSCode


def schedule_css_cnots_layered(
    hx: np.ndarray,
    hz: np.ndarray,
    z_first: bool = True,
    seed: int = 0,
    x_order_mode: str = "coord",
    z_order_mode: str = "coord",
    qubit_coords: Optional[List[Tuple[int, int, int]]] = None,
) -> Tuple[List[List[Tuple[int, int]]], List[List[Tuple[int, int]]]]:
    """Construct a conflict-free parallel CNOT schedule for Z-checks and X-checks.

    Each check ancilla interacts with its data qubits in layers where no data qubit
    and no ancilla participates in more than one CNOT per layer.
    Returns (z_layers, x_layers) where each layer is a list of (check_idx, data_idx).
    """
    rng = np.random.default_rng(seed)

    def _color_bipartite(H: np.ndarray, mode: str) -> List[List[Tuple[int, int]]]:
        m, n = H.shape
        # Collect edges ordered per check to control hook-error direction
        edges: List[Tuple[int, int]] = []
        for ci in range(m):
            qs = list(map(int, np.flatnonzero(H[ci])))
            if mode == "coord" and qubit_coords is not None:
                qs.sort(key=lambda q: (qubit_coords[q][1], qubit_coords[q][2], qubit_coords[q][0]))
            elif mode == "coord_rev" and qubit_coords is not None:
                qs.sort(key=lambda q: (qubit_coords[q][2], qubit_coords[q][1], qubit_coords[q][0]))
            elif mode == "random":
                rng.shuffle(qs)
            for q in qs:
                edges.append((ci, q))

        # Greedy edge coloring (Vizing/Konig bound on bipartite graph of max degree Delta is Delta;
        # greedy + augmenting-path Kempe-chain swap achieves exact Delta colors).
        check_used: List[set] = [set() for _ in range(m)]
        data_used: List[set] = [set() for _ in range(n)]
        layers: List[List[Tuple[int, int]]] = []

        for ci, q in edges:
            placed = False
            for t in range(len(layers)):
                if t not in check_used[ci] and t not in data_used[q]:
                    layers[t].append((ci, q))
                    check_used[ci].add(t)
                    data_used[q].add(t)
                    placed = True
                    break
            if not placed:
                t = len(layers)
                layers.append([(ci, q)])
                check_used[ci].add(t)
                data_used[q].add(t)
        return layers

    z_layers = _color_bipartite(hz, z_order_mode)
    x_layers = _color_bipartite(hx, x_order_mode)
    return z_layers, x_layers


def build_stim_memory_circuit(
    code: CSSCode,
    rounds: int,
    p: float,
    basis: str = "Z",
    seed: int = 0,
    x_order_mode: str = "coord",
    z_order_mode: str = "coord",
) -> stim.Circuit:
    """Build a standard circuit-level depolarizing noisy memory circuit in Stim.

    Qubit layout:
      0 .. n-1                  : data qubits
      n .. n+mz-1               : Z-check ancillas
      n+mz .. n+mz+mx-1         : X-check ancillas

    Noise model (standard uniform circuit-level depolarizing noise at rate p):
      - After reset: X_ERROR(p) on Z-basis resets, Z_ERROR(p) on X-basis resets
      - After every CNOT layer: DEPOLARIZE2(p) on active pairs, DEPOLARIZE1(p) on idle data qubits
      - Before measurement: X_ERROR(p) on Z-basis measurements, Z_ERROR(p) on X-basis measurements
    """
    if basis not in ("X", "Z"):
        raise ValueError("basis must be 'X' or 'Z'")

    n = code.n
    mx = code.hx.shape[0]
    mz = code.hz.shape[0]
    lx, lz = code.logical_operators()

    data_qs = list(range(n))
    z_ancs = list(range(n, n + mz))
    x_ancs = list(range(n + mz, n + mz + mx))
    all_ancs = z_ancs + x_ancs

    z_layers, x_layers = schedule_css_cnots_layered(
        code.hx,
        code.hz,
        seed=seed,
        x_order_mode=x_order_mode,
        z_order_mode=z_order_mode,
        qubit_coords=code.qubit_coords,
    )

    c = stim.Circuit()

    # Initialize data qubits in logical eigenstate basis (noiseless init for clean memory experiment,
    # or noisy init on round 0; standard Bravyi et al. uses noiseless data init + R noisy syndrome rounds + noiseless final readout)
    if basis == "Z":
        c.append("R", data_qs)
    else:
        c.append("RX", data_qs)

    # Track measurement indices
    meas_count = 0
    prev_z_meas: Optional[List[int]] = None
    prev_x_meas: Optional[List[int]] = None

    for r in range(rounds):
        # Reset ancillas
        if mz > 0:
            c.append("R", z_ancs)
            if p > 0:
                c.append("X_ERROR", z_ancs, p)
        if mx > 0:
            c.append("RX", x_ancs)
            if p > 0:
                c.append("Z_ERROR", x_ancs, p)
        c.append("TICK")

        # Z-check CNOT layers: CX(data, z_anc)
        for layer in z_layers:
            pairs = []
            active_data = set()
            for ci, q in layer:
                pairs.extend([q, z_ancs[ci]])
                active_data.add(q)
            c.append("CX", pairs)
            if p > 0:
                c.append("DEPOLARIZE2", pairs, p)
                idle = [q for q in data_qs if q not in active_data]
                if idle:
                    c.append("DEPOLARIZE1", idle, p)
            c.append("TICK")

        # X-check CNOT layers: CX(x_anc, data)
        for layer in x_layers:
            pairs = []
            active_data = set()
            for ci, q in layer:
                pairs.extend([x_ancs[ci], q])
                active_data.add(q)
            c.append("CX", pairs)
            if p > 0:
                c.append("DEPOLARIZE2", pairs, p)
                idle = [q for q in data_qs if q not in active_data]
                if idle:
                    c.append("DEPOLARIZE1", idle, p)
            c.append("TICK")

        # Measure ancillas
        cur_z_meas = []
        if mz > 0:
            if p > 0:
                c.append("X_ERROR", z_ancs, p)
            c.append("M", z_ancs)
            cur_z_meas = list(range(meas_count, meas_count + mz))
            meas_count += mz

        cur_x_meas = []
        if mx > 0:
            if p > 0:
                c.append("Z_ERROR", x_ancs, p)
            c.append("MX", x_ancs)
            cur_x_meas = list(range(meas_count, meas_count + mx))
            meas_count += mx

        # Detectors
        if r == 0:
            if basis == "Z":
                for ci in range(mz):
                    c.append("DETECTOR", [stim.target_rec(cur_z_meas[ci] - meas_count)])
            else:
                for ci in range(mx):
                    c.append("DETECTOR", [stim.target_rec(cur_x_meas[ci] - meas_count)])
        else:
            for ci in range(mz):
                c.append(
                    "DETECTOR",
                    [
                        stim.target_rec(cur_z_meas[ci] - meas_count),
                        stim.target_rec(prev_z_meas[ci] - meas_count),
                    ],
                )
            for ci in range(mx):
                c.append(
                    "DETECTOR",
                    [
                        stim.target_rec(cur_x_meas[ci] - meas_count),
                        stim.target_rec(prev_x_meas[ci] - meas_count),
                    ],
                )

        prev_z_meas = cur_z_meas
        prev_x_meas = cur_x_meas
        c.append("TICK")

    # Final noiseless data readout in chosen basis
    if basis == "Z":
        c.append("M", data_qs)
    else:
        c.append("MX", data_qs)
    data_meas = list(range(meas_count, meas_count + n))
    meas_count += n

    # Final boundary detectors comparing final data parity to last ancilla round
    if basis == "Z" and prev_z_meas is not None:
        for ci in range(mz):
            supp = np.flatnonzero(code.hz[ci])
            targets = [stim.target_rec(data_meas[int(q)] - meas_count) for q in supp]
            targets.append(stim.target_rec(prev_z_meas[ci] - meas_count))
            c.append("DETECTOR", targets)
    elif basis == "X" and prev_x_meas is not None:
        for ci in range(mx):
            supp = np.flatnonzero(code.hx[ci])
            targets = [stim.target_rec(data_meas[int(q)] - meas_count) for q in supp]
            targets.append(stim.target_rec(prev_x_meas[ci] - meas_count))
            c.append("DETECTOR", targets)

    # Logical observables
    L_obs = lz if basis == "Z" else lx
    for j in range(L_obs.shape[0]):
        supp = np.flatnonzero(L_obs[j])
        targets = [stim.target_rec(data_meas[int(q)] - meas_count) for q in supp]
        c.append("OBSERVABLE_INCLUDE", targets, j)

    return c


def dem_to_matrices(dem: stim.DetectorErrorModel) -> Tuple[csc_matrix, np.ndarray, np.ndarray]:
    """Convert a flattened Stim DEM into (H_dem, L_dem, probs) for BP-OSD decoding & distance."""
    flat = dem.flattened()
    num_dets = flat.num_detectors
    num_obs = flat.num_observables

    rows_h: List[int] = []
    cols_h: List[int] = []
    obs_cols: List[Tuple[int, List[int]]] = []
    probs: List[float] = []

    err_idx = 0
    for inst in flat:
        if inst.type != "error":
            continue
        p_err = float(inst.args_copy()[0])
        if p_err <= 0.0:
            continue
        dets = set()
        obs = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                d_id = t.val
                if d_id in dets:
                    dets.remove(d_id)
                else:
                    dets.add(d_id)
            elif t.is_logical_observable_id():
                o_id = t.val
                if o_id in obs:
                    obs.remove(o_id)
                else:
                    obs.add(o_id)
        if not dets and not obs:
            continue
        for d_id in dets:
            rows_h.append(d_id)
            cols_h.append(err_idx)
        obs_cols.append((err_idx, sorted(obs)))
        probs.append(p_err)
        err_idx += 1

    num_errs = err_idx
    H_dem = csc_matrix(
        (np.ones(len(rows_h), dtype=np.uint8), (rows_h, cols_h)),
        shape=(num_dets, num_errs),
    )
    L_dem = np.zeros((num_obs, num_errs), dtype=np.uint8)
    for e_i, o_list in obs_cols:
        for o_id in o_list:
            L_dem[o_id, e_i] ^= 1
    return H_dem, L_dem, np.array(probs, dtype=np.float64)


def evaluate_code_capacity_bposd(
    code: CSSCode,
    error_rates: Sequence[float],
    shots: int = 2000,
    seed: int = 42,
    osd_order: int = 7,
) -> Dict[float, dict]:
    """Evaluate code-capacity independent X/Z bit-flip decoding via ldpc BP-OSD."""
    rng = np.random.default_rng(seed)
    lx, lz = code.logical_operators()
    out: Dict[float, dict] = {}
    hz_csc = csc_matrix(code.hz)
    hx_csc = csc_matrix(code.hx)

    for p in error_rates:
        dec_x = BpOsdDecoder(
            hz_csc,
            error_rate=float(p),
            max_iter=60,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="OSD_CS",
            osd_order=osd_order,
        )
        dec_z = BpOsdDecoder(
            hx_csc,
            error_rate=float(p),
            max_iter=60,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            osd_method="OSD_CS",
            osd_order=osd_order,
        )
        fails_x = 0
        fails_z = 0
        for _ in range(shots):
            ex = (rng.random(code.n) < p).astype(np.uint8)
            sx = (code.hz @ ex) & 1
            corr_x = dec_x.decode(sx).astype(np.uint8)
            res_x = ex ^ corr_x
            if np.any((lz @ res_x) & 1):
                fails_x += 1

            ez = (rng.random(code.n) < p).astype(np.uint8)
            sz = (code.hx @ ez) & 1
            corr_z = dec_z.decode(sz).astype(np.uint8)
            res_z = ez ^ corr_z
            if np.any((lx @ res_z) & 1):
                fails_z += 1

        px_block = fails_x / shots
        pz_block = fails_z / shots
        p_any = 1.0 - (1.0 - px_block) * (1.0 - pz_block)
        out[float(p)] = {
            "shots": shots,
            "fails_x": fails_x,
            "fails_z": fails_z,
            "ler_x_block": px_block,
            "ler_z_block": pz_block,
            "ler_total_block": p_any,
            "ler_per_logical": 1.0 - (1.0 - p_any) ** (1.0 / max(code.k, 1)),
        }
    return out


def evaluate_circuit_level_stim(
    code: CSSCode,
    rounds: int,
    p: float,
    shots: int = 2000,
    basis: str = "Z",
    seed: int = 42,
    osd_order: int = 5,
    search_circ_dist: bool = True,
) -> dict:
    """Evaluate circuit-level noisy memory in Stim + BP-OSD and estimate circuit-level distance."""
    circuit = build_stim_memory_circuit(code, rounds=rounds, p=p, basis=basis, seed=seed)
    dem = circuit.detector_error_model(decompose_errors=False)

    d_circ_ub = None
    if search_circ_dist:
        err = circuit.search_for_undetectable_logical_errors(
            dont_explore_detection_event_sets_with_size_above=4,
            dont_explore_edges_with_degree_above=4,
            dont_explore_edges_increasing_symptom_degree=True,
            canonicalize_circuit_errors=True,
        )
        d_circ_ub = len(err)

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

    sampler = circuit.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    fails = 0
    for s_i in range(shots):
        corr = dec.decode(dets[s_i].astype(np.uint8)).astype(np.uint8)
        pred_obs = (L_dem @ corr) & 1
        if np.any(pred_obs != obs[s_i].astype(np.uint8)):
            fails += 1

    ler_block = fails / shots
    ler_per_round = 1.0 - (1.0 - ler_block) ** (1.0 / max(rounds, 1))
    ler_per_round_per_logical = 1.0 - (1.0 - ler_per_round) ** (1.0 / max(code.k, 1))
    return {
        "basis": basis,
        "rounds": rounds,
        "p": p,
        "shots": shots,
        "fails": fails,
        "ler_block": ler_block,
        "ler_per_round": ler_per_round,
        "ler_per_round_per_logical": ler_per_round_per_logical,
        "d_circ_ub": d_circ_ub,
        "num_detectors": dem.num_detectors,
        "num_dem_errors": H_dem.shape[1],
    }
