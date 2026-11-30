"""Unit and regression tests for the planar weight-6 qLDPC research pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.css_code import build_bb_torus_code, build_tile_code, gf2_rank
from src.distance import (
    exact_distance_cryptominisat,
    exact_distance_highs,
    verify_exact_min_distance_pysat,
)
from src.interleaved_scheduler import (
    build_interleaved_stim_circuit,
    find_min_depth_interleaved_schedule,
)


def test_stage2_bb_72_exact_triple_oracle():
    code = build_bb_torus_code(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])
    assert (code.n, code.k, code.max_check_weight) == (72, 12, 6)
    r1 = exact_distance_cryptominisat(code, threads=4, extra_clauses=[[1, 37]])
    r2 = verify_exact_min_distance_pysat(code, 6)
    r3 = exact_distance_highs(code, threads=4)
    assert r1.d == 6 and r2.proven_exact and r3.d == 6 and r3.proven_exact


def test_stage2_liang_88_6_6_exact_triple_oracle():
    code = build_tile_code(3, 3, 4, 6, [(0, 0), (1, 2), (2, 2)], [(1, 0), (0, 1), (0, 2)], prune=True)
    assert (code.n, code.k, code.max_check_weight) == (88, 6, 6)
    assert code.max_bounding_box() == (3, 3)
    r1 = exact_distance_cryptominisat(code, threads=4)
    r2 = verify_exact_min_distance_pysat(code, 6)
    r3 = exact_distance_highs(code, threads=4)
    assert r1.d == 6 and r2.proven_exact and r3.d == 6 and r3.proven_exact


def test_fam1_3x4_k12_n120_d6_exact():
    code = build_tile_code(3, 4, 4, 7, [(0, 0), (1, 1), (2, 3)], [(0, 3), (1, 1), (2, 0)], prune=True)
    assert (code.n, code.k, code.max_check_weight) == (120, 12, 6)
    assert code.max_bounding_box() == (3, 4)
    r1 = exact_distance_cryptominisat(code, threads=4)
    r2 = verify_exact_min_distance_pysat(code, 6)
    assert r1.d == 6 and r1.dx == 6 and r1.dz == 6 and r2.proven_exact


def test_orthogonal_sweep_interleaved_sat_scheduler():
    """Verify orthogonal-sweep (xy/yx) SAT interleaving achieves depth <= 8 (< 12 seq)
    with exact Stim Z/X DEM determinism on Liang [[88,6,6]] and Fam1 [[120,12,6]]."""
    for code, max_dep in [
        (build_tile_code(3, 3, 4, 6, [(0, 0), (1, 2), (2, 2)], [(1, 0), (0, 1), (0, 2)], prune=True), 7),
        (build_tile_code(3, 4, 4, 7, [(0, 0), (1, 1), (2, 3)], [(0, 3), (1, 1), (2, 0)], prune=True), 8),
    ]:
        depth, layers = find_min_depth_interleaved_schedule(
            code.hx, code.hz, max_depth=10, qubit_coords=code.qubit_coords, z_order="xy", x_order="yx"
        )
        assert depth <= max_dep
        for basis in ("Z", "X"):
            circ = build_interleaved_stim_circuit(code, layers, rounds=4, p=0.002, basis=basis)
            dem = circ.detector_error_model(decompose_errors=False)
            assert dem.num_detectors > 0 and dem.num_observables == code.k
            # Noiseless circuit must have zero non-deterministic detectors/observables
            noiseless = build_interleaved_stim_circuit(code, layers, rounds=4, p=0.0, basis=basis)
            dets, obs = noiseless.compile_detector_sampler(seed=0).sample(shots=16, separate_observables=True)
            assert not dets.any() and not obs.any()
