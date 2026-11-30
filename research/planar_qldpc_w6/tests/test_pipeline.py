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
