"""Synthetic checks. No family table, trained checkpoints or evaluator inputs."""

from itertools import permutations
from math import prod
from pathlib import Path

import numpy as np
import pytest

from research.llm_rsi.censored.certificate import weak
from research.llm_rsi.censored.routing import LIMIT
from research.llm_rsi.permutation import certificate, pilot
from research.llm_rsi.permutation.cover import cover
from research.llm_rsi.permutation.matching import matching
from research.llm_rsi.records import load


def brute(w):
    rows = np.arange(len(w))
    out = np.zeros_like(w, dtype=object)
    for perm in permutations(rows):
        weight = prod(int(n) for n in w[rows, perm])
        out[rows, perm] += weight
    return out


def test_enumeration_zeros_giant_edges_and_permutation():
    rng = np.random.default_rng(204)
    for q in range(1, 9):
        w = rng.integers(5, size=(q, q)) + np.eye(q, dtype=np.int64)
        w = w.astype(object)
        w[0, 0] = (1 << 250)+17
        w[0, -1] *= 1 << 150
        rev = w[::-1, ::-1]
        out = matching(np.stack([w, rev]))
        assert np.array_equal(out[0], brute(w))
        assert np.array_equal(out[1], out[0, ::-1, ::-1])
    w = 1+3*np.eye(8, dtype=int)
    assert matching(w[None])[0, 0].tolist() == [400104]+[58095]*7


def test_reject_impossible_or_noninteger_edges():
    for w in (np.zeros((1, 3, 3), int), np.ones((2, 3, 4), int), -np.ones((1, 4, 4), int),
              np.ones((2, 9, 9), int)):
        with pytest.raises(ValueError):
            matching(w)
    with pytest.raises(TypeError):
        matching(np.ones((2, 4, 4)))


def test_minimal_ticket_repair_at_zero_and_uint64_limit():
    small = np.array(list(weak(8, 8)), dtype=np.int64)
    for step in (1, LIMIT//8):
        rows = small*step
        out = cover(rows)
        assert (out[np.arange(len(out)), rows.argmax(-1)] == out.max(-1)).all()
        assert (out >= 0).all() and (out.sum(1) == 8*step).all()
        assert np.array_equal(out, cover(out))
        assert (np.maximum(0, step-out).sum(1) <= step).all()
        assert (abs(out-rows).sum(1) == 2*np.maximum(0, abs(rows-step).sum(1)//2-step)).all()
    assert np.array_equal(cover(np.full((1, 8), 3, dtype=np.int64)), [[3]*8])


def test_pilot_only_uses_artificial_bijections():
    for arm in ("shield", "cover", "separate"):
        row = pilot.simulate(arm, n=7, seed=907)
        assert row.shape == (6, 8) and (row[:, 5] == 1).all()
        assert np.isfinite(row).all() and row.min() >= 0 and row.max() <= 1


def test_proof_certificate():
    folder = Path(certificate.__file__).resolve().parent
    assert certificate.certificate() == load(folder/"certificate.json")


def test_rounding_can_create_new_modes_and_grid_width_is_bounded():
    a = np.array([[4, 5, 1, 1, 1, 1, 1, 2]], dtype=np.int64)
    assert cover(a).tolist() == [[3, 3, 2, 2, 2, 1, 1, 2]]
    assert (matching(np.ones((1, 3, 3), dtype=bool)) == 2).all()
    with pytest.raises(ValueError, match="ticket bounds"):
        cover(np.array([[(1 << 28)*49]+[0]*7], np.int64))
