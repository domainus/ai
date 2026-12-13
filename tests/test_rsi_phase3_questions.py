import json
from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import influence, orientation, questions as q, shuffle
from research.llm_rsi.phase3.domain import HERE
from research.llm_rsi.phase3.editor import START
from research.llm_rsi.phase3.recount_lessons import recount


def direct(program, case):
    collisions, stuck, _, a, b = case

    def single(m):
        gates = dict(A=True, S=stuck, P=not stuck, M=m[1] <= 0, G=m[1] > 0,
                     H=m[2] >= 2, L=collisions <= 3, C=m[5] <= 2)
        return 8*m[1]+sum(int(t[:2])*m["OGBFDAVTRWNX".index(t[2])]
                         for t in program[6:] if gates[t[3]])

    return single(a)-single(b)


def test_questions_match_direct_repair_including_shared_features():
    rng = Random(2026)
    for _ in range(300):
        program = START[:6]+tuple(f"{rng.randint(-9,9):+d}{rng.choice(q.FEATURES)}"
                                  f"{rng.choice(q.GATES)}" for _ in range(6))
        case = q.question(rng)
        assert direct(program, case) == q.row(case) @ q.coefficients(program)
        x, y, z, a, b = case
        assert np.array_equal(q.row((x, y, z, b, a)), -q.row(case))


def bank(n):
    rng = np.random.default_rng(455)
    x = rng.integers(-1, 2, (5, n, 6, 7, 12))
    c = rng.integers(-216, 361, (n, 6, 7))
    h = rng.integers(0, 37, (n, 6, 7))
    return x, c, h


def test_no_zero_shot_decisions_and_no_hidden_positive_direction():
    x, c, hits = bank(3)
    sums = q.lessons(x, c).sum(2)
    assert not q.predict(0*sums, x).any()
    assert np.array_equal(q.lessons(x, -c), -q.lessons(x, c))
    assert np.array_equal(q.lessons(x, c+hits[:, :, :1]), q.lessons(x, c))
    changed = x.copy()
    changed[..., ::2] *= -1
    assert np.array_equal(q.predict(sums, x), q.predict(q.lessons(changed, c).sum(2), changed))


def test_cross_predictions_exclude_own_targets_in_every_fold():
    for blocks in (1, 2, 5):
        x, c, h = bank(blocks)
        reference = []
        for features in x:
            score = 0
            for a in range(blocks):
                for b in range(blocks):
                    if a == b and blocks > 1:
                        continue
                    for i, targets in enumerate(h[b]):
                        w = np.zeros(q.WIDTH, int)
                        for j, labels in enumerate(c[a]):
                            if a != b or i != j:
                                w += (7*labels-sum(labels)) @ features[a, j]
                        score += targets[(features[b, i] @ w).argmax()]
            reference.append(score)
        assert q.reward(x, c, h).tolist() == reference


def test_recipes_have_constant_width_and_mutate_only_three_slots():
    base = q.initial(63)
    rng = Random(11)
    for _ in range(16):
        a = q.propose(base, rng, True)
        assert len(a) == q.WIDTH == len(q.propose(base, rng, False))
        assert sum(x != y for x, y in zip(a, base)) == 3
    assert q.initial(63) == base


def test_exact_preference_rays_and_score_perturbation_threshold():
    u = np.array([3, -1, -2])
    assert influence.same(u, u*7) and not influence.same(u, -u)
    assert influence.same(0*u, 0*u) and not influence.same(u, 0*u)
    assert not influence.same(u, np.roll(u, 1))
    assert influence.margin(np.zeros((7, 3), int), u) == (0, None)
    x, y, _ = bank(2)
    for context, menus in zip(x[:, 0], x[:, 1]):
        for menu in menus:
            matrix = influence.jacobian(context, menu)
            assert not matrix.reshape(7, 6, 7).sum(-1).any()
            assert np.array_equal(matrix @ y[0].ravel(), menu @ q.lessons(
                context[None, None], y[:1])[0, 0].sum(0))
            top, (m, n) = influence.margin(matrix, y[0])
            directions = matrix[top]-matrix
            d = np.abs(directions).sum(1)
            before = directions @ y[0].ravel()
            assert np.all(n*before >= d*m)
            j = np.flatnonzero((d > 0) & (n*before == d*m))[0]
            # Exact integer witness at the boundary, scaling the entire vector by n.
            moved = n*y[0].ravel()-m*np.sign(directions[j])
            assert (matrix @ moved)[top] == (matrix @ moved)[j] == (matrix @ moved).max()


def test_label_reassignment_reproduces_first_and_last_permutations():
    x, y, hits = bank(3)
    result = shuffle.reassigned(x[0], y, x[1], hits)
    assert result.shape == (5040,)
    narrow = shuffle.reassigned(x[0], y, x[1], hits, by_width=True)
    assert narrow.shape == (8,) and narrow[0] == result[0]
    for pos, perm in [(0, np.arange(7)), (-1, np.arange(7)[::-1])]:
        total = 0
        for support, target in zip(x[0], y):
            w = sum((7*a[perm]-a.sum()) @ b for a, b in zip(target, support))
            for query, values in zip(x[1], hits):
                total += sum(v[(row @ w).argmax()] for row, v in zip(query, values))
        assert result[pos] == total


@pytest.mark.parametrize("key", [5601, 5602])
def test_public_double_reset(key):
    record = json.loads((HERE/f"lessons-{key}.json").read_bytes())
    result = recount(record)
    totals = shuffle.analyze(record)
    first = next(iter(record["result"]["changed"]), 0)
    assert result["gain"] == totals[-1]["real"]-totals[first]["real"]
    for g in (first, 6):
        row = orientation.evaluate(record, g)
        assert row["frozen"]["total"] % 3 == row["start"]["total"] % 3 == 0
        if row["nonnegative"] == 3:
            assert row["frozen"] == row["one_bit"]
