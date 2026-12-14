"""Public warehouse projection, order and witness checks."""

from itertools import combinations, permutations
from random import Random

import pytest

from research.llm_rsi.phase3 import pallet as p, pallet_search as ps


def valid(job, push):
    try:
        return job.prefix(push, finish=False)
    except ValueError:
        return None


def all_schedules(task):
    """Tiny exact solver using only the independent walking checker."""
    if not task.length:
        yield ()
    for i in range(len(task.tracks)):
        child = valid(task, [i])
        if child:
            for suffix in all_schedules(child):
                yield (i,)+suffix


def test_all_projections_do_not_suffice():
    job = p.chambers()
    assert set(all_schedules(job)) == set()
    for r in (1, 2, 3):
        for group in combinations(range(4), r):
            words = list(all_schedules(job.project(group)))
            assert len(words) == (1, 2, 4)[r-1]
            for a, b in permutations(range(r), 2):
                assert any(o.index(a) < o.index(b) for o in words)
    assert ps.inspect(job) == (15, 1, 1, 0, 15, 15, 0, 0, 0, 0)
    for r in ("back", "full"):
        assert ps.search([job], 1, r, cap=1)[0][0, 0].tolist() == [0, 0, 0]


def test_implications_on_real_schedules():
    for key in range(60):
        n, h = 6+key%7, 18+key%13
        plan, solution = p.bridge(key, n, h, 5)
        plan.prefix(solution)
        for t in (0, h//2, h-2):
            job = plan.prefix(solution[:t], finish=False)
            physical, peel, solo, back, order, strong, *before = ps.inspect(job)
            triggers = [sum(len(t)-1 for t in job.tracks[:i]) for i in range(n)]
            available = sum(1 << e for i, e in enumerate(triggers) if valid(job, [i]))
            assert physical == available and peel and solo and back
            first = 1 << triggers[solution[t]]
            assert physical & order & strong & first
            done = 0
            for i in solution[t:]:
                e = triggers[i]
                assert not before[e] & ~done
                done |= 1 << e
                triggers[i] += 1
            subset = tuple(range(0, n, 2))
            job.project(subset).prefix([i//2 for i in solution[t:] if i in subset])


def test_solver_matches_exact_including_dead_residuals():
    jobs = []
    rng = Random(13)
    for key in range(120):
        m, _ = p.bridge(731+key, 5, 10, 10)
        for _ in range(5):
            options = [child for i in range(5) if (child := valid(m, [i]))]
            if not options:
                break
            m = rng.choice(options)
        jobs.append(m)
    expected = [next(all_schedules(m), None) is not None for m in jobs]
    assert 0 < sum(expected) < len(jobs)
    for name in ps.RULES:
        results, words = ps.search(jobs, 12, name, cap=1000)
        assert results[:, 0, 0].tolist() == expected
        for i, ok in enumerate(expected):
            if ok:
                jobs[i].prefix(words[i, 0, :jobs[i].length])


def test_edges_waits_and_invalid_schedules():
    job = p.Plan(p.MASK, 0, ((9, 10, 9), (18,)))
    job.prefix((0, 0))
    assert ps.search([job], 9, "full", cap=1)[0][0, 0, 0] == -1
    assert ps.search([job], 9, "full", cap=2)[0][0, 0, 0] == 1
    with pytest.raises(ValueError):
        p.Plan(p.MASK, 0, ((7, 8),))
    with pytest.raises(ValueError):
        p.Plan(p.MASK, 7, ((0, 1),))
    for bad in ((0,), (0, 1), (-1,), (0, 0, 0)):
        with pytest.raises(ValueError):
            job.prefix(bad)
    parked = p.Plan(p.MASK, 0, ((9, 10), (10,)))
    assert ps.search([parked], 9, "full")[0][0, 0, 0] == 0
    with pytest.raises(ValueError):
        parked.prefix((0,))


def test_full_event_mask_and_reproducibility():
    job, solution = p.bridge(452, 16, 64, 2)
    job.prefix(solution)
    result, word = ps.search([job], 9, "pairs", tries=4, cap=512)
    again, replay = ps.search([job], 9, "pairs", tries=4, cap=512)
    assert (word == replay).all() and (again == result).all()
    assert (result[..., 0] != 0).all()
    for i in range(4):
        if result[0, i, 0] == 1:
            job.prefix(word[0, i])
