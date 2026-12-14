from itertools import permutations

import numpy as np
import pytest

from research.llm_rsi.phase3 import dock, gap, gap_law as law, warehouse


def test_sharp_width_and_actual_robot():
    for m in (1, 2):
        hall = law.Hall((0,)*m)
        job = hall.pack()
        assert law.width_test(m) == 2*m
        bad = tuple(range(m))+(m,)+tuple(range(m))
        literals = [((m, 1), (i, 1)) for i in range(m)]+[((i, 2), (m, 1)) for i in range(m)]
        assert law.order(bad).isdisjoint(literals)
        for word in set(permutations(bad)):
            accepted = hall.reaches(word) == len(bad)
            if accepted:
                job.prefix(word)
                assert not law.order(word).isdisjoint(literals)
            else:
                with pytest.raises(ValueError):
                    job.prefix(word)
    assert law.width_test(12) == 24


def test_exponential_separation():
    assert law.size_test((1, 1, 1, 1)) == 16
    assert law.size_test((2, 3)) == 12
    for i in range(3):
        hall = law.Hall((2, 0))
        with pytest.raises(ValueError):
            hall.pack().prefix(law.separate((2,), (i,)))
        for j in range(i):
            hall.pack().prefix(law.separate((2,), (i,), (j,)))


def test_failed_trace_projection():
    raw, sol, _ = warehouse.generate(9871, 32, 16, 42, 3)
    jobs = warehouse.unpack(raw)
    base = dock.run(raw, 229, gap.AIR)
    for strong in (False, True):
        cuts = gap.diagnose(raw, 229, strong=strong)
        assert cuts.failed.any() and (~cuts.failed).any()
        np.testing.assert_array_equal(base.words[:, 0], cuts.words)
        for i in np.flatnonzero(cuts.failed):
            pos = gap.times(jobs[i], sol[i])
            row = cuts.info[i]
            edits = gap.clauses(row)
            assert any(pos[a] < pos[b] for a, b in edits)
            assert 1 <= len(edits) <= 2*(int(row[5]).bit_count()-1)
            for j, (a, b) in enumerate(edits):
                length = cuts.scores[i, j]
                word = cuts.edits[i, j, :length]
                jobs[i].prefix(word, finish=bool(cuts.wins[i, j]))
                times = gap.times(jobs[i], word)
                assert times[b] == 64 or times[a] < times[b]
    malformed = raw.copy()
    malformed[0, 3:5] = [0, 1]
    malformed[0, 2] = 2
    with pytest.raises(ArithmeticError):
        gap.diagnose(malformed, 229, probe=False)
