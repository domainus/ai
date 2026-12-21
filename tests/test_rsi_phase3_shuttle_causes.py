from random import Random

import numpy as np
import pytest

from research.llm_rsi.phase3 import shuttle as sh, shuttle_causes as ca, shuttle_causes_check as check
from research.llm_rsi.phase3 import shuttle_order, shuttle_table
from research.llm_rsi.phase3.shuttle_cover import Cover


def test_only_necessary_decision_occurs_in_a_verified_solution():
    assert check.example() == dict(minimal=[[36, 110], [102, 110]], one=[36, 46, 110],
                                   every=[110], targets=[[36, 46, 102], [46, 110]])


def test_delete_each_assumption_and_replay_cross_word_conflicts():
    rng = np.random.default_rng(9382)
    grid = sh.Grid(7, 7)
    holes = cycles = jumps = 0
    for board in grid.sample(Random(9382), 78, 4)[0]:
        table = shuttle_table.prepare(shuttle_table.compile_task(grid, board), 3)
        job = Cover(shuttle_order.prove(table, 7))
        scores = rng.normal(size=len(job.moves))
        keys = rng.bit_generator.random_raw(8)
        for cap in (1, 78, 156):
            original = job.run(keys, cap, scores)
            result = ca.trace(job, keys, cap, scores, order=np.zeros(156))
            np.testing.assert_array_equal(original.paths, result.paths)
            np.testing.assert_array_equal(original.stats, result.stats)
            s = result.counts
            assert np.all(s[:, :, 6] <= s[:, :, 5])
            assert np.all(s[:, :, 5] <= s[:, :, 4])
            assert np.all(s[:, :, 4] <= s[:, :, 2])
            assert np.all(s[:, :, 6].sum(1) == result.stats[:, 3]+result.stats[:, 6])
        priority = rng.normal(size=(8, 156))
        scores = rng.normal(size=(8, len(job.moves)))
        batch = ca.trace(job, keys, 156, scores, order=priority)
        for i in range(8):
            one = ca.trace(job, [keys[i]], 156, scores[i], record=True, order=priority[i])
            check.check(job, one)
            np.testing.assert_array_equal(one.counts[0], batch.counts[i])
            np.testing.assert_array_equal(one.stats[0], batch.stats[i])
            np.testing.assert_array_equal(one.paths[0], batch.paths[i])
            success, _, _, empty, skipped, _, loops = one.stats[0]
            holes += empty
            cycles += loops
            jumps += skipped
            if success:
                assert grid.verify(board, one.paths[0].tolist())
        with pytest.raises(ValueError):
            ca.trace(job, keys, 78, record=True)
        with pytest.raises(ValueError):
            ca.trace(job, keys, 78, order=np.nan)
    assert holes and cycles and jumps
