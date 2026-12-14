"""Verify chronological support and acyclic cover against all 4 by 2 boards."""
from collections import Counter
from itertools import permutations

import numpy as np

from . import shuttle as sh, shuttle_order as so, shuttle_table as st
from .shuttle_cover import Cover


def truth(g, board, memo):
    """All feasible ordered pairs, named by physical edge and destinations."""
    if board in memo:
        return memo[board]
    pairs = set()
    count = 0
    for u, v in g.moves(board):
        child = sh.swapped(board, (u, v))
        ways, later = truth(g, child, memo)
        if ways:
            first = (u, v, board[u], board[v])
            count += ways
            pairs.update(later)
            pairs.add((first, first))
            pairs.update((first, a) for a, b in later if a == b)
    memo[board] = count, pairs
    return count, pairs


def check(g, board, ways, pairs, stats):
    tab = st.prepare(st.compile_task(g, board), 3)
    if tab.rejected:
        stats["stay"] += 1
        assert not ways
        return
    proof = so.prove(tab, g.width)
    full = so.prove(tab, g.width, all_ranks=True)
    rel = full.unpack()
    assert not np.any(rel & ~proof.unpack())
    assert full.table.rejected or not proof.table.rejected
    if ways:
        assert not full.table.rejected
        lut = {}
        for i, ((a, u), (b, v)) in enumerate(tab.task.facts[tab.ops[:, :2]].tolist()):
            lut[u, v, board[a], board[b]] = i
        assert all(rel[lut[i], lut[j]] for i, j in pairs)
    if proof.table.rejected:
        stats["links"] += 1
        stats["partial"] += int(bool(len(proof.keep)))
        return
    stats["open_dead"] += int(not ways)
    job = Cover(proof)
    for axis in (False, True):
        result = job.run([9374], 100_000, axis=axis)
        status, work, _, _, skip, _, cycles = result.stats[0].tolist()
        assert status == (1 if ways else -1)
        if status == 1:
            assert g.verify(board, result.paths[0].tolist())
        stats["solves"] += 1
        stats["max_work"] = max(work, stats["max_work"])
        stats["cycles"] += cycles
        stats["skips"] += skip


def census(w=4):
    if not __debug__:
        raise RuntimeError("assertions required")
    g = sh.Grid(w, 2)
    memo = {g.home: (1, set())}
    stats = Counter()
    for board in permutations(g.home):
        ways, pairs = truth(g, board, memo)
        stats["total"] += 1
        stats["feasible"] += int(bool(ways))
        stats["words"] += ways
        stats["pairs"] += len(pairs)
        if board != g.home:
            check(g, board, ways, pairs, stats)
    return dict(stats)


if __name__ == "__main__":
    print(census())
