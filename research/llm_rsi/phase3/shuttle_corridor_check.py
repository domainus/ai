"""Exact ordered-pair census for the new path test, all 4 by 2 boards."""
from collections import Counter
from itertools import permutations

from . import shuttle as sh, shuttle_table as st, shuttle_order as so
from .shuttle_cover_check import truth
from .shuttle_corridor import refine


def check():
    if not __debug__:
        raise RuntimeError("enable assertions")
    grid = sh.Grid(4, 2)
    memo = {grid.home: (1, set())}
    stats = Counter()
    misses = []
    for board in permutations(grid.home):
        ways, pairs = truth(grid, board, memo)
        stats["boards"] += 1
        stats["feasible"] += bool(ways)
        stats["words"] += ways
        stats["literal_pairs"] += len(pairs)
        if board == grid.home:
            continue
        tab = st.prepare(st.compile_task(grid, board), 3)
        if tab.rejected:
            assert not ways
            continue
        links = so.prove(tab, 4)
        if links.table.rejected:
            assert not ways
            continue
        proof, trace = refine(links)
        assert trace[-1, 3] == 0
        matrix = proof.unpack()
        full = so.prove(tab, 4, all_ranks=True).unpack()
        assert not (matrix & ~full).any()
        lost = int((full & ~matrix).sum())
        stats["stricter"] += bool(lost)
        stats["removed"] += lost
        index = {(u, v, board[a], board[b]): i for i, ((a, u), (b, v))
                 in enumerate(tab.task.facts[tab.ops[:, :2]].tolist())}
        assert len(index) == len(tab.ops)
        assert all(matrix[index[i], index[j]] for i, j in pairs)
        stats["unsupported"] += int(matrix.sum())-len(pairs)
        if matrix.sum() > len(pairs):
            extra = matrix.copy()
            for i, j in pairs:
                extra[index[i], index[j]] = False
            misses.append([list(board), list(zip(*[x.tolist() for x in extra.nonzero()]))])
        assert not ways or not proof.table.rejected
        stats["missed_boards"] += int(not ways and not proof.table.rejected)
    return dict(stats, examples=misses)


if __name__ == "__main__":
    print(check())
