from itertools import permutations
from random import Random

import numpy as np

from research.llm_rsi.phase3 import shuttle as s
from research.llm_rsi.phase3 import shuttle_clause as c
from research.llm_rsi.phase3 import shuttle_order as o
from research.llm_rsi.phase3 import shuttle_table as st


def words(grid, board):
    if board == grid.home:
        yield []
    for move in grid.moves(board):
        for suffix in words(grid, s.swapped(board, move)):
            yield [move, *suffix]


def events(t, word):
    by_input = {(a, b): i for i, (a, b, _, _) in enumerate(t.ops)}
    state = {t.task.facts[f, 1]: f for f in t.task.first}
    for u, v in word:
        e = by_input[state[u], state[v]]
        yield e
        state[v], state[u] = t.ops[e, 2:]


def test_every_small_solution_and_pair_survives():
    g = s.Grid(3, 2)
    total = good = 1
    for board in permutations(g.home):
        if board == g.home:
            continue
        all_words = list(words(g, board))
        good += bool(all_words)
        total += len(all_words)
        t = st.prepare(st.compile_task(g, board), 3)
        if t.rejected:
            assert not all_words
            continue
        weak = o.prove(t, 3)
        strong = o.prove(t, 3, all_ranks=True)
        rel = strong.unpack()
        assert np.all(~rel | weak.unpack())
        for w in all_words:
            ids = list(events(t, w))
            assert all(rel[i, j] for n, i in enumerate(ids) for j in ids[n:])
        if strong.table.rejected:
            assert not all_words
        else:
            result = o.Search(strong, 3).run([1], 10000)
            assert result.stats[0, 0] == (1 if all_words else -1)
            if all_words:
                assert g.verify(board, result.paths[0])
    assert (good, total) == (376, 7124)


def naive(tab, initial, width, ranks):
    """Check every possible ordering of each support triple explicitly."""
    ops = tab.ops.tolist()
    r = initial.copy()
    precede = []
    for a, b, c_, d in ops:
        pre = [[j for j, v in enumerate(ops) if f in v[2:]]
               for f in (a, b) if f not in tab.task.first]
        post = [[j for j, v in enumerate(ops) if f in v[:2]]
                for f in (c_, d) if f not in tab.task.last]
        precede.append([(q, -1) for q in pre] + [(q, 1) for q in post])
    always = [(q, 0) for q in c.groups(tab, width)] if ranks else []

    def support(i, j, pivot, q, sign):
        for g in q:
            for seq in ((g, i, j), (i, g, j), (i, j, g)):
                if sign == -1 and seq.index(g) > seq.index(pivot):
                    continue
                if sign == 1 and seq.index(g) < seq.index(pivot):
                    continue
                if all(r[a, b] for a, b in zip(seq, seq[1:])):
                    if r[seq[0], seq[2]]:
                        return True
        return False

    while True:
        old = r.sum()
        for i, j in zip(*np.nonzero(r)):
            for k in {i, j}:
                if not r[k, k] or not all(support(i, j, k, q, sign)
                                           for q, sign in precede[k]+always):
                    r[i, j] = False
                    break
        if r.sum() == old:
            return r


def test_triangle_is_stronger_than_pairs():
    g = s.Grid(4, 4)
    board = (9, 15, 7, 14, 13, 12, 2, 10, 0, 4, 1, 5, 6, 11, 3, 8)
    t = st.prepare(st.compile_task(g, board), 3)
    assert len(t.ops) == 104
    weak = o.prove(t, 4, ordered=False)
    assert len(weak.keep) == t.task.steps == 24
    u = weak.table.ops
    assert all(len(q) == 1 for q in c.groups(weak.table, 4))
    flow = np.zeros(len(t.task.facts), int)
    np.add.at(flow, u[:, :2], 1)
    np.add.at(flow, u[:, 2:], -1)
    flow[t.task.first] -= 1
    flow[t.task.last] += 1
    assert not flow.any()
    assert all(set(u[i, 2:]) & set(u[j, :2]) for i, j in [(6, 17), (17, 15), (15, 6)])
    assert o.prove(t, 4, ordered=False, all_ranks=True).keep.tolist() == weak.keep.tolist()
    assert o.prove(t, 4).table.rejected


def test_packed_matches_triple_enumeration_and_long_words():
    g = s.Grid(4, 2)
    for board in g.sample(Random(54), 9, 8)[0]:
        tab = st.prepare(st.compile_task(g, board), 3)
        initial = o.prove(tab, 4, limit=0).unpack()
        for ranks in (False, True):
            exact = naive(tab, initial, 4, ranks)
            assert np.array_equal(exact, o.prove(tab, 4, all_ranks=ranks).unpack())
    g = s.Grid(7, 7)
    for board in g.sample(Random(143), 77, 6)[0]:
        tab = st.prepare(st.compile_task(g, board), 3)
        proof = o.prove(tab, 7)
        assert len(proof.keep) > 64
        assert np.all(proof.history[-1, :2] == proof.history[-2, :2])
        job = o.Search(proof, 7)
        mask = np.unpackbits(job.future.view(np.uint8), axis=1, bitorder="little")
        matrix, keep = proof.unpack(), proof.keep
        for j, idx in enumerate(job.book.ravel()):
            if idx != np.iinfo(np.int32).min:
                i = idx if idx >= 0 else ~idx
                assert np.array_equal(mask[:, j], matrix[keep, keep[i]])
        run = job.run(np.arange(8), 154)
        assert min(run.stats[:, 0]) >= 0
        assert all(g.verify(board, path) for path in run.paths[run.stats[:, 0] == 1])


def test_missing_token_is_a_refutation_even_when_events_survive():
    grid = s.Grid(4, 2)
    board = (7, 6, 4, 5, 1, 2, 3, 0)
    assert not list(words(grid, board))
    tab = st.prepare(st.compile_task(grid, board), 3)
    assert len(tab.ops) == 66
    proof = o.prove(tab, 4)
    assert len(proof.keep) == 16
    assert proof.table.rejected
