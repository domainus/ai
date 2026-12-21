"""Reconstruct proof circuits from a rank trace and remove choices literally."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np


def cycle(ranks, following, path):
    """Find the first cycle containing the last member. The earlier prefix is acyclic."""
    take = {k: i for i, e in enumerate(path) for k in ranks[e]}
    last = len(path)-1

    def find(i):
        for k in ranks[path[i]]:
            j = take.get(following[k])
            if j == last:
                return [i]
            if j is not None:
                trail = find(j)
                if trail:
                    return [i, *trail]

    return find(last)


@dataclass
class Leaf:
    path: tuple
    # A voluntary choice has no rule. Otherwise all clauses must be met.
    # The final entry is the rule for contradiction.
    rules: tuple

    @property
    def sources(self):
        return {d for d, rule in enumerate(self.rules) if rule is None}

    def fires(self, keep):
        true = set()
        for d, rule in enumerate(self.rules):
            if (d in keep if rule is None else all(true.intersection(q) for q in rule)):
                true.add(d)
        return len(self.path) in true

    def first(self):
        direct = {q[0] for q in self.rules[-1]}
        proof = direct.copy()
        for i in reversed(range(len(self.path))):
            if i in proof and self.rules[i] is not None:
                proof.remove(i)
                proof.update(q[0] for q in self.rules[i])
        return direct, proof

    def necessary(self):
        choices = self.sources
        return {d for d in choices if not self.fires(choices-{d})}


def leaves(job, log):
    ranks = job.rank.reshape(-1, 2).tolist()
    following = job.next.tolist()
    groups = [[] for _ in following]
    for e, pair in enumerate(ranks):
        for k in pair:
            groups[k].append(e)
    ok = np.unpackbits(job.rows.view(np.uint8), axis=1, bitorder="little")
    path, rules = [], []
    for d, slot, entry in log.tolist():
        assert 0 <= d <= len(path) and 0 <= slot < len(groups)
        del path[d:], rules[d:]
        assert all(slot not in ranks[x] for x in path)
        blocked = {f: tuple(i for i, x in enumerate(path) if not ok[x, f])
                   for f in groups[slot]}
        if entry == -1:
            assert all(blocked.values())
            yield Leaf(tuple(path), (*rules, tuple(blocked.values())))
            continue
        e = entry if entry >= 0 else -2-entry
        assert not blocked.pop(e)
        path.append(e)
        rules.append(tuple(blocked.values()) if all(blocked.values()) else None)
        if entry < 0:
            loop = cycle(ranks, following, path)
            assert loop
            yield Leaf(tuple(path), (*rules, tuple((i,) for i in loop)))


def check(job, evidence, witness=None):
    if not __debug__:
        raise RuntimeError("enable assertions")
    assert len(evidence.stats) == 1
    counts = np.zeros_like(evidence.counts[0, :, 2:])
    n = 0
    for leaf in leaves(job, evidence.log):
        n += 1
        direct, first = leaf.first()
        necessary = leaf.necessary()
        assert necessary <= first <= leaf.sources and leaf.fires(first)
        if witness is not None:
            assert not leaf.fires({i for i, e in enumerate(leaf.path) if e in witness})
        last = {max(leaf.sources)} if leaf.sources else set()
        assert last <= necessary
        for k, explanation in enumerate((leaf.sources, direct, first, necessary, last)):
            for i in explanation:
                counts[leaf.path[i], k] += 1
    stats = evidence.stats[0]
    assert n == stats[3]+stats[6]
    np.testing.assert_array_equal(counts, evidence.counts[0, :, 2:])
    assert len(evidence.log) == stats[1]+stats[3]
    assert evidence.counts[0, :, :2].sum() == stats[1]


def example():
    """One leaf, two minimal explanations and two real targets needing opposite edits."""
    from . import shuttle, shuttle_causes, shuttle_cover, shuttle_order, shuttle_table

    grid = shuttle.Grid(4, 4)
    board = (1, 7, 4, 14, 9, 10, 3, 13, 15, 12, 0, 6, 5, 2, 11, 8)
    table = shuttle_table.prepare(shuttle_table.compile_task(grid, board), 3)
    job = shuttle_cover.Cover(shuttle_order.prove(table, 4))
    # Replay the prefix of tape 51 explicitly, independent of the library shuffle.
    agenda = [0, 11, 12, 32, 44, 45, 33, 25, 10, 41, 42, 40, 36, 38]
    prefix = [1, 55, 61, 36, 78, 75, 96, 70, 44, 102, 113, 46, 110]
    order = np.zeros(len(job.next))
    order[agenda] = np.arange(14, 0, -1)
    score = np.zeros(len(job.moves))
    score[prefix] = 100*np.arange(13, 0, -1)
    trace = shuttle_causes.trace(job, [51], 13, score, record=True, order=order)
    assert trace.log[:, 1].tolist() == agenda and trace.log[:, 2].tolist() == [*prefix, -1]
    leaf, = leaves(job, trace.log)
    small = []
    for k in range(len(leaf.sources)+1):
        for group in combinations(sorted(leaf.sources), k):
            if leaf.fires(set(group)) and not any(p.issubset(group) for p in small):
                small.append(set(group))

    def events(group):
        return sorted(leaf.path[i] for i in group)

    # Each identifier specifies two sites and their occupants' destinations.
    key = {}
    for i, ((a, u), (b, v)) in enumerate(job.table.task.facts[job.table.ops[:, :2]].tolist()):
        key[u, v, board[a], board[b]] = i
    assert len(key) == len(job.moves)
    allowed = {36, 46, 102, 110}
    targets = []
    for text in (
        "1-2 0-1 2-3 6-7 3-7 6-10 8-9 8-12 4-8 9-13 5-9 5-6 2-6 4-5 0-4 10-14 "
        "10-11 6-10 13-14 14-15 10-14 9-10 8-9",
        "1-2 0-1 6-7 3-7 6-10 5-6 4-5 0-4 7-11 8-9 8-12 10-14 11-15 10-11 9-10 "
        "8-9 5-9 13-14 10-14 6-10 2-6 6-7 14-15",
    ):
        word = [tuple(map(int, move.split("-"))) for move in text.split()]
        assert grid.verify(board, word)
        state, witness = board, set()
        for u, v in word:
            witness.add(key[u, v, state[u], state[v]])
            state = shuttle.swapped(state, (u, v))
        assert len(witness) == 23
        check(job, trace, witness)
        targets.append(sorted(witness & allowed))
    return dict(minimal=list(map(events, small)), one=events(leaf.first()[1]),
                every=events(leaf.necessary()), targets=targets)


if __name__ == "__main__":
    print(example())
