"""Chronological support tests. A false diagonal certifies an impossible swap."""
from dataclasses import dataclass
import numpy as np

from . import shuttle_clause as sc, shuttle_table as st, shuttle_jump as sj


@dataclass
class Order:
    source: st.Table
    relation: np.ndarray
    history: np.ndarray
    width: int

    @property
    def keep(self):
        i = np.arange(len(self.relation))
        return np.flatnonzero(self.relation[i, i//64] & (np.uint64(1) << (i%64).astype(np.uint64)))

    @property
    def table(self):
        s = self.source
        ops = s.ops[self.keep]
        view = st.Table(s.task, ops, s.rows, s.work, not len(ops))
        # A token can lose all choices for a step while other steps survive.
        if len(ops) and len(sc.groups(view, self.width)) != 2*s.task.steps:
            view.rejected = True
        return view

    def unpack(self):
        matrix = np.unpackbits(self.relation.view(np.uint8), axis=1, bitorder="little")
        return matrix[:, :len(matrix)].astype(bool)


def prove(tab, width, *, ordered=True, all_ranks=False, limit=128):
    """Use Stay events. At the limit the partial order tests are still sound."""
    m = len(tab.ops)
    if tab.rejected or not 1 <= m <= 4096 or tab.rows is None or not 0 <= limit <= 4096:
        raise ValueError("expected nonempty pair table within capacity")
    clauses = sc.groups(tab, width) if all_ranks else []
    indices = np.array([i for q in clauses for i in q], np.int32)
    bounds = np.cumsum([0, *map(len, clauses)], dtype=np.int32)
    hist = np.zeros((limit+1, 4), np.int64)
    rel = np.empty((m, (m+63)//64), np.uint64)
    t = tab.task
    count = st.native().shuttle_order(len(t.facts), len(t.first), m, int(ordered),
                                      limit, len(clauses), *st.pointers(t.first, t.last, tab.ops,
                                      indices, bounds, hist, rel))
    return Order(tab, rel, hist[:count+1].copy(), width)


class Search:
    def __init__(self, order, width):
        self.table = order.table
        if self.table.rejected:
            raise ValueError("refuted table")
        # Duplicate the future columns in the same order as the packed
        # rank clauses. A swap can discharge both participants' steps.
        self.book = st.pack(len(self.table.ops), sc.groups(self.table, width))
        keep = order.keep.astype(np.int32)
        self.future = np.empty((len(keep), len(self.book)), np.uint64)
        st.native().shuttle_pack(len(self.book), len(keep), order.relation.shape[1],
                                 *st.pointers(self.book, keep, order.relation, self.future))

    def run(self, keys, cap, score=0., jump=True):
        tab = self.table
        t = tab.task
        keys = np.ascontiguousarray(keys, dtype=np.uint64)
        n, m = len(keys), len(tab.ops)
        if keys.ndim != 1 or not 1 <= n <= 256 or not 1 <= cap <= 2**24:
            raise ValueError("walk capacity")
        score = np.ascontiguousarray(np.broadcast_to(score, (n, m)), dtype=np.float64)
        if not np.all(np.isfinite(score)):
            raise ValueError("event score")
        paths = np.full((n, t.steps, 2), -1, np.int32)
        stats = np.zeros((n, 10), np.int64)
        st.native().shuttle_ordered(len(t.facts), t.cells, len(t.first), m, t.steps,
                                    cap, n, len(self.book), int(jump),
                                    *st.pointers(t.facts, t.first, t.last, tab.ops, tab.rows,
                                                 keys, paths, stats, self.book, score, self.future))
        return sj.Walk(stats, paths, None, None)
