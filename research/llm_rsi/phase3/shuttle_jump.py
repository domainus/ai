"""Run the same cut search with event priorities and conflict resolution."""
from dataclasses import dataclass

import numpy as np

from . import shuttle_table as st, shuttle_clause as c


@dataclass
class Walk:
    stats: np.ndarray
    paths: np.ndarray
    trace: np.ndarray | None
    leaf: np.ndarray | None


class Guide:
    def __init__(self, table, side, mode="rank"):
        if table.rejected or table.rows is None or not len(table.ops):
            raise ValueError("need a live pair table")
        self.table = table
        self.book = st.pack(len(table.ops), c.clauses(table, side, mode))

    def run(self, keys, cap, score=0., *, joint=True, jump=True, record=False):
        keys = np.ascontiguousarray(keys, dtype=np.uint64)
        tab = self.table
        t = tab.task
        n, m = len(keys), len(tab.ops)
        if keys.ndim != 1 or not 1 <= n <= 256 or not 1 <= cap <= 2**24:
            raise ValueError("walk capacity")
        if n*m > 8_000_000:
            raise ValueError("event capacity")
        score = np.ascontiguousarray(np.broadcast_to(score, (n, m)), dtype=np.float64)
        if not np.all(np.isfinite(score)):
            raise ValueError("event score")
        paths = np.full((n, t.steps, 2), -1, np.int32)
        stats = np.zeros((n, 10), np.int64)
        trace = np.zeros((n, m, 7), np.int32) if record else None
        leaf = np.zeros((n, t.steps), np.int32) if record else None
        st.native().shuttle_guided(len(t.facts), t.cells, len(t.first), m, t.steps,
                                  cap, n, len(self.book), int(joint), int(jump),
                                  *st.pointers(t.facts, t.first, t.last, tab.ops, tab.rows,
                                               keys, paths, stats, self.book, score, trace, leaf))
        return Walk(stats, paths, trace, leaf)
