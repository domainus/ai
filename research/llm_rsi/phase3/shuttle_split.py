"""Partition tight paths by the order of two steps. Retain both branches."""
from dataclasses import replace
import numpy as np

from . import shuttle_table as st


def distances(t, width):
    token, site = t.facts.T
    return abs(site % width - token % width), abs(site // width - token // width)


class Pivots:
    def __init__(self, table, width):
        t = table.task
        x, y = distances(t, width)
        tokens = t.facts[:, 0]
        self.base = table
        end = t.last
        count = x[end] * y[end]
        j = np.repeat(end, count)
        offset = np.arange(len(j)) - np.repeat(count.cumsum()-count, count)
        p, q = offset // y[j] + 1, offset % y[j] + 1
        who = tokens[j]
        side = (x >= p[:, None]).astype(np.int8) - (y >= q[:, None])
        side *= tokens == who[:, None]
        a, b, c, d = table.ops.T
        signs = side[:, a] + side[:, b] + side[:, c] + side[:, d]
        ok = (signs.min(1) < 0) & (signs.max(1) > 0) if len(a) else np.zeros(len(j), bool)
        self.menu = np.column_stack((who, p, q))[ok]
        self.signs = signs[ok]

    def probe(self, idx, width=3):
        table = self.base
        signs = self.signs[idx]
        children = [st.prepare(replace(table.task, events=table.ops[keep]), width)
                    for keep in (signs <= 0, signs >= 0)]
        return merge(table, children)


def merge(base, children):
    work = np.sum([c.work for c in children], 0)
    survivors = [c for c in children if not c.rejected]
    if not survivors:
        return st.Table(base.task, base.ops[:0], None, work, True)
    if len(survivors) == 1:
        out = survivors[0]
        ops, rows = out.ops, out.rows
    else:
        def ids(ops):
            return ops[:, 0] * len(base.task.facts) + ops[:, 1]
        union = np.concatenate([ids(c.ops) for c in survivors])
        ops = base.ops[np.isin(ids(base.ops), union)]
        rows = np.bitwise_or.reduce([c.rows for c in survivors])
    return st.Table(base.task, ops, rows & base.rows, work, False)
