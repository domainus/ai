"""Two separate continuations from each witness contest, coupled by tape."""
import ctypes as ct
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from . import shuttle_order as so, shuttle_table as st, shuttle_trial as tr
from . import shuttle_school as school
from .shuttle_cover import Cover
from .shuttle_net import Graph
from .domain import HERE, seed


@cache
def native():
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder)/"forks.so"
        subprocess.run(["c++", "-std=c++17", "-shared", "-O3", "-fPIC",
                        str(HERE/"shuttle_forks.cpp"), "-o", str(lib)], check=True)
        dll = ct.CDLL(str(lib))
    dll.questions.argtypes = [ct.c_int]*2+[ct.c_void_p]*9
    dll.questions.restype = ct.c_int
    return dll


@dataclass
class Task:
    board: tuple
    agent: Cover
    graph: Graph
    keys: np.ndarray

    def mark(self, grid, word):
        if not grid.verify(self.board, word):
            raise ArithmeticError("invalid practice witness")
        j = self.agent
        t = j.table.task
        ids = {tuple(pair): i for i, pair in enumerate(j.table.ops[:, :2])}
        at = {t.facts[u, 1]: u for u in t.first}
        known = np.full(2*t.steps, -1, dtype=np.int32)
        for u, v in word:
            a, b = at[u], at[v]
            rev = (a, b) not in ids
            e = ids[(b, a) if rev else (a, b)]
            c, d = j.table.ops[e, 2:]
            at[v], at[u] = (d, c) if rev else (c, d)
            known[j.rank[2*e:2*e+2]] = e
        if np.any(known < 0):
            raise ArithmeticError("incomplete rank cover")
        return known

    def questions(self, grid, known, key):
        j = self.agent
        h = j.table.task.steps
        if known.shape != (2*h,) or known.dtype != np.int32:
            raise ValueError("wrong ranks")
        known = np.ascontiguousarray(known)
        if np.any((known < 0) | (known >= len(j.moves))) or np.any(
                ~(j.rank.reshape(-1, 2)[known] == np.arange(2*h)[:, None]).any(1)):
            raise ValueError("unrelated reference")
        if np.any(known[j.rank.reshape(-1, 2)[known]] != known[:, None]):
            raise ValueError("inconsistent reference")
        keys = np.random.default_rng(key).bit_generator.random_raw(h+1)
        stats = np.zeros((h, 2, 7), np.int64)
        items = np.empty((h, 3), np.int32)
        out = np.zeros((h, 2, h), np.int32)
        path = np.empty(h, np.int32)
        d = native().questions(h, len(j.moves), *st.pointers(
            j.rank, j.next, j.rows, keys, known, stats, items, out, path))
        if not 0 <= d <= h:
            raise ArithmeticError("bad reference path")
        stats, items, out = stats[:d], items[:d], out[:d]
        a = stats[:, :, 0]
        cap = 2*(h-items[:, :1])
        if (np.any(a[:, 0] < 0) or np.any(abs(a) > 1) or np.any(stats[:, :, 1] > cap)
                or np.any((a == 0) & (stats[:, :, 1] != cap))):
            raise ArithmeticError("unsound proof or cap violation")
        wins = out[a == 1]
        # A successful continuation must keep the tested branch and the
        # complete route must replay independently on the literal grid.
        if np.any(~(wins == items[:, 1:][a == 1, None]).any(1)):
            raise ArithmeticError("branch discarded")
        for events, pos in zip(wins, np.repeat(items[:, 0], (a == 1).sum(1)), strict=True):
            if not set(path[:pos]).issubset(events) or not grid.verify(self.board, j.moves[events].tolist()):
                raise ArithmeticError("bad branch witness")
        return items, stats, wins, path


def tasks(key, w, h, count):
    grid, boards, keys, draws = tr.sample(key, w, h, count)
    jobs = []
    for s, k in zip(boards, keys, strict=True):
        j = Cover(so.prove(st.prepare(st.compile_task(grid, s), 3), w))
        graph, _ = Graph.build(s, j.table, w)
        jobs.append(Task(s, j, graph, k))
    return grid, jobs, draws


def schoolbook(key, w, h, count, repeats=1):
    tick = perf_counter()
    grid, jobs, draws = tasks(key, w, h, count)
    built = perf_counter()
    result, words, digest = [], school.fresh(key, w, h, count), sha256()
    for i, (job, (s, word)) in enumerate(zip(jobs, words, strict=True)):
        if job.board != s:
            raise ArithmeticError("different source boards")
        known = job.mark(grid, word)
        prompts = []
        for r in range(repeats):
            items, stats, wins, path = job.questions(grid, known, seed("ask", key, i, r))
            for a in (items, stats, wins, path):
                digest.update(a.tobytes())
            prompts.append((items, stats))
        xy = tuple(map(np.concatenate, zip(*prompts)))
        result.append((job.graph, known, *xy))

    stats = np.concatenate([s for _, _, _, s in result])
    if not len(stats):
        raise ArithmeticError("no comparisons")
    a = stats[:, :, 0]
    meta = dict(digest=digest.hexdigest(), count=count, draws=draws, repeats=repeats,
                questions=len(a), left=np.bincount(a[:, 0], minlength=2).tolist(),
                right=np.bincount(1+a[:, 1], minlength=3).tolist(),
                pairs=np.bincount(3*a[:, 0]+a[:, 1]+1, minlength=6).tolist(),
                paid=int(sum(4*(h-d[:, 0]).sum() for _, _, d, _ in result)),
                work=stats[:, :, 1:].sum((0, 1)).tolist(), verified=int((a == 1).sum()),
                test_s=built-tick, teach_s=perf_counter()-built)
    return result, meta
