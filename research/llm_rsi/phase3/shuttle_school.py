"""Rebuild full practice boards around legal fragments of unsuccessful searches."""

from dataclasses import dataclass
from random import Random

import numpy as np
import torch

from . import shuttle as m, shuttle_table as ts, shuttle_trial as trial
from .domain import seed
from .shuttle_jump import Guide
from .shuttle_net import Graph


@dataclass
class Job:
    grid: m.Grid
    board: tuple
    walk: Guide
    graph: Graph
    prior: np.ndarray
    keys: np.ndarray

    @classmethod
    def build(cls, grid, board, keys):
        tab = ts.prepare(ts.compile_task(grid, board), 3)
        graph, prior = Graph.build(board, tab, grid.width)
        return cls(grid, board, Guide(tab, grid.width), graph, prior, keys)

    @property
    def length(self):
        return self.walk.table.task.steps

    def run(self, scores, keys, record=False):
        result = self.walk.run(keys, 2*self.length, scores, record=record)
        trial.check(self.grid, self.board, result.stats, result.paths, 2*self.length)
        return result


def panel(key, w, steps, size):
    grid, boards, keys, _ = trial.sample(key, w, steps, size)
    return [Job.build(grid, s, k) for s, k in zip(boards, keys, strict=True)]


def grow(grid, board, word, length, rng):
    """Prepend swaps by walking away from a goal. Never assume extension is possible."""
    extra = []
    for _ in range(length-len(word)):
        opts = list(grid.moves(board, grow=True))
        if not opts:
            break
        move = rng.choice(opts)
        board = m.swapped(board, move)
        extra.append(move)
    return board, extra[::-1]+word


def fresh(key, w, steps, count):
    """The direct supervised control has its own public synthetic witnesses."""
    grid = m.Grid(w, w)
    rng = Random(seed("shuttle", key, w, steps))
    for _ in range(100*count):
        board, word = grow(grid, grid.home, [], steps, rng)
        if len(word) == steps:
            yield board, word
            count -= 1
            if count == 0:
                return
    raise ArithmeticError("short generation")


def fragment(job, leaf):
    """Change the goal of every token to its site at the first dead end."""
    tab = job.walk.table
    stack = list(job.grid.home)
    word = []
    for item in leaf:
        if not item:
            break
        a, b = tab.ops[abs(item)-1, :2]
        (i, u), (j, v) = tab.task.facts[[a, b]]
        if (stack[u], stack[v]) != (i, j):
            raise ArithmeticError("broken prefix")
        stack[u], stack[v] = stack[v], stack[u]
        word.append((int(u), int(v)))
    board = m.inverse(stack)
    if not 0 < len(word) < job.length or not job.grid.verify(board, word):
        raise ArithmeticError("invalid relabeling")
    return board, word


def answer(job, word):
    """Convert one exact certificate to a set of event indicators."""
    if not job.grid.verify(job.board, word):
        raise ArithmeticError("answer failed replay")
    tab = job.walk.table
    token, site = tab.task.facts.T
    a, b = tab.ops[:, :2].T
    lookup = dict(zip(zip(token[a], token[b], site[a], site[b]), range(len(a))))
    state = list(job.grid.home)
    y = np.zeros(len(a), np.float32)
    for u, v in word:
        u, v = sorted((u, v))
        y[lookup[state[u], state[v], u, v]] = 1
        state[u], state[v] = state[v], state[u]
    if int(y.sum()) != len(word):
        raise ArithmeticError("repeated event")
    return job.graph, torch.from_numpy(y)


def lessons(jobs, key, teacher, mode="rebuild"):
    first = jobs[0]
    h = first.length
    book = teacher.dictionary().detach() if teacher is not None and teacher.vectors is not None else None
    memory = []
    work = np.zeros(10, np.int64)
    kept, lengths, offered = [], [], []
    sources = fresh(key, first.grid.width, h, len(jobs)) if mode == "witness" else None
    if mode not in ("rebuild", "wins", "witness"):
        raise ValueError("lesson source")
    for n, job in enumerate(jobs):
        if sources is not None:
            board, word = next(sources)
            if board != job.board:
                raise ArithmeticError("unpaired exercise")
        else:
            z = 2*job.prior if teacher is None else 1.5*teacher.score(job.graph, book)
            result = job.run(z, job.keys[:1], record=True)
            work += result.stats[0]
            if result.stats[0, 0] == 1:
                word = result.paths[0].tolist()
            elif mode == "wins":
                continue
            else:
                board, prefix = fragment(job, result.leaf[0])
                kept.append(len(prefix))
                board, word = grow(job.grid, board, prefix, h, Random(seed("extend", key, h, n)))
                job = Job.build(job.grid, board, job.keys)
        lengths.append(len(word))
        offered.append(len(job.walk.table.ops))
        memory.append(answer(job, word))
    return memory, dict(work=work.tolist(), examples=len(memory), relabeled=len(kept),
                        prefix=sum(kept), lengths=lengths, events=sum(offered))
