"""Learn one shared message rule for both ends of every possible exchange."""

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import torch
from torch import nn

from . import shuttle_model as qm
from .shuttle_message import Factor


def readout():
    meta = json.loads((qm.CACHE/"receipt.json").read_text())
    with np.load(qm.CACHE/"last.npz") as f:
        core = f["core"]
        if (not np.array_equal(f["contexts"], qm.CONTEXT) or
                sha256(core.tobytes()).hexdigest() != meta["activations"]["core"]):
            raise ValueError("wrong prompt order or Qwen representations")
    x = torch.from_numpy(core)
    x = x-x.mean(0)
    return x/x.square().mean().sqrt(), meta


@dataclass
class Graph:
    raw: torch.Tensor
    context: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor
    rank: torch.Tensor
    size: int
    groups: int

    @classmethod
    def build(cls, board, table, w):
        f = Factor.build(table, w)
        messages = f.solve(4)
        a, c = f.a, f.c
        token, site = table.task.facts.T
        i, j, k = token[a], site[a], site[c]
        goal = np.asarray(board)[i]
        horizontal = j//w == k//w

        def distances(u):
            dx, dy = abs(j%w-u%w), abs(j//w-u//w)
            return np.where(horizontal, dx, dy), np.where(horizontal, dy, dx)

        along, across = distances(i)
        left, side = distances(goal)
        degree = np.bincount(a, minlength=len(token))
        past = np.bincount(c, minlength=len(token))
        _, inv, mult = np.unique(a.astype(np.int64)*len(token)+c, return_inverse=True,
                                 return_counts=True)
        fields = [along, across, left-1, side, degree[a]-1, degree[c]]
        ctx = np.ravel_multi_index(np.minimum(np.stack(fields), 2), qm.SHAPES)
        z = fields+[past[a], past[c], f.choices, mult[inv]]
        raw = ([np.log1p(v) for v in z]+[v == 0 for v in z[:6]]+[v == 1 for v in z[6:]]+
               [messages[q].reshape(-1).clip(-4., 4.) for q in (0, 1, 3)])
        arrays = [torch.as_tensor(v, dtype=torch.long) for v in (ctx, a, c, f.rank)]
        return (cls(torch.tensor(np.stack(raw, 1), dtype=torch.float32), *arrays,
                    f.count, int(f.rank.max())+1), messages[-1].sum(1))

    @classmethod
    def batch(cls, items):
        # Input and output facts live in the same namespace. A separate
        # offset for each direction would connect unrelated boards.
        base = groups = 0
        start, end, rank = [], [], []
        for g in items:
            start.append(g.start+base)
            end.append(g.end+base)
            rank.append(g.rank+groups)
            base += g.size
            groups += g.groups
        return cls(torch.cat([g.raw for g in items]), torch.cat([g.context for g in items]),
                   torch.cat(start), torch.cat(end), torch.cat(rank), base, groups)


def other(x):
    return x.view(-1, 2, x.shape[1]).flip(1).view_as(x)


def pool(x, index, n):
    return x.new_zeros((n, x.shape[1])).index_add_(0, index, x)


class Rule(nn.Module):
    def __init__(self, vectors, r=24):
        super().__init__()
        self.register_buffer("vectors", vectors, persistent=False)
        self.first = nn.Linear(23 if vectors is None else 11, r)
        self.project = nn.Sequential(nn.SiLU(), nn.Linear(r, r))
        self.send = nn.Linear(2*r, 2*r)
        self.step = nn.Sequential(nn.Linear(6*r, 2*r), nn.SiLU(), nn.Linear(2*r, r))
        self.norm = nn.LayerNorm(r)
        self.read = nn.Sequential(nn.Linear(r, r), nn.SiLU(), nn.Linear(r, 1))
        if vectors is not None:
            self.embed = nn.Linear(vectors.size(1), r, bias=False)

    def dictionary(self):
        return self.embed(self.vectors) if self.vectors is not None else None

    def forward(self, g, book=None):
        if self.vectors is None:
            x = self.first(g.raw)
        else:
            if book is None:
                book = self.dictionary()
            # Continuous counts for the four complementary fields and
            # the path messages. Qwen represents the six local fields.
            raw = torch.cat((g.raw[:, 6:10], g.raw[:, 16:]), 1)
            x = self.first(raw)+book[g.context]
        h = self.project(x)
        a, b = g.start, g.end
        for _ in range(6):
            v = self.norm(h)
            start, end = self.send(torch.cat((v, other(v)), 1)).chunk(2, 1)
            outgoing = pool(start, a, g.size)
            incoming = pool(end, b, g.size)
            peers = pool(start, g.rank, g.groups)
            local = torch.cat((v, other(v), outgoing[a]-start, incoming[a],
                               outgoing[b], peers[g.rank]-start), 1)
            h = h+self.step(local)
        return self.read(h.view(-1, 2, h.shape[1]).sum(1)).flatten()

    @torch.no_grad()
    def score(self, graph, book):
        return self(graph, book).numpy()

    def digest(self):
        return sha256(b"".join(v.detach().numpy().tobytes()
                                for v in self.parameters())).hexdigest()
