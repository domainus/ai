"""Infer a map from two unordered lists of solved profiles. No task IDs."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

D = 12
N = 32
J = 6
WIDTH = 23


def initial():
    w = torch.zeros((J, WIDTH), dtype=torch.float64)
    w[:, 0] = 1.5
    w[:, 9] = 0.5
    return w


def polar(matrix):
    u, s, v = torch.linalg.svd(matrix)
    return (u * (s > 1e-9)[:, None]) @ v


def normalize(scores, fixed=None):
    """Four column-row normalizations. A forced row and column stay isolated."""
    if fixed is not None:
        mask = fixed.sum(1, keepdim=True) + fixed.sum(2, keepdim=True)
        scores = torch.where(mask == 0, scores, torch.where(fixed.bool(), 0., -torch.inf))
    p = torch.exp((scores - scores.amax(2, keepdim=True)).clamp_min(-55))
    if fixed is not None:
        p = torch.where(mask == 0, p, fixed)
    for _ in range(4):
        p = p / p.sum(1, keepdim=True)
        p = p / p.sum(2, keepdim=True)
    return p


def signatures(x):
    """Node and edge features invariant to rotating a profile system."""
    n, d = x.shape[1:]
    off = 1 - torch.eye(n, dtype=x.dtype)
    norm = x.norm(dim=2)
    z = norm - d**.5
    g = (x @ x.mT) * off / d**.5
    h = g * d / (norm[:, None, :] * norm[:, :, None]).clamp_min(1e-9)
    second = (h.square() - 1) * off / 2**.5
    third = h * (h.square() - 3*d/(d+2)) / 2
    reg = x.mT @ x + .25*n*torch.eye(d, dtype=x.dtype)
    q = (x @ torch.linalg.solve(reg, x.mT)) * (n/d**.5)

    def std(a):
        return (a - a.mean(1, keepdim=True)) / a.std(1, keepdim=True).clamp_min(.01)

    keys = torch.stack([z, std(z), std(q.diagonal(dim1=1, dim2=2)),
                        std((h @ z[:, :, None])[:, :, 0]), std(second.sum(2)),
                        std(g.sum(2)), std(third.sum(2)), std(h.amax(2)), std(h.amin(2))], 1)
    return (g, h, second, third, q*off, g*(z[:, None, :] + z[:, :, None])), keys


def assignment(scores):
    """Maximum weight one-to-one assignment on the two lists."""
    cols = np.stack([linear_sum_assignment(a, maximize=True)[1] for a in scores.numpy()])
    return torch.eye(scores.shape[-1], dtype=scores.dtype)[cols]


@dataclass
class Evidence:
    rotation: torch.Tensor
    labels: torch.Tensor
    quality: torch.Tensor


class Matcher:
    def __init__(self, x, y):
        if x.shape != y.shape or x.shape[1:] != (N, D):
            raise ValueError("expected batches of unordered catalogues")
        self.x, self.y = x, y
        self.left, a = signatures(x)
        self.right, b = signatures(y)
        self.nodes_diag_x, self.nodes_diag_y = a[:, 2], b[:, 2]
        self.nodes = a[:, :, :, None] * b[:, :, None, :]

    def run(self, w, fixed=None):
        p = torch.zeros_like(self.nodes[:, 0]) if fixed is None else fixed
        for row in w:
            scores = (row[:9, None, None] * self.nodes).sum(1)
            square = p*p
            for i, (a, b) in enumerate(zip(self.left, self.right, strict=True)):
                scores += row[9+i]*((a @ p) @ b) + row[15+i]*((a @ square) @ b)
            scores += row[21]*p + row[22]*(p+.0001).log()
            p = normalize(scores, fixed)
        return p

    def estimate(self, p):
        return polar(self.y.mT @ p.mT @ self.x)

    @torch.no_grad()
    def judge(self, p):
        v = self.estimate(p)
        score = self.x @ v.mT @ self.y.mT
        labels = assignment(score)
        return Evidence(v, labels, (score*labels).sum((1, 2))/(D*N))


def synthetic(k, correlation, count):
    """Exactly paired Gaussian summaries in random order. Tags stay with the grader."""
    rng = np.random.default_rng(k)
    u = polar(torch.from_numpy(rng.normal(size=(count, D, D))))
    x = torch.from_numpy(rng.normal(size=(count, N, D)))
    noise = torch.from_numpy(rng.normal(size=(count, N, D)))
    y = correlation*(x @ u.mT) + (1-correlation**2)**.5 * noise
    order = rng.random((count, N)).argsort(1)
    labels = torch.eye(N, dtype=x.dtype)[order].mT
    return Matcher(x, y[np.arange(count)[:, None], order]), (u, labels)
