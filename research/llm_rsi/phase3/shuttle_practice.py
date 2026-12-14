"""Paired optimizer lessons and numeric ablation on the same presentations."""
import numpy as np
import torch

from . import shuttle_ballot as b, shuttle_net as n, shuttle_school as s
from .domain import seed


def dictionary():
    v, meta = n.readout()
    u = torch.linalg.svd(v, full_matrices=False).U[:, :32]
    # Canonical signs keep the reset's random projections comparable.
    sign = u[u.abs().argmax(0), torch.arange(u.size(1))].sign()
    return u*sign*27, meta


def features(g, book):
    def mean(idx, groups, read):
        size = torch.bincount(idx, minlength=groups).clamp_min(1)
        return n.pool(x, idx, groups)[read]/size[read, None]

    x = torch.cat([g.raw, book[g.context]], 1) if book is not None else g.raw
    a, c, r = g.start, g.end, g.rank
    return torch.cat((x, mean(c, g.size, a), mean(a, g.size, c), mean(r, g.groups, r)), 1)


def normalize(x, norm):
    mu, sd = norm
    return ((x-mu)/sd).clamp(-5, 5)


def practice(key, width, h, size):
    jobs = s.panel(key, width, h, size)
    data, _ = s.lessons(jobs, key, None, "witness")
    return list(zip(jobs, [y for _, y in data], strict=True))


def corpus(examples, book, key, norm=None, order=-2., size=8):
    if len(examples) % size:
        raise ValueError("partial practice batch")
    f = [features(j.graph, book) for j, _ in examples]
    if norm is None:
        x = torch.cat(f)
        norm = x.mean(0), x.std(0).clamp_min(.04)
    result = []
    for begin in range(0, len(examples), size):
        offset = count = 0
        rows, events, marks = [], [], []
        for i in range(begin, begin+size):
            job, y = examples[i]
            e, r, n = b.contests(job.walk, y, job.prior*order, seed("present", key, i))
            events.append(e+offset)
            rows.append(r+count)
            marks.append(y.bool())
            offset += len(y)
            count += n
        x = normalize(torch.cat(f[begin:begin+size]), norm)
        result.append((x, torch.cat(marks), torch.tensor(np.concatenate(events), dtype=torch.long),
                       torch.from_numpy(np.concatenate(rows)), count))
    return result, norm


def bill(data):
    return dict(events=sum(len(y) for _, y, *_ in data), marks=sum(int(t[1].sum()) for t in data),
                contests=sum(t[-1] for t in data), actions=sum(len(t[2]) for t in data))
