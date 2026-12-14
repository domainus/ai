"""A seven-coefficient rule that grades paired attempts at either level."""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import shuttle_forks as f, shuttle_trial as tr
from .domain import seed
from .shuttle_net import readout

N = 7
WIN = np.eye(N)[0]
WIDTH = 8
NOISE = .34
DIRECTIONS = 8
SCALE = 5.


def language():
    core, meta = readout()
    u, _, _ = np.linalg.svd(core.numpy().astype(float), full_matrices=False)
    return u[:, :48]*np.sqrt(len(u)), meta


def features(graph, vectors):
    """One-hop path summaries. In the Qwen arm replace the event's six local fields."""
    raw = graph.raw.numpy()
    x = raw if vectors is None else np.column_stack((
        raw[:, 6:10], raw[:, 16:], vectors[graph.context.numpy()]))

    def mean(idx):
        s = np.zeros((graph.size, raw.shape[1]))
        np.add.at(s, idx, raw)
        return s/np.maximum(1, np.bincount(idx, minlength=graph.size))[:, None]

    a, b = graph.start.numpy(), graph.end.numpy()
    pair = np.column_stack((x, mean(b)[a], mean(a)[b]))
    pair = pair.reshape(-1, 2, pair.shape[-1])
    return np.column_stack((pair.mean(1), np.abs(pair[:, 0]-pair[:, 1])))


def value(stats, cap):
    """Record normalized work, including evidence when neither policy wins."""
    r, c, forks, empty, jumps, _, cycles = np.moveaxis(stats, -1, 0)
    return np.stack([r == 1, r == -1, 1.-c/cap, forks/cap, empty/cap, jumps/cap,
                     cycles/cap], -1) * [1., -2., 2., -6., -20., -30., -10.]


def scale(z, amplitude=SCALE):
    return amplitude*(z-z.mean())/max(z.std(), 1.e-10)


def unit(x):
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm < 1.e-12:
        raise ArithmeticError("degenerate rule")
    return x/norm


@dataclass
class Lab:
    x: np.ndarray
    y: np.ndarray
    table: np.ndarray

    @classmethod
    def build(cls, examples, vectors):
        xx, yy = [], []
        for graph, known, items, stats in examples:
            u = features(graph, vectors)
            d, a, b = items.T
            xx.append(u[a]-u[b])
            val = value(stats, len(known)-2*d[:, None])
            diff = val[:, 0]-val[:, 1]
            yy.append(np.column_stack((diff, np.ones(len(d)))))
        return cls.fit(np.concatenate(xx), np.concatenate(yy))

    @classmethod
    def fit(cls, x, y):
        # Linearity gives the exact ridge fit for *every* candidate rule.
        std = np.maximum(.01, x.std(0))
        z = x/std
        cov = z.T@z+len(x)*.03*np.eye(z.shape[1])
        return cls(x, y, np.linalg.solve(cov, z.T@y)/std[:, None])

    def pupil(self, rule):
        return self.table[:, :N]@rule

    @property
    def reference(self):
        return self.table[:, -1]


def compare(grid, judges, lab, candidates, keys, features_):
    """Evaluate fresh solvers. Each reads only its training rule and common lesson bank."""
    ticks = perf_counter()
    pupils = lab.table[:, :N]@candidates.T
    scores, work, digest = [], np.zeros(7, np.int64), sha256()
    for job, k, x in zip(judges, keys, features_, strict=True):
        cap = 2*job.agent.table.task.steps
        data = []
        for z in (x@pupils).T:
            walk = job.agent.run(k, cap, scale(z))
            tr.check(grid, job.board, walk.stats, walk.paths, cap)
            work += walk.stats.sum(0)
            digest.update(walk.paths.tobytes())
            data.append(walk.stats)
        scores.append(value(np.array(data), cap))
    avg = np.mean(scores, axis=(0, 2))
    return avg, dict(work=work.tolist(), digest=digest.hexdigest(),
                     seconds=perf_counter()-ticks, trials=keys.size*len(candidates))


def trial(current, noise):
    return (current+NOISE*np.stack((noise, -noise), 1)).reshape(-1, N)


def update(current, noise, values, grader, step):
    paired = values.reshape(-1, 2, N)
    jac = (paired[:, 0]-paired[:, 1]).T@noise/(2*NOISE*len(noise))
    g = jac.T@grader
    tangent = g-current*(current@g)
    length = np.linalg.norm(tangent)
    if length < 1e-12:
        return current.copy(), jac
    return unit(current+step*tangent/length), jac


def session(key, g, vectors, count=40, probes=40, tries=2):
    start = perf_counter()
    lessons, record = f.schoolbook(seed("ruler-source", key, g), 7, 84, count)
    lab = Lab.build(lessons, vectors)
    grid, judges, draws = f.tasks(seed("ruler-test", key, g), WIDTH, 116, probes)
    views = [features(job.graph, vectors) for job in judges]
    rng = np.random.default_rng(seed("ruler-propose", key, g))
    noise = rng.normal(size=(DIRECTIONS, N))
    keys = np.stack([j.keys[:tries] for j in judges])
    info = dict(school=record, boards=probes, draws=draws, tries=tries,
                noise=noise.tolist(), setup_s=perf_counter()-start)

    def play(current):
        return compare(grid, judges, lab, trial(current, noise), keys, views)

    return play, noise, lab, info
