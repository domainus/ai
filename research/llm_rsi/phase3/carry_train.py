"""Public training only. Six checkpoints and one-step optimizer replacements."""

import numpy as np

from . import carry_rule as r
from .lesson_train import digest

FIT, RESET, DEPLOY = 9130, 9131, 9132
CLASS = 32
STEPS = 12
SWAPS = (3, 5, 6)
ETA = 2.5
MODES = {"strong": 0., "blind": .04}
ARMS = ("live", "log", "long", "plain", "flat", "static", "early", "inverse", "stress")
CONTROLS = ("g0", "log", "long", "plain", "flat", "static", "early")


def practice(key, folds, count, eps):
    batch, log = [], []
    for i in range(count):
        index = (key, i)
        tables, y = r.school(index, folds, 8, CLASS)
        obs, replies = r.answers(y, index, eps)
        batch.append((tables, obs))
        log.append(np.packbits(replies, bitorder="little").tobytes().hex())
    return batch, log


def statistics(log, h, live):
    eig = np.linalg.eigvalsh(log)
    p = np.exp(eig - eig[-1])
    p /= p.sum()
    cap = r.multiplier(np.ptp(eig))
    return dict(width=float(np.ptp(eig)), rank=float(np.exp(-p @ np.log(p))),
                distance=float(np.linalg.norm(live-h)),
                maximum=float(np.sqrt(2/(1+cap))*(np.sqrt(cap)-1)))


def walk(vectors, data, arm):
    if arm not in ARMS:
        raise ValueError("arm")
    rate = 4. if arm == "long" else 1.6 if arm == "flat" else ETA
    memory = 0.
    path = [np.zeros((vectors.shape[1],)*2)]
    states, moves, forks = [], [], {}
    if arm == "static":
        support = np.vstack([x for row, _ in data for x in (row.a, row.b)])
        a = r.center(vectors[support]).reshape(-1, vectors.shape[1])
        prior = 12*r.axis(a.T @ a)
    for i in range(STEPS):
        log = path[-1]
        p = r.weight(log) if arm != "flat" else np.eye(len(log)) + log
        g = r.sym(r.gradient(p, vectors, data[i % len(data)]))
        memory = r.unit(g) + (0. if arm == "plain" else .75)*memory
        h = r.axis(memory)
        if arm == "flat":
            # Euclidean normalized momentum on the same sphere.
            a = memory - p*((memory*p).sum()/len(p))
            new = np.sqrt(len(p))*r.unit(p + rate*r.unit(a))
            path.append(new - np.eye(len(p)))
            states.append(digest(new))
            continue
        step = h
        if arm == "static":
            step = r.direction(prior, h)
        if arm == "early":
            step = r.direction(path[min(i, 4)], h)
        if arm in ("live", "inverse", "stress"):
            step = r.direction(log, h, {"live": 1, "inverse": -1, "stress": 2}[arm])
        if arm == "live":
            moves.append(statistics(log, h, step))
            visit = (i+1)//2
            if i % 2 and visit in SWAPS:
                # Hold the input log, gradient and optimizer memory identical.
                for key, old in (("zero", 0), ("one", 2), ("back", i-2)):
                    forks[key+str(visit)] = log + rate*r.direction(path[old], h)
        path.append(log + rate*step)
        states.append(digest(path[-1]))
    return path[::2], forks, dict(states=states, moves=moves)


def fit(vectors, eps):
    panels, bits = practice(FIT, range(4), 6, eps)
    logs, trace = {}, {}
    for arm in ARMS:
        path, forks, trace[arm] = walk(vectors, panels, arm)
        if arm == "live":
            logs.update({f"g{i}": x for i, x in enumerate(path)})
            logs.update(forks)
        elif arm == "flat":
            flat = np.eye(len(path[-1])) + path[-1]
        else:
            logs[arm] = path[-1]
    assert trace["early"]["states"][:5] == trace["live"]["states"][:5]
    heads = {k: r.weight(v) for k, v in logs.items()}
    heads["flat"] = flat
    return logs, heads, dict(bits=bits, trace=trace)


def reset(vectors, eps, saved):
    """Transplant only the operator. No inherited logits, head or momentum."""
    recipients = {k: [] for k in saved}
    books = []
    for j in range(4):
        pair, bits = practice((RESET, j), [5, 6], 2, eps)
        books.append(bits)
        for name, teacher in saved.items():
            l = np.zeros_like(teacher)
            memory = 0.
            for task in pair:
                p = r.weight(l)
                g = r.sym(r.gradient(p, vectors, task))
                memory = .75*memory + r.unit(g)
                l += ETA*r.direction(teacher, r.axis(memory))
            recipients[name].append(r.weight(l))
    return recipients, books
