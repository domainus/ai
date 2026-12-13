"""Calibration of low-gain directions from a sequence of noisy public tests."""
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .domain import HERE, seed


KEY, STEPS, COUNT = 8621, 6, 256
OUT = HERE/f"subspace-{KEY}.json"
DELTA = 15/16
ARMS = {"uniform": (1, 0), "root1": (4, 1), "root": (4, STEPS),
        "full1": (16, 1), "full": (16, STEPS)}


def coefficient(d, q, steps, ratio):
    """Leading coefficient for test amplitude ratio or the local infimum."""
    if not (steps >= 1 and 0 < q < d/2 and (ratio is None or ratio > 0)):
        raise ValueError("rank, visits or ratio")
    gap = Q(d, q) if ratio is None else Q(d*(ratio**2+1), q*ratio**2+d-q)
    return Q(257*q*(d-q), d*d)/(2+(steps-1)*gap)


def projection(v):
    return v@v.swapaxes(-1, -2)


def estimate(score, q):
    return projection(np.linalg.eigh(score)[1][..., -q:])


def instrument(p, q, ratio):
    d = p.shape[-1]
    return (np.eye(d)+(ratio-1)*p)/np.sqrt(1+(ratio**2-1)*q/d)


def evidence(t, y):
    m = t.swapaxes(-1, -2)@((1-DELTA/2)*t-y)
    return m+m.swapaxes(-1, -2)


def missed(p, truth, q):
    return np.square(p-truth).sum(axis=(-2, -1))/(2*q)


def panel(key, d, q, sigma):
    rng = np.random.default_rng(seed("subspace", key, d, q))
    truth = projection(np.linalg.qr(rng.normal(size=(COUNT, d, q)))[0])
    a = np.eye(d)-DELTA*truth
    score = {k: np.zeros_like(a) for k in ARMS}
    design = {k: np.broadcast_to(np.eye(d), a.shape) for k in ARMS}
    means = {k: [] for k in ARMS}
    end = {}
    rng = np.random.default_rng(seed("subspace-sensor", key, d, q, str(sigma)))
    for g in range(1, STEPS+1):
        noise = rng.normal(0., sigma/np.sqrt(d), a.shape)
        for k, (ratio, last) in ARMS.items():
            t = design[k]
            score[k] += evidence(t, t@a+noise)
            p = estimate(score[k], q)
            if g <= last and g < STEPS:
                design[k] = instrument(p, q, ratio)
            loss = missed(p, truth, q)
            means[k].append(float(loss.mean()))
            if g == STEPS:
                end[k] = loss.tolist()
    return dict(d=d, q=q, sigma=sigma, curves=means, end=end)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    paths = (Path(__file__), HERE/"SUBSPACE.md")
    lock = {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}
    rows = []
    for d, q, noises in [(36, 9, (.012, .04, .1)), (64, 1, (.75, 1.5, 3.))]:
        for sigma in noises:
            row = panel(KEY, d, q, sigma)
            rows.append(row)
            print(d, q, sigma, {k: round(v[-1], 7) for k, v in row["curves"].items()},
                  round(perf_counter()-start, 2), flush=True)
    result = dict(key=KEY, code=lock, rows=rows, seconds=perf_counter()-start)
    with OUT.open("x") as dst:
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=dst)


if __name__ == "__main__":
    main()
