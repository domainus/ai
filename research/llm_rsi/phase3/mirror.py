"""Independent positive and negative probes for a tilted familiar plane."""
import json
from time import perf_counter

import numpy as np

from . import innovation as i, network, twins as t
from .domain import HERE, seed

KEY, L, TRAIN, TEST, EPS = 8521, 32, 128, 256, .25
OUT = HERE/f"mirror-{KEY}.json"
DOSES = (0., 1/3, 2/3, 1.)


def directions(axes, a, signs, error=EPS):
    u, v, n, h, g = axes[:5]
    x = signs[:, None]*np.sqrt(1-a)*u + np.sqrt(a)*n
    base = t.frame.RHO*x + signs[:, None]*t.SINE*np.sqrt((1-a)*(1-error))*v
    truth = base + t.SINE*(np.sqrt(a)*h + signs[:, None]*np.sqrt((1-a)*error)*g)
    return base.astype(np.float32), truth.astype(np.float32)


def draw(rng, a):
    axes = i.frame(rng)
    base, goal = directions(axes, a, np.repeat([1, -1], L))
    z = rng.standard_normal((2*L, i.K*i.M, i.D+2), dtype=np.float32)
    preferred = t.scoring(z, goal).argmax(-1)
    masks = network.draw(rng, preferred, i.M, t.P)
    order = np.argsort(-t.scoring(z, base), axis=-1, kind="stable")[:, None]
    path, cost = network.solve(masks, order, np.zeros(order.shape[:-1], np.int32), 64)
    obs = i.residual(z, path[:, 0], axes).reshape(2, L, -1)
    return obs.astype(float), axes[3], int(cost.sum()), int((path[:, 0] == preferred).all(1).sum())


def measure(z):
    # Each group estimates its own off-diagonal Gram averages.
    sums = z.sum(2)
    size = z.shape[2]
    hits = np.any(z != 0, axis=-1).sum(2)
    w = ((sums*sums).sum(2)-hits).mean(1)/(size*(size-1))
    c = (sums[:, 0]*sums[:, 1]).sum(1)/size**2
    return np.stack([hits.sum(1)/(2*size), w, c], -1)


def fit(training, contrast):
    p, w, c = training.mean(0)
    u = max(0., (w+c)/2 if contrast else w)
    v = p-w
    return dict(p=p, within=w, cross=c, rate=u/v if v > 0 else 0.,
                weight=np.sqrt(u)/(v+L*u) if v > 0 else 0.)


def sums(z):
    n = z.shape[2]
    if z.shape[1] != 2 or n % 2:
        raise ValueError("two equal even groups required")
    return z.sum(2), z[:, :, :n//2].sum(2) + z[:, ::-1, n//2:].sum(2)


def gain(s, h, weight):
    dot = np.sum(s*h[:, None], -1).mean()
    sq = np.sum(s*s, -1).mean()
    return dict(dot=dot, norm2=sq, upper=dot*dot/sq if sq else 0.,
                attained=2*weight*dot-weight**2*sq)


def panel(a, key, count):
    rng = np.random.default_rng(seed("tilted", KEY, a, key))
    z, h, cost, intended = zip(*(draw(rng, a) for _ in range(count)), strict=True)
    return np.stack(z), np.stack(h), dict(branches=sum(cost), intended=sum(intended))


def trial():
    # Lock both estimators on all doses before creating a single evaluation board.
    fits = []
    for a in DOSES:
        z, _, tally = panel(a, "fit", TRAIN)
        stats = measure(z)
        fits.append(dict(a=a, train=tally, old=fit(stats, False), new=fit(stats, True)))
    choices = {k: max(fits, key=lambda x: x[k]["rate"])["a"] for k in ("old", "new")}
    for row in fits:
        z, h, row["test"] = panel(row["a"], "measure", TEST)
        one, even = sums(z)
        row.update(same=gain(one, h, row["old"]["weight"]),
                   mixed=gain(even, h, row["new"]["weight"]),
                   moments=measure(z).mean(0).tolist())
    errors = [abs(f[k]["upper"]-v) for f, targets in zip(
        fits[1:3], ((.44752, .57652), (.41210, .43448)), strict=True)
              for k, v in zip(("same", "mixed"), targets, strict=True)]
    delta = fits[1]["mixed"]["attained"] - fits[1]["same"]["upper"]
    passed = (max(errors) < .065 and choices == dict(old=0., new=1/3)
              and fits[1]["mixed"]["attained"] >= .50 and delta >= .08)
    return dict(key=KEY, fits=fits, errors=errors, choices=choices, delta=delta, passed=bool(passed))


if __name__ == "__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    record = trial()
    record["seconds"] = perf_counter()-start
    with OUT.open("x") as dst:
        print(json.dumps(record, allow_nan=False, indent=2), file=dst)
    print(record["choices"], record["errors"], record["delta"], record["seconds"])
