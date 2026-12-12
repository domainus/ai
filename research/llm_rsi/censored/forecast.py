"""Registered out-of-sample public predictions with integer likelihood updates."""

from concurrent.futures import ProcessPoolExecutor
from math import log, sqrt
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..exploration.task import table
from ..policy import rng
from ..records import load, save, sha, write
from .design import FORECAST, route
from .evidence import factors, grid, judge, observe, prior
from .routing import sample

HERE = Path(__file__).resolve().parent
DOMAIN = "c16-forecast"
PATHS = 32768
STATES = np.arange(8)
BITS = (1 << STATES).astype(np.uint8)
TABLE = table("domainus-rsi-c16")


def cohort(b):
    if b not in (22, 23):
        raise ValueError("wrong group count")
    ids = np.arange(24+(b == 23), 64, 2)
    good = TABLE[ids//8, ids % 8]
    return ids[good != (ids//8+ids % 8+1) % 8]


def simulate(arm, b, count, stream):
    if arm not in FORECAST:
        raise ValueError("unknown model")
    ids = stream.choice(cohort(b), size=count)
    truth = TABLE[ids//8, ids % 8]
    weights = prior((ids//8+ids % 8+1) % 8)
    initial = grid(weights, 0)
    source = initial
    masks, coins, path = [], [], []
    for g in range(1, 7):
        # Every statistic and likelihood is invariant under a permutation within each group.
        x, _ = sample(route(arm), np.repeat(source, b, axis=0), stream, permute=False)
        h = np.repeat(source.argmax(1), b)
        passed, noise = judge(arm, g, x, np.repeat(truth, b), h, stream)
        cell, keep, _ = observe(arm, x, passed)
        factor = factors(arm, g, cell, keep, h).reshape(count, b, 8)
        weights *= factor.prod(1, dtype=object)
        path.append(grid(weights, g))
        masks.append(np.bitwise_or.reduce(BITS[x], axis=1).reshape(count, b))
        coins.append(noise["coin"].reshape(count, b))
        source = initial if arm == "static" else path[-1]
    return dict(ids=ids.astype(np.uint8), masks=np.stack(masks, 1), coins=np.stack(coins, 1),
                timeline=np.stack(path, 1))


def hit64(p):
    miss = 1-p
    for _ in range(6):
        miss = miss*miss
    return 1-miss


def outcomes(batch, b, arm):
    """Decode the packed sets and replay each integer product without observe or factors."""
    ids, masks, coins, path = (batch[key] for key in ("ids", "masks", "coins", "timeline"))
    n = len(ids)
    if not (ids.dtype == masks.dtype == coins.dtype == np.uint8 and path.dtype == np.int64
            and ids.shape == (n,) and np.isin(ids, cohort(b)).all()
            and coins.shape == masks.shape == (n, 6, b) and (masks > 0).all()
            and path.shape == (n, 6, 8) and arm in FORECAST):
        raise ArithmeticError("bad evidence dimensions or range")
    truth = TABLE[ids//8, ids % 8]
    guess = (ids//8+ids % 8+1) % 8
    rows = np.arange(n)
    pop = np.array([i.bit_count() for i in range(256)], np.uint8)
    complete = pop[masks] >= 7
    passes = 0
    start = np.where(STATES == guess[:, None], 8, 1).astype(object)
    scores = start.copy()
    for j in range(6):
        c = 4+(6 if arm == "fast" else 5)*j
        coin = coins[:, j]
        if coin.max() >= 10+c:
            raise ArithmeticError("invalid suggestion draw")
        h = guess if arm == "static" else scores.argmax(1)
        z = np.where(coin < 8, coin, np.where(coin < 10, truth[:, None], h[:, None]))
        yes = (masks[:, j] & BITS[z]) > 0
        passes += int(yes.sum())
        cells = np.where(yes, BITS[z], 255-masks[:, j])
        base = pop[cells]+c*((cells & BITS[h, None]) > 0)
        kept = complete[:, j] if arm in ("iid_complete", "complete", "stranded") else (
            yes if arm in ("accept", "accept_reveal") else True)
        terms = np.where(np.asarray(kept)[..., None], base[..., None]+2*((cells[..., None] & BITS) > 0), 1)
        scores *= terms.prod(1, dtype=object)
        norm = (1 << 28)*(j+1)**2
        x = path[:, j]
        mode = scores.argmax(1)
        before = x.copy()
        before[rows, mode] = 1 << 18
        expected = ((norm-(1 << 21))*scores//scores.sum(1)[:, None]).astype(np.int64)+(1 << 18)
        expected[rows, mode] = 1 << 18
        if not ((x.sum(1) == norm).all() and np.array_equal(before, expected)
                and np.array_equal(x.argmax(1), mode)):
            raise ArithmeticError("ticket path mismatch")
    if arm == "stranded" and (complete.any() or not np.array_equal(scores, start)):
        raise ArithmeticError("impossible complete event")
    good, other = x[rows, truth], x[rows, guess]
    p = good/norm
    return dict(mass=float(p.mean()), lead=float((good > other).mean()),
                tail=float((100*good < norm).mean()), hit64=float(hit64(p).mean()),
                complete=float(complete.mean()), passing=passes/(n*6*b))


def tolerance(m):
    if m <= 0:
        raise ValueError("empty error stratum")
    return sqrt(log(264/.0025)/(2*PATHS))+sqrt(log(264/.0075)/(2*m))+1e-10


def cell(args):
    dest, arm, b = args
    key = f"{arm}_{b}"
    stream = rng(DOMAIN, arm, b)
    chunks = [simulate(arm, b, 1024, stream) for _ in range(PATHS//1024)]
    data = {k: np.concatenate([z[k] for z in chunks]) for k in chunks[0]}
    path = dest/(key+".npz")
    save(path, **data)
    with np.load(path, allow_pickle=False) as f:
        stats = dict(**outcomes(f, b, arm), size=len(cohort(b))*16)
    return key, stats, sha(path)


def forecast(dest):
    dest.mkdir()
    files, stats = {}, {}
    jobs = [(dest, arm, b) for arm in FORECAST for b in (22, 23)]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for key, row, digest in pool.map(cell, jobs):
            files[key+".npz"] = digest
            stats[key] = row
    return dict(paths=PATHS, domain=DOMAIN, cells=stats, files=files,
                numpy=np.__version__, sources={name: sha(HERE/name) for name in
                    ("forecast.py", "design.py", "routing.py", "evidence.py", "CYCLE16.md",
                     "../temporal/design.py", "../signed/design.py", "../exploration/design.py",
                     "../exploration/task.py", "../policy.py", "../records.py")})


def check():
    expected = load(HERE/"forecast.json")
    dest = HERE/"artifacts"/"c16"/"forecast"
    if dest.exists() and {f.name: sha(f) for f in dest.iterdir()} != expected["files"]:
        raise ValueError("forecast archive mismatch")
    with TemporaryDirectory() as tmp:
        if forecast(Path(tmp)/"forecast") != expected:
            raise ValueError("forecast changed")
    return expected


if __name__ == "__main__":
    record = HERE/"forecast.json"
    if record.exists():
        result = check()
    else:
        root = HERE/"artifacts"/"c16"
        root.mkdir(exist_ok=True, parents=True)
        result = forecast(root/"forecast")
        write(record, result)
    for name, cell in result["cells"].items():
        print(name, cell)
