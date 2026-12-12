"""Frozen public predictions for one seven-row experiment, including independent replay."""

from concurrent.futures import ProcessPoolExecutor
from math import log, sqrt
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..censored.routing import sample
from ..censored.support import possible
from ..policy import rng
from ..prepare import require
from ..records import load, save, sha, write
from . import evidence, recount
from .design import BALANCED, BATCH, FORECAST, route
from .family import TABLE

HERE = Path(__file__).resolve().parent
DOMAIN = "c17-forecast"
PATHS = 4096
BITS = (1 << np.arange(8)).astype(np.uint8)
POP = np.array([x.bit_count() for x in range(256)], np.uint8)
NAMES = ("mass", "lead", "hit64", "maximum", "complete", "passing")


def visible(table, ops):
    require(table.shape == (8, 8) and table.dtype == np.uint8 and ops.ndim == 1
            and ops.dtype == np.uint8 and ((ops >= 3) & (ops < 8)).all(), "invalid operator rows")
    values = table[ops, 1:]
    require((values < 8).all() and (np.diff(np.sort(values, axis=1), axis=1) > 0).all(),
            "expected seven distinct visible labels")
    return values


def simulate(arm, operators, stream, table=TABLE):
    if arm not in FORECAST:
        raise ValueError("unknown forecast")
    n = len(operators)
    ids = np.repeat(np.arange(8*n), np.tile(BATCH, n))
    answers = np.repeat(visible(table, operators), BATCH[1:], axis=1).ravel()
    edge = evidence.prior(operators)
    history = np.ones_like(edge)
    post = evidence.student(arm, edge, history, 0)
    masks, coins, path = [], [], []
    for g in range(1, 7):
        law = evidence.policy(arm, edge, history, post, g)[ids]
        # All statistics depend only on the set of labels, not their order.
        actions, _ = sample(route(arm, g), law, stream, permute=False)
        h = law.argmax(1)
        passed, noise = evidence.judge(arm, g, actions, answers, h, stream)
        history, _ = evidence.update(arm, g, history, ids, actions, passed, h)
        post = evidence.student(arm, edge, history, g)
        path.append(post.reshape(n, 8, 8))
        masks.append(np.bitwise_or.reduce(BITS[actions], axis=1).reshape(n, 180))
        coins.append(noise["coin"].reshape(n, 180))
    return dict(operators=operators, masks=np.stack(masks, 1), coins=np.stack(coins, 1),
                timeline=np.stack(path, 1))


def outcomes(records, arm, table=TABLE):
    """Replay the membership cells, edges and marginals, without calling the forward kernels."""
    ops, masks, coins, path = (records[key] for key in ("operators", "masks", "coins", "timeline"))
    n = len(ops)
    require(arm in FORECAST and n > 0 and ops.dtype == masks.dtype == coins.dtype == np.uint8
            and ops.shape == (n,) and ((3 <= ops) & (ops < 8)).all()
            and masks.shape == coins.shape == (n, 6, 180) and (masks > 0).all()
            and path.dtype == np.int64 and path.shape == (n, 6, 8, 8), "bad public record")
    values = visible(table, ops)
    repeats = [26]*5+[25]*2
    truth = np.repeat(values, repeats, axis=1)
    edge = recount.edges(ops)
    w = np.ones_like(edge)
    post = recount.tickets(edge, w, 0)
    complete = POP[masks] >= 7
    if arm in BALANCED:
        require(complete.all(), "incomplete coverage")
    visits = np.zeros(n, int)
    for j in range(6):
        c = 4+j*30
        law = recount.law(arm, j+1, post, edge, w).reshape(n, 8, 8)
        kind = {"iid_gate": "iid", "local_gate": "iid", "reveal_gate": "reveal",
                "repeat": "same"}.get(arm, "spread")
        h = np.repeat(law[:, 1:].argmax(2), repeats, axis=1)
        digit, sets = coins[:, j], masks[:, j]
        require((digit < 10+c).all(), "suggestion digit")
        z = np.where(digit >= 10, h, np.where(digit >= 8, truth, digit))
        yes = (sets & BITS[z]) != 0
        visits += yes.sum(1)
        cells = np.where(yes, BITS[z], 255-sets)
        base = POP[cells]+c*((cells & BITS[h]) != 0)
        kept = complete[:, j] if arm.endswith("_gate") else yes if arm == "pass" else np.ones_like(yes)
        terms = np.where(kept[..., None], base[..., None]+2*((cells[..., None] & BITS) != 0), 1)
        start = 0
        for i, count in enumerate(repeats, 1):
            cols = slice(start, start+count)
            require(possible(kind, law[:, i], sets[:, cols]).all(), "unreachable public set")
            w[:, i] *= terms[:, cols].prod(1, dtype=object)
            start += count
        w //= np.gcd.reduce(w, axis=2, keepdims=True)
        post = recount.tickets(edge, w, j+1, separate=arm == "separate")
        require(np.array_equal(post.reshape(n, 8, 8), path[:, j]), "public ticket trajectory")
    return measurements(path[:, -1], values, complete.mean((1, 2)), visits/1080)


def measurements(tickets, truth, complete, passing):
    """One bounded vector per operator. The omitted label never enters."""
    total = 36*(1 << 28)
    p = tickets/total
    labels = p[:, 1:]
    good = np.take_along_axis(labels, truth[..., None], axis=2)
    best = np.max(np.where(truth[..., None] == np.arange(8), -1., labels), axis=-1)
    mass = good[..., 0]
    return np.column_stack((mass.mean(1), (mass > best).mean(1), (1-(1-mass)**64).mean(1),
                            p[:, 0].max(1), complete, passing))


def tolerance(m):
    if m <= 0:
        raise ValueError("empty forecast")
    return sqrt(log(156/.0025)/(2*PATHS))+sqrt(log(156/.0075)/(2*m))+1e-10


def replay(path, arm, count):
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    require(len(data["operators"]) == count, "wrong number of paths")
    scores = [outcomes({k: v[i:i+128] for k, v in data.items()}, arm) for i in range(0, count, 128)]
    return dict(zip(NAMES, np.vstack(scores).mean(0).tolist(), strict=True))


def cell(args):
    dest, arm = args
    stream = rng(DOMAIN, arm)
    ops = stream.integers(3, 8, size=PATHS, dtype=np.uint8)
    blocks = [simulate(arm, ops[i:i+128], stream) for i in range(0, PATHS, 128)]
    path = dest/(arm+".npz")
    save(path, **{key: np.concatenate([z[key] for z in blocks]) for key in blocks[0]})
    return arm, replay(path, arm, PATHS), sha(path)


def forecast(dest):
    dest.mkdir()
    files, stats = {}, {}
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for key, row, digest in pool.map(cell, [(dest, arm) for arm in FORECAST]):
            files[key+".npz"] = digest
            stats[key] = row
            print(f"forecasted {key}, replayed {PATHS} operators", flush=True)
    names = ("forecast.py", "design.py", "evidence.py", "recount.py", "family.py", "matching.py",
             "cover.py", "CYCLE17.md", "../censored/evidence.py", "../censored/routing.py",
             "../censored/support.py", "../exploration/design.py", "../policy.py", "../records.py")
    return dict(paths=PATHS, domain=DOMAIN, cells=stats, files=files, numpy=np.__version__,
                sources={name: sha(HERE/name) for name in names})


def check():
    expected = load(HERE/"forecast.json")
    dest = HERE/"artifacts"/"c17"/"forecast"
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
        root = HERE/"artifacts"/"c17"
        root.mkdir(exist_ok=True, parents=True)
        result = forecast(root/"forecast")
        write(record, result)
    for name, cell in result["cells"].items():
        print(name, cell)
