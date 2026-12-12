"""Blind first-decision forecasts on a fictitious identity operator. Never load real labels."""

from concurrent.futures import ProcessPoolExecutor
from math import log, sqrt
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..policy import rng
from ..prepare import require
from ..records import load, manifest, save, sha, write
from . import evidence, recount, routing
from .design import FORECAST, K, LABEL, UNIT

HERE = Path(__file__).resolve().parent
DOMAIN = "c18-forecast"
PATHS, BLOCK = 4096, 128
NAMES = ("visible", "missing_1", "missing_6", "lead", "hit64", "pass", "event", "calls")
SOURCES = ("CYCLE18.md", "INVARIANCE.md", "forecast.py", "design.py", "routing.py", "evidence.py", "recount.py",
           "../permutation/matching.py", "../permutation/recount.py", "../censored/evidence.py",
           "../censored/routing.py", "../exploration/design.py", "../policy.py", "../prepare.py",
           "../records.py")


def simulate(arm, block, n):
    """Record all list draws and responses. Neither builder nor replayer queries row zero."""
    require(arm in FORECAST and 1 <= n <= BLOCK, "unknown forecast")
    guess = routing.orders(rng(DOMAIN, arm, block, "guess"), n)
    weight = evidence.initial(n)
    post = evidence.student(arm, guess, weight, 0)
    archive = {"guess": guess}
    for g in range(1, K+1):
        query, actions, _ = routing.sample(arm, g, post, guess, rng(DOMAIN, arm, block, g, "list"))
        true = (query.rows % 8).astype(np.uint8)
        require((true != 0).all(), "query outside exposed rows")
        passed, noise = evidence.judge(arm, g, query, actions, true, guess, rng(DOMAIN, arm, block, g, "grade"))
        weight, info = evidence.update(arm, g, weight, query, actions, passed)
        post = evidence.student(arm, guess, weight, g)
        step = {"actions": actions, "passed": passed, "width": query.widths, "favorite": query.h,
                "post": post, **noise, **info}
        archive.update({f"{key}_{g}": value for key, value in step.items()})
    return archive


def measurements(first, post, truth, counts):
    """One bounded vector per operator. Only the examiner supplies real missing labels."""
    n = len(truth)
    require(truth.shape == (n, 8) and np.all(np.sort(truth, axis=1) == LABEL)
            and first.shape == post.shape == (n, 8, 8) and counts.shape == (n, 3), "wrong forecast shape")
    total = UNIT*36
    require((first.sum(2) == UNIT).all() and (post.sum(2) == total).all()
            and (first > 0).all() and (post > 0).all(), "wrong grid totals")
    hit, event, calls = counts.T
    require(((calls > 0) & (calls <= 8640) & (hit >= 0) & (hit <= calls) &
             (event >= 0) & (event <= calls)).all(), "wrong call count")
    i = np.arange(n)
    correct = post[i[:, None], LABEL, truth]
    lead = correct[:, 0] > np.where(LABEL != truth[:, :1], post[:, 0], -1).max(1)
    p = correct[:, 0]/total
    return np.column_stack((correct[:, 1:].mean(1)/total, first[i, 0, truth[:, 0]]/UNIT,
                            p, lead, -np.expm1(64*np.log1p(-p)), hit/calls, event/calls, calls/8640))


def outcomes(data, arm, block, n):
    """Fresh RNG streams, independent list construction and likelihood replay."""
    require(arm in FORECAST and 1 <= n <= BLOCK, "unregistered forecast cell")
    used = set()

    def check(key, expected):
        actual = data[key]
        require(expected.dtype == actual.dtype and np.array_equal(expected, actual), f"forecast {key}")
        used.add(key)

    guess = recount.draw_orders(rng(DOMAIN, arm, block, "guess"), n)
    check("guess", guess)
    w = np.ones((n, 8, 8), dtype=object)
    post = recount.tickets(arm, 0, w, guess)
    target = np.tile(LABEL, n)
    target[::8] = 255
    counts = np.zeros((n, 3), np.int64)
    for g in range(1, 7):
        row, sizes, start, h, actions, _ = recount.shuffled(
            arm, g, post, guess, rng(DOMAIN, arm, block, g, "list"))
        info, passed, off, cell = recount.grades(
            arm, g, guess, target, row, sizes, start, h, actions, rng(DOMAIN, arm, block, g, "grade"))
        w = recount.multiply(arm, g, w, row, info["kept"], off, cell)
        post = recount.tickets(arm, g, w, guess)
        for key, arr in {"width": sizes, "favorite": h.astype(np.uint8), "actions": actions.astype(np.uint8),
                         "passed": passed, "post": post, **info}.items():
            check(f"{key}_{g}", arr)
        if g == 1:
            first = post.reshape(n, 8, 8)
        for j, mask in enumerate((info["hit"], info["event"], np.ones(len(row), bool))):
            counts[:, j] += np.bincount(row[mask]//8, minlength=n)
    require(used == set(data), "surplus forecast fields")
    return measurements(first, post.reshape(n, 8, 8), np.tile(LABEL, (n, 1)), counts)


def tolerance(n):
    if n <= 0:
        raise ValueError("empty forecast")
    return sqrt(log(176/.0025)/(2*PATHS))+sqrt(log(176/.0075)/(2*n))+1e-10


def cell(args):
    dest, arm = args
    rows = []
    for block in range(PATHS//BLOCK):
        path = dest/f"{arm}_{block:02d}.npz"
        save(path, **simulate(arm, block, BLOCK))
        with np.load(path, allow_pickle=False) as data:
            rows.append(outcomes(data, arm, block, BLOCK))
    observed = np.vstack(rows)
    require(observed.shape == (PATHS, 8) and ((0 <= observed) & (observed <= 1)).all(), "forecast statistics")
    return arm, dict(zip(NAMES, observed.mean(0).tolist(), strict=True))


def forecast(dest):
    dest.mkdir()
    stats = {}
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for arm, scores in pool.map(cell, [(dest, a) for a in FORECAST]):
            stats[arm] = scores
            print(f"Replayed {PATHS} identity paths for {arm}", flush=True)
    return dict(paths=PATHS, block=BLOCK, domain=DOMAIN, cells=stats, files=manifest(dest),
                numpy=np.__version__, sources={name: sha(HERE/name) for name in SOURCES})


def check():
    expected = load(HERE/"forecast.json")
    dest = HERE/"artifacts"/"c18"/"forecast"
    if dest.exists():
        require(manifest(dest) == expected["files"], "forecast archive mismatch")
    with TemporaryDirectory() as tmp:
        require(forecast(Path(tmp)/"forecast") == expected, "forecast changed")
    return expected


if __name__ == "__main__":
    record = HERE/"forecast.json"
    if record.exists():
        result = check()
    else:
        root = HERE/"artifacts"/"c18"
        root.mkdir(exist_ok=True, parents=True)
        result = forecast(root/"forecast")
        write(record, result)
    for name, scores in result["cells"].items():
        print(name, scores)
