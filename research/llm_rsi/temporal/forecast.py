"""Preregistered public-student predictions on the forced extrapolation errors."""

from math import log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..exploration.task import table
from ..policy import rng
from ..records import load, save, sha, write
from .law import ORDERS

HERE = Path(__file__).resolve().parent
DOMAIN = "c13-forecast"
PATHS = 32768
ARMS = (*ORDERS, "shared", "moving", "static")
UNIT = 1 << 56
LIMIT = 90+184*6
POWER = np.array([(UNIT*64**d)//65**d for d in range(LIMIT+1)], np.int64)


def cohort(b):
    if b not in (176, 184):
        raise ValueError("unknown batch")
    index = np.arange(24+(b == 184), 64, 2)
    y = table("domainus-rsi-c13")[index//8, index % 8]
    pred = (index//8+index % 8+1) % 8
    return index[y != pred], y[y != pred], pred[y != pred]


def simulate(arm, b, count, stream):
    """One row per path. Archive histograms sufficient for the complete update trajectory."""
    ids, truth, additive = cohort(b)
    choose = stream.integers(len(ids), size=count)
    y, guess = truth[choose], additive[choose]
    initial = np.zeros((count, 8), np.int64)
    index = np.arange(count)
    initial[index, guess] = 90
    scores = initial.copy()
    hist = np.zeros((count, 6, 2, 8), np.uint8)
    presentations = np.zeros((count, 6, 2), np.uint8)
    classes = np.arange(8)
    for step, level in enumerate(ORDERS.get(arm, ORDERS["early"])):
        source = initial if arm == "static" else scores
        cuts = POWER[source.max(-1, keepdims=True)-source].cumsum(-1)
        u = stream.integers(0, cuts[:, -1:], size=(count, b))
        state = np.zeros(u.shape, np.uint8)
        for j in range(7):
            state += u >= cuts[:, j:j+1]
        if arm == "shared":
            active = stream.integers(7, size=count, dtype=np.uint8)
            delta = stream.integers(8, size=count, dtype=np.uint8)
            presentations[:, step] = np.column_stack((active, delta))
            hot = (guess-np.where(active < level, delta, 0)) % 8
            numerator = np.where(classes == hot[:, None], 175, 7)
        else:
            hot = scores.argmax(-1) if arm == "moving" else guess
            numerator = np.where(classes == hot[:, None], 175-21*level, 7+3*level)
        numerator[index, y] = 196
        coin = stream.integers(224, size=(count, b), dtype=np.uint8)
        passed = coin < np.take_along_axis(numerator, state, 1)
        flat = 8*index[:, None]+state
        seen = np.bincount(flat.ravel(), minlength=8*count).reshape(count, 8)
        kept = np.bincount(flat[passed], minlength=8*count).reshape(count, 8)
        hist[:, step, 0], hist[:, step, 1] = seen, kept
        scores += 2*kept-seen
    return dict(ids=ids[choose].astype(np.uint8), hist=hist, presentations=presentations,
                score=scores.astype(np.int16))


def outcomes(batch, b):
    ids = batch["ids"]
    hist = batch["hist"].astype(np.int64)
    scores = batch["score"].astype(np.int64)
    guess = (ids//8+ids % 8+1) % 8
    truth = table("domainus-rsi-c13")[ids//8, ids % 8]
    index = np.arange(len(ids))
    target = (2*hist[:, :, 1]-hist[:, :, 0]).sum(1)
    target[index, guess] += 90
    if not (np.array_equal(target, scores) and (hist[:, :, 0].sum(-1) == b).all()
            and (hist[:, :, 0] >= hist[:, :, 1]).all() and (guess != truth).all()
            and np.isin(ids, cohort(b)[0]).all()):
        raise ArithmeticError("inconsistent path")
    w = POWER[scores.max(-1, keepdims=True)-scores]
    p = w[index, truth]/w.sum(-1)
    return {"mass": float(p.mean()), "lead": float((scores[index, truth] > scores[index, guess]).mean())}


def tolerance(m):
    if m <= 0:
        raise ValueError("empty error stratum")
    return sqrt(log(64/.0025)/(2*PATHS))+sqrt(log(64/.0075)/(2*m))+1e-8


def forecast(dest):
    dest.mkdir()
    files, stats = {}, {}
    for arm in ARMS:
        for b in (176, 184):
            key = f"{arm}_{b}"
            stream = rng(DOMAIN, arm, b)
            chunks = [simulate(arm, b, 1024, stream) for _ in range(PATHS//1024)]
            data = {k: np.concatenate([z[k] for z in chunks]) for k in chunks[0]}
            path = dest/(key+".npz")
            save(path, **data)
            files[path.name] = sha(path)
            with np.load(path, allow_pickle=False) as f:
                stats[key] = dict(**outcomes(f, b), size=len(cohort(b)[0])*16)
    return dict(paths=PATHS, domain=DOMAIN, unit=UNIT, cells=stats, files=files,
                numpy=np.__version__, sources={name: sha(HERE/name) for name in
                    ("forecast.py", "law.py", "CYCLE13.md", "../exploration/task.py", "../policy.py",
                     "../records.py")})


def check():
    expected = load(HERE/"forecast.json")
    dest = HERE/"artifacts"/"c13"/"forecast"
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
        root = HERE/"artifacts"/"c13"
        root.mkdir(exist_ok=True, parents=True)
        result = forecast(root/"forecast")
        write(record, result)
    for name, cell in result["cells"].items():
        print(name, cell)
