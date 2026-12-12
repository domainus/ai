"""Preregistered public-student predictions on the forced extrapolation errors."""

from math import log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..exploration.task import table
from ..policy import rng
from ..records import load, save, sha, write
from .law import H

HERE = Path(__file__).resolve().parent
DOMAIN = "c14-forecast"
PATHS = 32768
ARMS = ("quota", "signed", "slate", "shuffle", "drop", "quota75", "signed75", "fresh", "fresh_quota", "static")
UNIT = 1 << 56
LIMIT = 120+H*184*6
# Once the integral weight vanishes it remains zero for every larger score gap.
POWER = np.zeros(LIMIT+1, np.int64)
for distance in range(LIMIT+1):
    POWER[distance] = (UNIT << (6*distance))//65**distance
    if POWER[distance] == 0:
        break


def cohort(b):
    if b not in (176, 184):
        raise ValueError("unknown batch")
    index = np.arange(24+(b == 184), 64, 2)
    y = table("domainus-rsi-c14")[index//8, index % 8]
    pred = (index//8+index % 8+1) % 8
    return index[y != pred], y[y != pred], pred[y != pred]


def lottery(arm, b, count, stream):
    """Private credit, independent of the order of copies within each slate."""
    if arm in ("signed", "fresh", "signed75"):
        return np.ones((count, b), np.uint8)
    if arm in ("slate", "shuffle"):
        mask = np.repeat(stream.integers(H, size=(count, b//8), dtype=np.uint8) == 0, 8, axis=1)
        if arm == "shuffle":
            mask = stream.permuted(mask, axis=1)
    elif arm == "drop":
        mask = stream.integers(H, size=(count, b), dtype=np.uint8) == 0
    else:
        mask = stream.permuted(np.broadcast_to(np.arange(b) < b//H, (count, b)), axis=1)
    return H*mask.astype(np.uint8)


def grades(state, numerator, base, iid, stream):
    """Only counts enter the public score. Sorted copies use a deterministic pass prefix."""
    n, b = state.shape
    if iid:
        return stream.integers(base, size=state.shape) < np.take_along_axis(numerator, state, axis=1)
    slates = state.reshape(n, b//8, 8)
    slates.sort(axis=-1)
    ids = np.arange(n*b//8).reshape(n, -1, 1)*8+slates
    seen = np.bincount(ids.ravel(), minlength=n*b).reshape(slates.shape)
    yes = (seen*numerator[:, None, :]+stream.integers(base, size=slates.shape))//base
    cut = seen.cumsum(-1)-seen+yes
    return (np.arange(8) < np.take_along_axis(cut, slates, axis=2)).reshape(n, b)


def simulate(arm, b, count, stream):
    """Sample all eight decisions per slate and save the mark counts used in each update."""
    if arm not in ARMS:
        raise ValueError("unregistered simulation")
    ids, truth, additive = cohort(b)
    choose = stream.integers(len(ids), size=count)
    y, guess = truth[choose], additive[choose]
    initial = np.zeros((count, 8), np.int64)
    index = np.arange(count)
    initial[index, guess] = 75 if arm.endswith("75") else 120
    scores = initial.copy()
    hist = np.zeros((count, 6, 2, 16), np.int16)
    for step in range(1, 7):
        source = initial if arm == "static" else scores
        cuts = POWER[source.max(-1, keepdims=True)-source].cumsum(-1)
        u = stream.integers(0, cuts[:, -1:], size=(count, b))
        state = np.zeros(u.shape, np.uint8)
        for j in range(7):
            state += u >= cuts[:, j:j+1]
        base = 32*(step+5)
        numer = np.full((count, 8), step+5, dtype=int)
        numer[index, guess] = base//2 + 8
        numer[index, y] = base*7//8
        plus = grades(state, numer, base, arm.startswith("fresh"), stream)
        weights = lottery(arm, b, count, stream)
        flat = (index[:, None]*16+state+8*plus).ravel()
        hist[:, step-1, 0] = np.bincount(flat, minlength=count*16).reshape(count, 16)
        weighted = np.bincount(flat, weights=weights.ravel(), minlength=count*16).reshape(count, 16)
        hist[:, step-1, 1] = weighted
        scores += (weighted[:, 8:]-weighted[:, :8]).astype(np.int64)
    return dict(ids=ids[choose].astype(np.uint8), hist=hist, score=scores.astype(np.int16))


def outcomes(batch, b, arm):
    ids = batch["ids"]
    raw, credit = batch["hist"].astype(np.int64).transpose(2, 0, 1, 3)
    scores = batch["score"].astype(np.int64)
    guess = (ids//8+ids % 8+1) % 8
    truth = table("domainus-rsi-c14")[ids//8, ids % 8]
    index = np.arange(len(ids))
    target = (credit[:, :, 8:]-credit[:, :, :8]).sum(1)
    target[index, guess] += 75 if arm.endswith("75") else 120
    if not (np.array_equal(target, scores) and (raw.sum(-1) == b).all()
            and (raw >= 0).all() and (credit >= 0).all() and (credit <= H*raw).all()
            and (guess != truth).all() and np.isin(ids, cohort(b)[0]).all()):
        raise ArithmeticError("inconsistent path")
    if arm in ("signed", "signed75", "fresh"):
        if not np.array_equal(credit, raw):
            raise ArithmeticError("unit credit")
    elif (credit % H).any() or (arm in ("quota", "quota75", "fresh_quota", "static")
                               and (credit.sum(-1) != b).any()):
        raise ArithmeticError("invalid weighted count")
    w = POWER[scores.max(-1, keepdims=True)-scores]
    p = w[index, truth]/w.sum(-1)
    return {"mass": float(p.mean()), "lead": float((scores[index, truth] > scores[index, guess]).mean())}


def tolerance(m):
    if m <= 0:
        raise ValueError("empty error stratum")
    return sqrt(log(80/.0025)/(2*PATHS))+sqrt(log(80/.0075)/(2*m))+1e-8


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
                stats[key] = dict(**outcomes(f, b, arm), size=len(cohort(b)[0])*16)
    return dict(paths=PATHS, domain=DOMAIN, unit=UNIT, cells=stats, files=files,
                numpy=np.__version__, sources={name: sha(HERE/name) for name in
                    ("forecast.py", "law.py", "CYCLE14.md", "../exploration/task.py", "../policy.py",
                     "../records.py")})


def check():
    expected = load(HERE/"forecast.json")
    dest = HERE/"artifacts"/"c14"/"forecast"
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
        root = HERE/"artifacts"/"c14"
        root.mkdir(exist_ok=True, parents=True)
        result = forecast(root/"forecast")
        write(record, result)
    for name, cell in result["cells"].items():
        print(name, cell)
