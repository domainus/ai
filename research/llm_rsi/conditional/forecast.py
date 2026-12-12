"""Preregistered public-student predictions on the forced extrapolation errors."""

from math import log, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..exploration.task import table
from ..policy import rng
from ..records import load, save, sha, write
from ..parity.forecast import grades, lottery
from ..parity.lottery import weights
from .credit import draw

HERE = Path(__file__).resolve().parent
DOMAIN = "c15-forecast"
PATHS = 32768
ARMS = ("down", "up", "symmetric", "signed", "quota", "switch", "down90", "up90",
        "signed90", "switch90", "static")
UNIT = 1 << 56
LIMIT = 180+184*6
POWER = np.array([(UNIT << (6*d))//65**d for d in range(LIMIT+1)], np.int64)


def cohort(b):
    if b not in (176, 184):
        raise ValueError("unknown batch")
    index = np.arange(24+(b == 184), 64, 2)
    y = table("domainus-rsi-c15")[index//8, index % 8]
    pred = (index//8+index % 8+1) % 8
    return index[y != pred], y[y != pred], pred[y != pred]


def simulate(arm, b, count, stream):
    """Sample all eight decisions per slate and save the mark counts used in each update."""
    if arm not in ARMS:
        raise ValueError("unregistered simulation")
    ids, truth, additive = cohort(b)
    choose = stream.integers(len(ids), size=count)
    y, guess = truth[choose], additive[choose]
    initial = np.zeros((count, 8), np.int64)
    index = np.arange(count)
    initial[index, guess] = 90 if arm.endswith("90") else 180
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
        plus = grades(state, numer, base, False, stream)
        flat = (index[:, None]*16+state+8*plus).ravel()
        raw = np.bincount(flat, minlength=count*16).reshape(count, 16)
        hist[:, step-1, 0] = raw
        if arm == "quota":
            mask = lottery("quota", b, count, stream)
            weighted = np.bincount(flat, weights=mask.ravel(), minlength=count*16).reshape(count, 16)
        else:
            weighted = raw.copy()
            if not arm.startswith("signed"):
                rule = "down" if arm == "static" else arm.removesuffix("90")
                y_delta, _ = draw(rule, raw[:, 8:], raw[:, :8], stream, scores)
                weighted[:, :8] -= y_delta
                weighted[:, 8:] += y_delta
        hist[:, step-1, 1] = weighted
        scores += (weighted[:, 8:]-weighted[:, :8]).astype(np.int64)
    return dict(ids=ids[choose].astype(np.uint8), hist=hist, score=scores.astype(np.int16))


def below_one_percent(scores, w, truth):
    """The difference 100*w[truth]-sum(w) changes by strictly between -8 and 100."""
    margin = 100*w[np.arange(len(w)), truth]-w.sum(-1)
    below = margin < 0
    for i in np.flatnonzero((margin > -100) & (margin < 8)):
        row = weights(scores[i])
        below[i] = 100*row[truth[i]] < sum(row)
    return below


def hit64(p):
    miss = 1-p
    for _ in range(6):
        miss = miss*miss
    return 1-miss


def outcomes(batch, b, arm):
    ids = batch["ids"]
    raw, credit = batch["hist"].astype(np.int64).transpose(2, 0, 1, 3)
    scores = batch["score"].astype(np.int64)
    guess = (ids//8+ids % 8+1) % 8
    truth = table("domainus-rsi-c15")[ids//8, ids % 8]
    index = np.arange(len(ids))
    target = (credit[:, :, 8:]-credit[:, :, :8]).sum(1)
    target[index, guess] += 90 if arm.endswith("90") else 180
    if not (np.array_equal(target, scores) and (raw.sum(-1) == b).all()
            and (raw >= 0).all() and (credit >= 0).all() and (credit <= (8 if arm == 'quota' else 2)*raw).all()
            and (guess != truth).all() and np.isin(ids, cohort(b)[0]).all()):
        raise ArithmeticError("inconsistent path")
    if arm.startswith("signed") and not np.array_equal(credit, raw):
        raise ArithmeticError("unit credit")
    if arm == "quota":
        if (credit % 8).any() or (credit.sum(-1) != b).any():
            raise ArithmeticError("quota totals")
    elif ((credit-raw).reshape(len(ids), 6, 2, 8).sum(2) != 0).any():
        raise ArithmeticError("group total")
    w = POWER[scores.max(-1, keepdims=True)-scores]
    p = w[index, truth]/w.sum(-1)
    return {"mass": float(p.mean()), "lead": float((scores[index, truth] > scores[index, guess]).mean()),
            "tail": float(below_one_percent(scores, w, truth).mean()), "hit64": float(hit64(p).mean())}


def tolerance(m):
    if m <= 0:
        raise ValueError("empty error stratum")
    return sqrt(log(176/.0025)/(2*PATHS))+sqrt(log(176/.0075)/(2*m))+1e-8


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
                    ("forecast.py", "credit.py", "CYCLE15.md", "../parity/forecast.py", "../parity/law.py",
                     "../parity/lottery.py", "../parity/design.py", "../exploration/task.py", "../policy.py",
                     "../records.py")})


def check():
    expected = load(HERE/"forecast.json")
    dest = HERE/"artifacts"/"c15"/"forecast"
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
        root = HERE/"artifacts"/"c15"
        root.mkdir(exist_ok=True, parents=True)
        result = forecast(root/"forecast")
        write(record, result)
    for name, cell in result["cells"].items():
        print(name, cell)
