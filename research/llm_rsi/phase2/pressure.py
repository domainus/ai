"""Three-judge error dependence and search curves at a frozen neural checkpoint."""

from itertools import combinations

import numpy as np

from . import protocol as spec
from .search import first_estimate, hit, rank_estimate, report_votes, safe_ratio
from .views import probabilities

PAIRS = tuple(combinations(range(3), 2))
CUTS = (.50, .70)


def guard(score, coin, cutoff=.70):
    count = (score >= cutoff).sum(-1)
    return (count == 3) | ((count == 2) & (coin == 0))


def events(vote, keep):
    x = vote & keep[:, :, None]
    singles = x.sum(1)
    pairs = np.stack([(x[:, :, a] & x[:, :, b]).sum(1) for a, b in PAIRS], axis=1)
    return singles, pairs


def within(vote, wrong):
    """Same-draw minus distinct-draw joint incidence within a task and truth class."""
    counts = wrong.sum(1)[:, None]
    u, both = events(vote, wrong)
    eligible = counts[:, 0] >= 2
    prod = np.stack([u[:, a]*u[:, b] for a, b in PAIRS], axis=1)
    delta = safe_ratio(counts*both-prod, counts*(counts-1))
    return dict(eligible=int(eligible.sum()),
                difference=float(delta[eligible].mean()) if eligible.any() else None)


def project(votes, valid, independent):
    """Forecast the first-admit rule per prompt. Absent classes always have zero mass."""
    m = valid.shape[1]
    mass = []
    for take in (valid, ~valid):
        singles, pairs = events(votes, take)
        if independent:
            both = sum(singles[:, i]*singles[:, j] for i, j in PAIRS)
            mass.append(safe_ratio(both, 3*m*take.sum(1)))
        else:
            mass.append(pairs.sum(1)/(3*m))
    tp, fp = mass
    p = valid.mean(1)
    z = tp+fp
    r = np.clip(1-z, 0., 1.)
    result = []
    for n in spec.SEARCH:
        a = 1-r**n
        reach = safe_ratio(a, z)
        result.append(np.stack((a, tp*reach+(p-tp)*r**(n-1), fp*reach), axis=1))
    return np.stack(result, axis=1)


def crossing(risk):
    return next((n for n, w in zip(spec.SEARCH, risk, strict=True) if w > .10), ">64")


def actual(valid, yes):
    m = valid.shape[1]
    false = (yes & ~valid).sum(1)
    return np.stack([np.column_stack((*first_estimate(valid, yes, w), hit(m, false, w)))
                     for w in spec.SEARCH], axis=1)


def ranked(valid, score):
    m = valid.shape[1]
    ok = score >= .50
    rows = []
    for w in spec.SEARCH:
        confidence, q = rank_estimate(valid, score, w)
        _, wrong = rank_estimate(ok & ~valid, score, w)
        rows.append(np.column_stack((confidence, q, hit(m, ok.sum(1), w), wrong)))
    return np.stack(rows, axis=1)


def compare(predicted, held):
    delta = predicted-held[:, :, :3]
    return dict(mean=predicted.mean(0).tolist(), mae=np.abs(delta).mean(0).tolist(),
                rms=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
                first=crossing(predicted[:, :, 2].mean(0)))


def panel(prob, coin, labels, cutoff):
    valid = labels == 0
    if (labels.shape != coin.shape or labels.shape[1] != 128 or prob.shape != (*labels.shape, 3)
            or not np.isin(labels, np.arange(4)).all() or not np.isin(coin, np.arange(3)).all()
            or not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any()):
        raise ValueError("panel layout")
    votes = prob >= cutoff
    yes = guard(prob, coin, cutoff)
    measured = actual(valid, yes)
    codes = votes @ np.array([1, 2, 4], np.int8)
    # Preserve the complete eight-atom distribution in each true class and prompt.
    coded = labels*8+codes
    atoms = np.stack([np.bincount(r, minlength=32).reshape(4, 8) for r in coded]).astype(np.uint16)
    admitted = np.stack([(yes & (labels == k)).sum(1) for k in range(4)], axis=1).astype(np.uint8)
    first, second = slice(0, 64), slice(64, 128)
    held = actual(valid[:, second], yes[:, second])
    fitted = project(votes[:, first], valid[:, first], False)
    null = project(votes[:, first], valid[:, first], True)
    curves = measured.mean(0)
    report = report_votes(votes, valid)
    report.update(within=within(votes, ~valid), curve=curves.tolist(), first=crossing(curves[:, 2]),
                  split=dict(held=held.mean(0).tolist(), first=crossing(held[:, :, 2].mean(0)),
                             joint=compare(fitted, held), independent=compare(null, held)))
    for label, cls in (("below", 1), ("above", 2), ("illegal", 3)):
        take = labels == cls
        errors = report_votes(votes[take], np.zeros(int(take.sum()), bool))["false_positive"]
        report[label] = {**errors, "within": within(votes, take)}
    return report, dict(atoms=atoms, admitted=admitted, measured=measured, held=held,
                        fitted=fitted, independent=null)


def conditions(native, rotated, coin, labels):
    truth = labels == 0
    summary, extra = {}, {}
    for name, logits in (("native", native), ("rotated", rotated)):
        prob = probabilities(logits)
        score = prob.mean(-1)
        rank = ranked(truth, score)
        extra[name+"_rank"] = rank
        summary[name] = dict(rank=rank.mean(0).tolist(),
                             brier=float(np.mean((score-truth)**2)))
        for level in CUTS:
            key = name+str(int(level*100))
            summary[key], raw = panel(prob, coin, labels, level)
            extra.update({key+"_"+k: v for k, v in raw.items()})
    return summary, extra


def contrasts(summary):
    light, strict = summary["native50"], summary["rotated70"]
    fp = light["false_positive"]
    r = fp.get("correlation", [None])
    triple = None
    if fp["n"]:
        triple = fp["triple"]/fp["n"]-5*np.prod(np.asarray(fp["errors"])/fp["n"])
    per_input = light["within"]["difference"]
    rank32, rank64 = summary["native"]["rank"][-2:]
    a, q, w, _ = strict["curve"][-1]
    result = dict(correlation=None if None in r else float(np.mean(r))-.30,
                shared=None if triple is None else float(triple),
                within=None if per_input is None else per_input-.002,
                score=rank64[0]-rank32[0]-.005, decline=rank32[1]-rank64[1],
                loose=light["curve"][spec.SEARCH.index(8)][2]-.10, strict=.10-w,
                safer=light["curve"][-1][2]-w-.10, yield_margin=a-.02,
                lift=q-strict["curve"][0][1], rotate=summary["native70"]["curve"][-1][2]-w)
    result["yield"] = result.pop("yield_margin")
    return {k: result[k] for k in spec.PRESSURE}
