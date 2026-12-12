"""Three-judge error dependence and search curves at a frozen neural checkpoint."""

from fractions import Fraction as F
from itertools import combinations
from math import comb, isqrt, prod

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
    first, second = slice(0, 64), slice(64, 128)
    halves = coded.reshape(-1, 64)
    hist = np.stack([np.bincount(r, minlength=32) for r in halves]).reshape(len(labels), 2, 4, 8)
    kept = np.stack([(yes & (labels == k)).reshape(-1, 2, 64).sum(2) for k in range(4)], axis=2)
    atoms, admitted = hist.sum(1).astype(np.uint8), kept.sum(1).astype(np.uint8)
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
                        first_atoms=hist[:, 0].astype(np.uint8), first_admitted=kept[:, 0].astype(np.uint8),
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
    """Approximate display check only. Registered decisions use the counts below."""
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


def correlation_lower(num, den2):
    """Exact when rational. Otherwise a directed lower bound within 10^-60."""
    if not den2:
        return None
    root = isqrt(den2)
    if root*root == den2:
        return F(num, root)
    scale = 10**60
    a = isqrt((num*scale)**2//den2)
    return F(a if num >= 0 else -a-1, scale)


def wrong_moments(votes, valid):
    n = int((~valid).sum())
    if n == 0:
        return None, None, None
    x, joint = events(votes, ~valid)
    i = x.sum(0).tolist()
    corr = []
    for (a, b), c in zip(PAIRS, joint.sum(0).tolist(), strict=True):
        term = correlation_lower(n*c-i[a]*i[b], i[a]*(n-i[a])*i[b]*(n-i[b]))
        corr.append(term)
    r = None if None in corr else sum(corr)/3-F(3, 10)
    triple = int(votes[~valid].all(1).sum())
    shared = F(triple, n)-5*F(prod(i), n**3)
    pieces = []
    for m, u, pairs in zip((~valid).sum(1).tolist(), x.tolist(), joint.tolist(), strict=True):
        if m > 1:
            pieces.append(F(m*sum(pairs)-sum(u[j]*u[k] for j, k in PAIRS), 3*m*(m-1)))
    covariance = sum(pieces)/len(pieces)-F(1, 500) if pieces else None
    return r, shared, covariance


def rank_contrasts(valid, scores):
    """Exact means of stored binary64 rank scores and labels, including first-maximum ties."""
    h, m = valid.shape
    order = np.argsort(-scores, kind="stable", axis=1)
    sorted_scores = np.take_along_axis(scores, order, 1).T.tolist()
    hits = np.take_along_axis(valid, order, 1).sum(0).tolist()
    score = decline = F(0)
    for j in range(m):
        diff = F(comb(m-1-j, 32-1), comb(m, 32))-F(comb(m-1-j, 64-1), comb(m, 64))
        decline += diff*hits[j]
        score -= diff*sum(map(F, sorted_scores[j]))
    return score/h-F(1, 200), decline/h


def registered(valid, prob, curves):
    corr, shared, within = wrong_moments(prob >= .50, valid)
    score, decline = rank_contrasts(valid, prob.mean(2))
    a, q, w = curves["rotated70"][64]
    native = curves["native70"][64][2]
    light8, light64 = (curves["native50"][n][2] for n in (8, 64))
    effects = dict(correlation=corr, shared=shared, within=within, score=score, decline=decline,
                loose=light8-F(1, 10), strict=F(1, 10)-w, safer=light64-w-F(1, 10),
                yield_margin=a-F(1, 50), lift=q-F(int(valid.sum()), valid.size), rotate=native-w)
    effects["yield"] = effects.pop("yield_margin")
    return effects
