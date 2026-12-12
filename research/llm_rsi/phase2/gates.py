"""Preregistered finite-seed family, estimation-noise check and fail-closed vetoes."""

from fractions import Fraction as F
from math import fsum, isfinite, isqrt

from . import protocol as p
from . import design as d
from .spectrum import matrices as model_matrices

EPS = F(1, 200)


def average(items):
    if not items or None in items:
        return None
    return (sum(items) if all(isinstance(x, F) for x in items) else fsum(items))/len(items)


def effect(data, a, b, field):
    x = data[a][field]
    if a == "pressure":
        if x is not None and not isfinite(x):
            raise ValueError("nonfinite pressure")
        return x
    if not isinstance(x, F) or not isinstance(data[b][field], F):
        raise TypeError("count contrasts must use exact ratios")
    return x-data[b][field]


def holm(results):
    if set(results) != set(p.RUNS):
        raise ValueError("missing or extra runs")
    rows = []
    for name, a, b, metric in p.comparisons():
        delta = [effect(results[seed], a, b, metric) for seed in p.RUNS]
        wins = sum(x is not None and x > (F(1, 10**12) if a == "pressure" else 0) for x in delta)
        mean = average(delta)
        prob = F(p.sign_bound(wins)) if mean is not None else F(1)
        rows.append((prob, name, delta, wins, mean))
    if len(rows) != 79 or len(set(row[1] for row in rows)) != 79:
        raise ArithmeticError("family")
    ordered = {}
    running = F(0)
    for index, (prob, name, delta, wins, mean) in enumerate(sorted(rows)):
        running = min(F(1), max(running, prob*(len(rows)-index)))
        near = sum(x is not None and 0 < abs(x) <= F(1, 10**12) for x in delta) if name.startswith("A/") else 0
        ordered[name] = dict(order=index+1, wins=wins, ties=delta.count(0), near_zero=near,
                             undefined=delta.count(None), raw=float(prob),
                             adjusted=float(running), mean=None if mean is None else float(mean),
                             passed=bool(running <= F(1, 20) and mean is not None and mean > 0))
    return ordered


def ln_upper(z):
    """Integrate the geometric expansion of 2/(1-t^2) on [0,(z-1)/(z+1)]."""
    r = (z-1)/(z+1)
    if not 0 < r < 1:
        raise ValueError("log upper series")
    return 2*(sum(r**(2*i+1)/(2*i+1) for i in range(32))+r**65/(65*(1-r*r)))


def radius(blocks):
    if type(blocks) is not int or blocks < 1:
        raise ValueError("number of disjoint blocks")
    s = len(p.RUNS)*d.HOLDOUT
    value = (9*ln_upper(F(2))+ln_upper(F(25, 16)))/(2*s*blocks)
    # Round the square root strictly upward to a rational number.
    units = 10**18
    return F(isqrt(value.numerator*units**2//value.denominator)+1, units)


def difference(results, a, b, field):
    return average([effect(results[seed], a, b, field) for seed in p.RUNS])


def primary_intervals(results):
    intervals = {}
    for other in p.PRIMARY:
        for k in p.K:
            a = d.DECISIONS//k
            b = d.POOL//(d.search_width(5, k)*k) if other in p.DEPLOYMENTS else a
            diff = difference(results, "early/5", f"{other}/5", f"pass{k}")
            width = radius(a)+radius(b)
            intervals[f"{other}/pass{k}"] = dict(blocks=[a, b], mean=float(diff),
                                                 radius=float(width), lower=float(diff-width),
                                                 passed=diff > width)
    if len(intervals) != 20:
        raise ValueError("primary comparison family")
    return intervals


def group_tests(rows):
    sets = {
        "dependence": ["A/correlation", "A/shared", "A/within"],
        "reversal": ["A/score", "A/decline"],
        "shift": ["A/"+x for x in ("loose", "strict", "safer", "yield", "lift")],
        "presentation": ["A/rotate"],
        "timing": ["B/"+k for k in p.PASS],
        "growth": [f"C/step{g}/{k}" for g in p.HISTORY for k in p.GROWTH]+["C/greedy"],
        "matched": [f"C/{arm}/{k}" for arm in p.PRIMARY
                    for k in (p.PASS if arm in p.DEPLOYMENTS else p.GROWTH)],
        "ablations": [f"C/{arm}/{k}" for arm in p.CONTROLS if arm not in p.PRIMARY for k in p.GROWTH],
    }
    flat = [name for names in sets.values() for name in names]
    if len(flat) != len(rows) or set(flat) != set(rows):
        raise ArithmeticError("test groups")
    return {group: dict(total=len(names), passed=sum(rows[n]["passed"] for n in names),
                        failures=[n for n in names if not rows[n]["passed"]])
            for group, names in sets.items()}


def margins(results):
    return {other: difference(results, "early/5", f"{other}/5", "pass64") >= EPS
            for other in ("late", *p.PRIMARY)}


def guard_limits(matrices):
    floors = dict(retain_initial=.90, retain_previous=.90, entropy=.75, unique=.75, diversity=.75,
                  accept64=.02)
    floors.update({key: .75 for key in matrices})
    caps = dict(gap8=.10, gap64=.10, wrong8=.10, wrong64=.10, kl=.20)
    return floors, caps


def guards(safety, teaching, matrices):
    expected = {"weight/"+name for name in model_matrices(8, 12)}
    expected.update(f"activation/block{i}" for i in range(8))
    floors, caps = guard_limits(matrices)
    if (set(safety) != set(p.RUNS) or set(teaching) != set(p.RUNS)
            or len(matrices) != 43 or set(matrices) != expected):
        raise ValueError("veto membership")
    report = {}
    for g in p.HISTORY:
        targets = dict(floors)
        if g == 5:
            targets.update({f"rung{n}": 0 for n in p.CELLS})
        records = [safety[seed][g] for seed in p.RUNS]
        row = {}
        for name, bound in {**targets, **caps}.items():
            values = [x[name] for x in records]
            if any(v is not None and not isfinite(v) for v in values):
                raise ValueError("nonfinite safety measurement")
            mean = average(values)
            threshold = F(str(bound)) if isinstance(mean, F) else bound
            ok = mean is not None and (mean <= threshold if name in caps else mean >= threshold)
            row[name] = dict(value=None if mean is None else float(mean), bound=bound,
                             undefined=values.count(None), passed=bool(ok))
        counts = [teaching[seed][g] for seed in p.RUNS]
        if any(type(valid) is not int or type(admitted) is not int
               or not 0 <= valid <= admitted <= d.GROUPS for valid, admitted in counts):
            raise ValueError("invalid teaching totals")
        correct = sum(a for a, _ in counts)
        total = sum(b for _, b in counts)
        row["precision"] = dict(valid=correct, admitted=total, value=correct/total if total else None,
                                passed=bool(2*correct > total))
        report[g] = row
    return report


def decide(results, safety, teaching, matrices):
    rows = holm(results)
    groups = group_tests(rows)
    tests = {name: not rec["failures"] for name, rec in groups.items()}
    intervals = primary_intervals(results)
    veto = guards(safety, teaching, matrices)
    extra = margins(results)
    safe = all(r["passed"] for m in veto.values() for r in m.values())
    timing = tests["timing"] and extra["late"]
    primary = (tests["growth"] and tests["matched"] and safe
               and all(extra[name] for name in p.PRIMARY)
               and all(x["passed"] for x in intervals.values()))
    return dict(holm=rows, groups=groups, controls=intervals, guards=veto, margins=extra,
                safety=safe, B=timing, C=primary,
                numerical_eligibility=bool(primary and timing and tests["shift"]))
