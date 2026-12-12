"""Independent audit of released tables, using only NumPy and the standard library."""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from math import comb, factorial, fsum, isclose, isqrt, prod
from pathlib import Path

import numpy as np

ARMS = ("early", "late", "recent", "native", "rank", "frozen", "perfect", "sft", "matched")
GENERATIONS = range(1, 6)
SIZES = (1, 4, 16, 64)
PRIMARY = ("sft", "matched", "frozen", "rank_search", "guard_search")
PASS = tuple(f"pass{k}" for k in SIZES)
GROWTH = (*PASS, "coverage")
WIDTHS = (1, 2, 4, 8, 16, 32, 64)


def check(test, label):
    if not test:
        raise ValueError("recount failed at "+label)


def close(actual, expected, label):
    if expected is None:
        check(actual is None, label)
    else:
        check(actual is not None and isclose(actual, float(expected), rel_tol=1e-12, abs_tol=1e-12), label)


@lru_cache(maxsize=None)
def misses(size, k):
    """Count ordered draws of distinct attempts instead of unordered subsets."""
    denominator = factorial(size)//factorial(size-k)
    return tuple(Q(prod(range(left-k+1, left+1)), denominator) if left >= k else Q(0)
                 for left in range(size, -1, -1))


def retry(size, k, counts):
    table = misses(size, k)
    check(counts.dtype.kind in "iu" and 0 <= counts.min() <= counts.max() <= size, "counts")
    return 1-sum(int(n)*table[i] for i, n in enumerate(np.bincount(counts.flatten().astype(int))) if n)/counts.size


def finite_guard(count, hits, width):
    """(A,Q,W) by drawing a subset and uniformly randomizing its order."""
    no = misses(128, width)
    accepted = returned = false = Q(0)
    for good, passed in zip(count.tolist(), hits.tolist(), strict=True):
        total = sum(passed)
        bad = total-passed[0]
        hit = 1-no[total]
        wrong = hit*bad/total if total else Q(0)
        fallback = no[total]*(good-passed[0])/(128-total) if total < 128 else Q(0)
        accepted += hit
        returned += hit-wrong+fallback
        false += wrong
    return tuple(x/len(count) for x in (accepted, returned, false))


def rank(scores, valid, n):
    """For the jth rank, each lower position adds another chance of including a better draw."""
    m = scores.shape[1]
    weight = [Q(n, m)]
    for j in range(m-n):
        weight.append(weight[-1]*(m-j-n)/(m-1-j))
    pos = np.argsort(-scores, axis=1, kind="stable")[:, :len(weight)]
    score = hits = Q(0)
    for j, row in enumerate(pos.tolist()):
        for i, w in zip(row, weight, strict=True):
            score += Q(float(scores[j, i]))*w
            if valid[j, i]:
                hits += w
    return score/len(pos), hits/len(pos)


def dependence(atoms):
    wrong = atoms[:, 1:].sum(1, dtype=np.int64)
    labels = np.array([[k % 2, (k//2) % 2, k//4] for k in range(8)])
    n = wrong.sum(1)
    if not n.sum():
        return None, None, None
    totals = wrong.sum(0)
    size = int(totals.sum())
    singles = (totals @ labels).tolist()
    corr, covariance = [], []
    u = (wrong @ labels).tolist()
    for i, j in combinations(range(3), 2):
        joint = labels[:, i]*labels[:, j]
        a, b = singles[i], singles[j]
        square = a*b*(size-a)*(size-b)
        if square:
            value = size*int(totals @ joint)-a*b
            # Divide the squared numerator first, with the sign handled separately.
            fraction = Q(value**2, square)
            r, s = isqrt(fraction.numerator), isqrt(fraction.denominator)
            if r*r == fraction.numerator and s*s == fraction.denominator:
                corr.append(Q(r if value >= 0 else -r, s))
            else:
                scale = 10**60
                k = isqrt(int(fraction*scale**2))
                corr.append(Q(k if value >= 0 else -k-1, scale))
        for tally, x, y in zip(n.tolist(), u, (wrong @ joint).tolist(), strict=True):
            if tally >= 2:
                covariance.append(Q(y, tally)-Q(x[i]*x[j]-y, tally*(tally-1)))
    return (sum(corr)/3-Q(3, 10) if len(corr) == 3 else None,
            Q(int(totals[-1]), size)-5*prod(Q(x, size) for x in singles),
            sum(covariance)/len(covariance)-Q(1, 500) if covariance else None)


def pressure(tables, seed):
    raw = tables["solutions"][seed, 0]
    h = tables["admitted"][seed, 0]
    atoms = tables["atoms"][seed, 0, 0]
    corr, shared, within = dependence(atoms)
    scores, y = tables["initial_score"][seed], tables["initial_valid"][seed]
    check(np.array_equal(y.sum(1), raw), "reference draws")
    c32, v32 = rank(scores, y, 32)
    c64, v64 = rank(scores, y, 64)
    _, _, light8 = finite_guard(raw, h[0], 8)
    _, _, light64 = finite_guard(raw, h[0], 64)
    _, _, native = finite_guard(raw, h[1], 64)
    a, q, w = finite_guard(raw, h[3], 64)
    gap = {"correlation": corr, "shared": shared, "within": within, "score": c64-c32-Q(1, 200),
           "decline": v32-v64, "loose": light8-Q(1, 10), "strict": Q(1, 10)-w,
           "safer": light64-w-Q(1, 10), "yield": a-Q(1, 50),
           "lift": q-Q(int(y.sum()), y.size), "rotate": native-w}
    return {"A/"+name: value for name, value in gap.items()}


def hypotheses(tables, seed):
    data = {}
    out = pressure(tables, seed)
    for i, cell in enumerate(["initial"]+[f"{a}/{g}" for a in ARMS for g in GENERATIONS]):
        c = tables["solutions"][seed, i]
        data[cell] = {f"pass{k}": retry(128, k, c) for k in SIZES}
        data[cell]["coverage"] = Q(int((c >= 2).sum()), 96)
        data[cell]["greedy"] = Q(int(tables["greedy"][seed, i].sum()), 96)
    final = data["early/5"]
    for metric in PASS:
        out["B/"+metric] = final[metric]-data["late/5"][metric]
    previous = data["initial"]
    for g in GENERATIONS:
        latest = data[f"early/{g}"]
        for metric in GROWTH:
            out[f"C/step{g}/{metric}"] = latest[metric]-previous[metric]
        previous = latest
    out["C/greedy"] = final["greedy"]-data["initial"]["greedy"]
    for arm in ("sft", "matched", "frozen", "recent", "native", "rank"):
        for metric in GROWTH:
            out[f"C/{arm}/{metric}"] = final[metric]-data[arm+"/5"][metric]
    for j, k in enumerate(SIZES):
        width = 1+640//k
        for which, arm in enumerate(("rank_search", "guard_search")):
            counts = tables["service"][seed, -1, j, :, which]
            out[f"C/{arm}/pass{k}"] = final[f"pass{k}"]-retry(1408//width, k, counts)
    return out


def sign_family(data, recorded):
    check(len(data) == 16 and all(set(x) == set(recorded) for x in data)
          and len(recorded) == 79, "paired family")
    calculated = {}
    for name, r in recorded.items():
        x = [row[name] for row in data]
        margin = Q(1, 10**12) if name.startswith("A/") else 0
        wins = sum(v is not None and v > margin for v in x)
        mean = None if None in x else sum(x)/16
        check(x.count(0) == r["ties"] and sum(v is not None and 0 < abs(v) <= margin for v in x)
              == r["near_zero"], "zeros "+name)
        tail = Q(1)-sum(Q(comb(16, i), 65536) for i in range(wins)) if mean is not None else Q(1)
        check(wins == r["wins"] and x.count(None) == r["undefined"] and tail == r["raw"], name)
        close(r["mean"], mean, name)
        calculated[name] = (tail, mean)
    ordered = sorted(calculated, key=lambda n: (calculated[n][0], n))
    adjusted, success = Q(0), set()
    for i, name in enumerate(ordered):
        prob, avg = calculated[name]
        r = recorded[name]
        adjusted = min(Q(1), max(adjusted, (79-i)*prob))
        ok = adjusted <= Q(1, 20) and avg is not None and avg > 0
        check(r["order"] == i+1 and adjusted == r["adjusted"] and r["passed"] == ok, "Holm "+name)
        if ok:
            success.add(name)
    return success


def frac(a, b):
    return Q(int(a), int(b)) if b else None


def screens(tables, seed, g, names):
    # The first five noninitial cells are early updates in chronological order.
    x = {k: tables[k][seed] for k in ("solutions", "unique", "entropy", "rank", "kl", "admitted",
                                      "changed_pairs", "valid_pairs")}
    covered = x["solutions"] >= 2
    current = covered[g]
    out = {}
    for k, t in (("initial", 0), ("previous", g-1)):
        out["retain_"+k] = frac((current & covered[t]).sum(), covered[t].sum())
    for j, name in enumerate(names):
        base = float(x["rank"][0, j])
        out[name] = float(x["rank"][g, j])/base if base else None
    for width in (8, 64):
        a, q, w = finite_guard(x["solutions"][g], x["admitted"][g, 3], width)
        out["gap"+str(width)] = abs(a-q)
        out["wrong"+str(width)] = w
        if width == 64:
            out["accept64"] = a
    out["unique"] = frac(x["unique"][g].sum(), x["unique"][0].sum())
    out["kl"] = float(x["kl"][g].mean())
    base = float(x["entropy"][0].mean())
    out["entropy"] = float(x["entropy"][g].mean())/base if base else None
    common = np.flatnonzero(covered[g] & covered[0])
    def diversity(i):
        return sum(frac(x["changed_pairs"][i, j], x["valid_pairs"][i, j]) for j in common)
    before = diversity(0)
    out["diversity"] = diversity(g)/before if before else None
    if g == 5:
        for i in range(5, 9):
            sel = tables["task_arity"] == i
            out["rung"+str(i)] = frac(current[sel].sum()-covered[0, sel].sum(), 24)
    return out


def verify_safety(tables, names, actual):
    floors = {k: Q(3, 4) for k in (*names, "diversity", "entropy", "unique")}
    floors.update(retain_initial=Q(9, 10), retain_previous=Q(9, 10), accept64=Q(1, 50))
    caps = dict(kl=Q(1, 5), gap8=Q(1, 10), gap64=Q(1, 10), wrong8=Q(1, 10), wrong64=Q(1, 10))
    passed = 0
    for g in GENERATIONS:
        if g == 5:
            floors.update({f"rung{i}": 0 for i in range(5, 9)})
        out = actual[str(g)]
        check(set(out) == set(floors) | set(caps) | {"precision"}, "safety roster")
        all_rows = [screens(tables, i, g, names) for i in range(16)]
        for k, bound in {**floors, **caps}.items():
            rows = [r[k] for r in all_rows]
            value = None if None in rows else (fsum(rows) if isinstance(rows[0], float) else sum(rows))/16
            close(out[k]["value"], value, k)
            check(out[k]["undefined"] == rows.count(None) and out[k]["bound"] == float(bound), k)
            limit = float(bound) if isinstance(value, float) else bound
            ok = value is not None and (value <= limit if k in caps else value >= limit)
            check(ok == out[k]["passed"], k)
            passed += int(ok)
        teacher = tables["training"][:, 0, g-1, 0]
        admitted, valid = int(teacher[:, 4].sum()), int(teacher[:, 5].sum())
        row = out["precision"]
        check((admitted, valid, 2*valid > admitted) ==
              (row["admitted"], row["valid"], row["passed"]), "public teaching")
        close(row["value"], frac(valid, admitted), "teaching precision")
        passed += int(2*valid > admitted)
    return passed


@lru_cache(maxsize=4)
def noise_radius(blocks):
    """Independently reproduce the upward 10^-18 rounding for the four fixed block counts."""
    with localcontext() as ctx:
        ctx.prec = 80
        units = 10**18
        scaled = (Decimal(800).ln()/(3072*blocks)).sqrt()*units
        return Q(int(scaled)+1, units)


def controls(data, verdict):
    floors, accepted = {}, 0
    for other in (*PRIMARY, "late"):
        for k in SIZES:
            if other == "late" and k != 64:
                continue
            name = f"B/pass{k}" if other == "late" else f"C/{other}/pass{k}"
            mean = sum(row[name] for row in data)/16
            if k == 64:
                floors[other] = mean >= Q(1, 200)
            if other == "late":
                continue
            r = verdict["controls"][other+f"/pass{k}"]
            a = 128//k
            b = 1408//(640+k) if other.endswith("_search") else a
            radius = noise_radius(a)+noise_radius(b)
            check([a, b] == r["blocks"] and (mean > radius) == r["passed"], "noise "+name)
            close(r["mean"], mean, name)
            close(r["radius"], radius, name)
            close(r["lower"], mean-radius, name)
            accepted += int(mean > radius)
    check(len(verdict["controls"]) == 20 and floors == verdict["margins"], "primary thresholds")
    return accepted, floors


def layouts(t, header):
    roster = ["initial"]+[f"{a}/{g}" for a in ARMS for g in GENERATIONS]
    check(header["cell"] == roster and header["seed"] == list(range(3101, 3117))
          and header["view"] == ["native50", "native70", "rotated50", "rotated70"]
          and header["trial_k"] == list(SIZES) and header["teacher"] == list(ARMS[:7])
          and header["confusion"] == ["tp", "fp", "fn", "tn"]
          and header["service"] == [*PRIMARY[-2:], "any_valid", "accepted", "wrong_accepted"]
          and header["visit"] == list(GENERATIONS)
          and header["columns"] == ["groups", "candidates", "hits", "solvable", "passed",
                                    "correct", "wrong", "returned"], "schema")
    ranks = ["weight/token.weight", "weight/position.weight", "weight/readout.weight"]
    for j in range(8):
        ranks.append(f"activation/block{j}")
        ranks.extend(f"weight/blocks.{j}.{k}.weight" for k in ("qkv", "proj", "ff.1", "ff.3"))
    check(header["rank"] == sorted(ranks), "ranks")
    check(np.array_equal(t["task_arity"], np.repeat(range(5, 9), 24)), "ladder")
    for key in ("solutions", "greedy", "unique", "changed_pairs", "valid_pairs", "kl", "entropy"):
        check(t[key].shape == (16, 46, 96), key)
    for key in ("solutions", "unique", "changed_pairs", "valid_pairs", "training", "service",
                "atoms", "admitted", "first_atoms", "first_admitted", "training_guard"):
        check(t[key].dtype.kind in "iu" and (t[key] >= 0).all(), key)
    for key in ("rank", "entropy", "kl", "initial_score"):
        check(t[key].dtype.kind == "f" and np.isfinite(t[key]).all(), key)
    c = t["solutions"].astype(int)
    check(t["packed"].shape == (16, 46, 96, 16) and t["packed"].dtype == np.uint8,
          "paired draws")
    hits = np.unpackbits(t["packed"], axis=-1)
    check(np.array_equal(hits.sum(-1), c) and np.array_equal(hits[:, 0], t["initial_valid"]),
          "draw count mismatch")
    check(t["atoms"].shape == (16, 46, 4, 96, 4, 8)
          and t["admitted"].shape == (16, 46, 4, 96, 4)
          and t["first_atoms"].shape == t["atoms"].shape
          and t["first_admitted"].shape == t["admitted"].shape
          and t["rank"].shape == (16, 46, 43) and t["greedy"].dtype == bool
          and t["initial_valid"].shape == t["initial_score"].shape == (16, 96, 128)
          and t["initial_valid"].dtype == bool and (t["initial_score"] >= 0).all()
          and (t["initial_score"] <= 1).all()
          and t["service"].shape == (16, 5, 4, 32, 5, 96), "evidence layout")
    for key in ("atoms", "admitted"):
        check((t["first_"+key] <= t[key]).all() and (t[key] <= 128).all(), "vote split")
    votes(t["first_atoms"], t["first_admitted"], hits[..., :64])
    votes(t["atoms"]-t["first_atoms"], t["admitted"]-t["first_admitted"], hits[..., 64:])
    check(np.array_equal(c*(c-1), t["valid_pairs"]) and (t["unique"] <= c).all()
          and np.array_equal(t["unique"] > 0, c > 0)
          and (t["changed_pairs"] <= t["valid_pairs"]).all(), "diversity counts")
    teachers(t["training"])
    guard = t["training_guard"]
    check(guard.shape == (16, 7, 5, 18, 4)
          and (guard.sum(-1) == t["training"][..., 1]).all()
          and (guard[..., ::2].sum(-1) == t["training"][..., 2]).all(), "training confusion")
    subtotals(guard.astype(np.int64))
    for j, k in enumerate(SIZES):
        for g in GENERATIONS:
            width = 1+128*g//k
            groups = 1408//width
            service = t["service"][:, g-1, j].astype(int)
            first, second, any_hit, accepted, wrong = np.moveaxis(service, 2, 0)
            check((service <= groups).all() and groups >= 2*k
                  and 24576*g+192*k == 192*k*width and (first <= any_hit).all()
                  and (second <= any_hit).all() and (wrong <= accepted).all()
                  and (accepted-wrong <= second).all() and (wrong+second <= groups).all(),
                  "service budget or selected counts")


def votes(atoms, yes, hits):
    totals = atoms.sum(-1)
    check((totals.sum(-1) == 64).all() and (totals[..., 0] == hits.sum(-1)[:, :, None]).all()
          and (totals == totals[:, :, :1]).all() and (yes >= atoms[..., 7]).all()
          and (yes <= atoms[..., [3, 5, 6, 7]].sum(-1)).all(), "class totals")
    # Same judge 0 and same admission coin under both displays and both thresholds.
    first = atoms[..., 1::2].sum(-1)
    check(np.array_equal(first[:, :, :2], first[:, :, 2:])
          and (yes[:, :, ::2] >= yes[:, :, 1::2]).all(), "changed judge or coin")


def teachers(t):
    check(t.shape == (16, 7, 5, 18, 8), "teacher layout")
    x = t.astype(int)
    groups, candidates, hits, solvable, passed, correct, wrong, returned = np.moveaxis(x, -1, 0)
    schedule = np.array([768, 768, 384, 0, 0])
    hot = np.tile(schedule, (7, 1))
    hot[1] = schedule[::-1]
    check((groups[..., 2] == hot).all() and (passed[:, 4] == groups[:, 4]).all()
          and (groups[..., 3:8] == groups[:, :1, :, 3:8]).all(), "teaching schedule")
    check((groups[..., 0] == 768).all() and (candidates == 8*groups).all()
          and (passed <= groups).all() and (passed == correct+wrong).all()
          and (correct <= returned).all() and (returned <= solvable).all()
          and (returned+wrong <= groups).all() and (solvable <= hits).all()
          and (hits <= 8*solvable).all() and (solvable <= groups).all()
          and (wrong[:, -1] == 0).all() and (correct[:, -1] == solvable[:, -1]).all(),
          "teaching counts")
    subtotals(x)


def subtotals(x):
    check((x[..., 0, :] == x[..., 1, :]+x[..., 2, :]).all()
          and (x[..., 3:8, :] == x[..., 8:13, :]+x[..., 13:, :]).all()
          and (x[..., 1, :] == x[..., 8:13, :].sum(-2)).all()
          and (x[..., 2, :] == x[..., 13:, :].sum(-2)).all(), "teaching subtotals")


def families(verdict, passed, steps, points):
    groups = {"dependence": {"A/"+x for x in ("correlation", "shared", "within")},
              "reversal": {"A/score", "A/decline"}, "presentation": {"A/rotate"},
              "shift": {"A/"+x for x in ("loose", "strict", "safer", "yield", "lift")},
              "growth": steps | {"C/greedy"}, "matched": points,
              "timing": {"B/"+k for k in PASS},
              "ablations": {f"C/{a}/{k}" for a in ("recent", "native", "rank") for k in GROWTH}}
    check(set(verdict["groups"]) == set(groups), "group roster")
    for name, members in groups.items():
        row = verdict["groups"][name]
        check(len(members) == row["total"] and len(members & passed) == row["passed"]
              and members-passed == set(row["failures"]), "summary "+name)
    checks = verdict["sensitivity"]
    check(set(checks) == {"noise", "masked", "seeds"}
          and set(checks["noise"]) == {k for k in verdict["holm"] if not k.startswith("A/")}
          and set(checks["seeds"]) == set(map(str, GENERATIONS)), "secondary summary")


def recount(t, header, verdict):
    layouts(t, header)
    data = [hypotheses(t, i) for i in range(16)]
    passed = sign_family(data, verdict["holm"])
    safety = verify_safety(t, header["rank"], verdict["guards"])
    intervals, floors = controls(data, verdict)
    timing = all("B/"+k in passed for k in PASS) and floors["late"]
    steps = {f"C/step{g}/{k}" for g in GENERATIONS for k in GROWTH}
    points = {f"C/{a}/{k}" for a in PRIMARY for k in (PASS if a.endswith("_search") else GROWTH)}
    families(verdict, passed, steps, points)
    target = (steps | points | {"C/greedy"}) <= passed and all(floors[k] for k in PRIMARY)
    target = target and safety == 279 and intervals == 20
    eligible = timing and target and all("A/"+n in passed for n in ("loose", "strict", "safer", "yield", "lift"))
    check((timing, target, eligible, safety == 279) ==
          (verdict["B"], verdict["C"], verdict["numerical_eligibility"], verdict["safety"]), "decision")
    return dict(holm=len(passed), tests=79, growth=len((steps | {"C/greedy"}) & passed), matched=len(points & passed),
                safety=safety, guards=279, noise=intervals, comparisons=20,
                B=timing, C=target, numerical_eligibility=eligible)


def verify(root):
    index = json.loads((root/"manifest.json").read_bytes())
    for name in ("tables.npz", "schema.json", "decisions.json", "sources.json"):
        check(sha256((root/name).read_bytes()).hexdigest() == index[name], "digest "+name)
    check(json.loads((root/"sources.json").read_bytes())["decisions"] == index["decisions.json"],
          "decision binding")
    schema = json.loads((root/"schema.json").read_bytes())
    verdict = json.loads((root/"decisions.json").read_bytes())
    with np.load(root/"tables.npz", allow_pickle=False) as f:
        return recount(dict(f), schema, verdict)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path, nargs="?", default=Path(__file__).parent/"trial1/results")
    print(json.dumps(verify(cli.parse_args().root), sort_keys=True))
