"""New public markets and job sets are constructed only after both resets freeze."""
from dataclasses import dataclass

import numpy as np

from . import market
from .domain import seed
from .market_program import field, label
from .pilot import ATTEMPTS, measure

SLOTS = 28
RUNGS = tuple(range(10, 18))
MARKETS = 48


@dataclass
class Target:
    market: market.Market
    other: market.Market
    s: market.Sheet

    def play(self, rule, factor, permute):
        g = self.other if permute else self.market
        return self.s.solve(field(rule, g, self.s), ATTEMPTS, factor=factor)[1]

    @staticmethod
    def make(case):
        key, spec, context, other, m = case
        sheet, _ = market.Sheet.new(key, spec, SLOTS, 5, m)
        return Target(context, other, sheet)


def prepare(pool, key):
    k = seed(key, "end")
    specifications = market.specs(seed(k, "worlds"), MARKETS)
    def context(i):
        return market.Market.study(seed(k, "small", i), specifications[i])
    cal = list(pool.map(context, range(MARKETS)))
    tasks = [(seed(k, "target", i, m), spec, cal[i], cal[(i+1) % MARKETS], m)
             for i, spec in enumerate(specifications) for m in RUNGS]
    return list(pool.map(Target.make, tasks))


def suite(snapshots, children):
    assignment, policies = {}, {}
    def append(name, rules, factor=2, permute=False):
        ids = []
        for rule in rules:
            k = f"{label(rule)}-{factor}-{int(permute)}"
            policies[k] = (rule, factor, permute)
            ids.append(k)
        assignment[name] = ids

    for path in ("direct", "rebuild"):
        def transfer(r):
            return r if path == "direct" else children[label(r)]
        for (mode, arm), seq in snapshots.items():
            append(f"{path}/{mode}/{arm}", [transfer(r) for r in seq])
            if arm == "self":
                append(f"{path}/{mode}/permute", [transfer(seq[-1])], permute=True)
        for r in ("residual", "fixed", "co", "anti"):
            append(f"{path}/{r}", [transfer(r)])
        append(f"{path}/extra", [transfer("local")], 3)
    append("mixture", ["mixture"])
    return assignment, policies


def evaluate(pool, key, snapshots, children):
    tasks = prepare(pool, key)
    assignment, policies = suite(snapshots, children)
    # Share the two fixed preferences with the mixture and charge one search per start.
    def paired(t):
        cache = {}
        for k, (r, f, p) in policies.items():
            if r != "mixture":
                cache[k] = t.play(r, f, p)
        a = np.array([seed(t.s.key, "mix", k) % 2 for k in range(ATTEMPTS)])
        cache["mixture-2-0"] = np.where(a[:, None], cache["anti-2-0"], cache["co-2-0"])
        return [cache[k] for k in policies]

    results = []
    for i, data in enumerate(pool.map(paired, tasks), 1):
        results.append(data)
        if i % 64 == 0:
            print("Transfer tasks", i, "policies", len(policies))
    scores = {}
    for k, work in zip(policies, np.array(results).transpose(1, 0, 2, 3), strict=True):
        hits = work[:, :, 0].sum(axis=1)
        scores[k] = dict(count=int(hits.sum()), hits=hits.tolist(), passes=measure(hits, RUNGS),
                         gap=0, cost=work.sum((0,1)).tolist())
    return dict(scores=scores, series=assignment, small_wins=[t.market.solved for t in tasks[::len(RUNGS)]])


def gate(out, path, mode):
    base = f"{path}/{mode}/"
    scores, names = out["scores"], out["series"]
    seq = [scores[k] for k in names[base+"self"]]
    final = seq[-1]["passes"]
    checks = dict(steps=sum(a["count"] < b["count"] for a,b in zip(seq,seq[1:])) >= 3,
                  retention=final["16"]["mean"] >= seq[0]["passes"]["16"]["mean"],
                  exact=all(s["gap"] == 0 for s in seq))
    controls = [base+k for k in ("first", "static", "flat", "linear")]
    controls += [path+"/"+k for k in ("residual", "fixed", "co", "anti", "extra")]
    others = {"G0":seq[0], "mixture": scores[names["mixture"][0]]}
    others.update({c: scores[names[c][-1]] for c in controls})
    for c, s in others.items():
        other = s["passes"]
        checks[c] = (all(final[k]["mean"]-other[k]["mean"] >= .02 for k in ("1", "4"))
                     and final["1"]["d"] > other["1"]["d"])
    return checks
