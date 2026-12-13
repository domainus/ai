"""Exact value of short proof interventions for independent finite ticket laws."""

from functools import cache
from itertools import permutations, product
from math import comb, prod
from fractions import Fraction as Q


def compare(rows, budget):
    if (len(rows) < 2 or type(budget) is not int or budget < 1
            or any(not row or any(type(t) is not int or t < 1 for t in row) for row in rows)):
        raise ValueError("positive integer tickets and budget")
    idx = tuple(range(len(rows)))
    initial = (0,)*len(idx)
    total = prod(map(len, rows))*comb(len(rows), 2)

    @cache
    def pending(i, a):
        return [t-a for t in rows[i] if t > a] if a >= 0 else [1]

    @cache
    def priority(i, a):
        costs = pending(i, a)
        return max((Q(sum(t <= h for t in costs), sum(min(h, t) for t in costs))
                    for h in set(costs) if a+h <= budget), default=Q())

    @cache
    def value(state, left, adaptive):
        todo = [i for i, a in enumerate(state) if a >= 0]
        if not left or not todo:
            return comb(state.count(-1), 2)*prod(len(pending(i, state[i])) for i in todo)
        if not adaptive:
            todo = [max(todo, key=lambda i: priority(i, state[i]))]
        best = 0
        for i in todo:
            a = state[i]
            costs = pending(i, a)
            finish = costs.count(1)
            def after(x):
                return value(state[:i]+(x,)+state[i+1:], left-1, adaptive)
            gain = finish*after(-1) if finish else 0
            if finish < len(costs):
                gain += after(a+1)
            best = max(best, gain)
        return best

    @cache
    def fixed(sequence, left):
        if not sequence or not left:
            return comb(len(idx)-len(sequence), 2)*prod(len(rows[i]) for i in sequence)
        timeout = fixed(sequence, 0)//len(rows[sequence[0]])
        return sum(fixed(sequence[1:], left-t) if t <= left else timeout
                   for t in rows[sequence[0]])

    def hits(cost):
        used = 0
        for k, t in enumerate(sorted(cost)):
            used += t
            if used > budget:
                return k
        return len(cost)

    result = dict(denominator=total, adaptive=value(initial, budget, True),
                  rate=value(initial, budget, False), given=fixed(idx, budget),
                  best_order=max(fixed(r, budget) for r in permutations(idx)),
                  revealed=sum(comb(hits(c), 2) for c in product(*rows)))
    if not (0 <= result["given"] <= result["best_order"] <= result["adaptive"]
            <= result["revealed"] <= total and 0 <= result["rate"] <= result["adaptive"]):
        raise ArithmeticError("information bounds")
    return result
