"""Minimax binary admission under replicated, sometimes shared, ternary grades."""

from fractions import Fraction as F
from math import comb

from ..law import Channel

POS = F(29, 32)    # P(grade 1 | valid)
NEG = F(1, 8)      # P(grade 1 | wrong)
SHARED = F(1, 20)
TIE = F(31, 125)
DELTA = F(1, 10)
WIDTH = 64


def probability(mid, calls, threshold, duplicated=0, unanimous=1):
    """Admit at least threshold middle grades. Randomize only at perfect unanimity."""
    if type(calls) is not int or type(threshold) is not int or not 1 <= threshold <= calls:
        raise ValueError("require 1 <= threshold <= fixed number of calls")
    if not all(0 <= v <= 1 for v in (mid, duplicated, unanimous)):
        raise ValueError("panel probabilities must lie in [0,1]")
    mixed = sum(comb(calls, k) * mid**k * (1-mid)**(calls-k) for k in range(threshold, calls))
    all_mid = (1-duplicated)*mid**calls + duplicated*mid
    return (1-duplicated)*mixed + unanimous*all_mid


def make_channel(calls, threshold, duplicated=0, unanimous=1):
    def mass(x):
        return probability(x, calls, threshold, duplicated, unanimous)
    return Channel(0, mass(POS), 0, mass(NEG))


def worst_gap(v, n=WIDTH):
    return max(1-v.a, 1-(1-v.f)**n)


def best_power(calls, fp_budget):
    """Maximal power of any randomized test at d=7/24 in the independent experiment."""
    left, value = fp_budget, 0
    for k in range(calls, -1, -1):
        false = comb(calls, k)*NEG**k*(1-NEG)**(calls-k)
        true = comb(calls, k)*POS**k*(1-POS)**(calls-k)
        used = min(left, false)
        value += used * true / false
        left -= used
    return value


def shared_fn_bound(calls, f_upper):
    # At d=7/24 both non-middle grades have likelihood ratio 3/28 on the shared component.
    all_mid = (1-SHARED)*POS**calls + SHARED*POS
    lr = all_mid / (SHARED*NEG)
    if lr < (1-POS)/(1-NEG):
        raise ArithmeticError("wrong bound on likelihood ratio")
    return all_mid + SHARED*(1-POS) - f_upper*lr


def certificate():
    # b = 1 - (1-delta)^(1/64), upper-rounded for impossibility.
    f_upper = F(1646, 1_000_000)
    if 1-(1-f_upper)**64 <= DELTA:
        raise ArithmeticError("not an upper bound on admissible FPR")
    power = best_power(4, f_upper)
    if power >= 1-DELTA:
        raise ArithmeticError("four calls not excluded")
    small = make_channel(5, 4)
    if max(1-small.a, WIDTH*small.f) > DELTA:
        raise ArithmeticError("five-call witness")
    if not (worst_gap(make_channel(5, 4, F("0.00440891"))) < DELTA <
            worst_gap(make_channel(5, 4, F("0.00440892")))):
        raise ArithmeticError("shared-error breakpoint")
    lower = shared_fn_bound(24, f_upper)
    if lower <= DELTA:
        raise ArithmeticError("24 calls not excluded")
    robust = [make_channel(25, 14, r, TIE) for r in (F(0), SHARED)]
    if max(max(1-v.a, WIDTH*v.f) for v in robust) > DELTA:
        raise ArithmeticError("twenty-five call witness")
    return {"power_upper_4": str(power), "clean_fn_5": str(1-small.a), "clean_fp_5": str(small.f),
            "shared_fn_lower_24": str(lower),
            "robust_fn_25": str(1-min(v.a for v in robust)),
            "robust_fp_25": str(max(v.f for v in robust)),
            "critical_shared_probability_5": ["0.00440891", "0.00440892"]}


if __name__ == "__main__":
    import json
    print(json.dumps(certificate(), indent=2, sort_keys=True))
