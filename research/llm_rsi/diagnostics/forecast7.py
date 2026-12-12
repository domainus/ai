"""Preregistered pooled ordering checks only, without searching for unrequested crossings."""

import json

from .retries import misses, read


def evidence(left, right, power):
    x, y, den = misses(left.ravel(), right.ravel())
    total = 0
    minimum = None
    for a, b in zip(x, y):
        total += b**power-a**power
        minimum = total if minimum is None else min(total, minimum)
    # Python's arbitrary-precision integers are inexpensive for these fixed budgets.
    return {"first_power": power, "positive_prefixes": minimum > 0,
            "mean_sign": int(total > 0)-int(total < 0),
            "margin_0.15": 20*total >= 3*len(x)*den**power}


def forecast():
    values, digest = read("rotation", ("rotate", "flat", "gradient", "full_sft"))
    candidate, full = values["rotate"], values["full_sft"]
    early, second, late = [evidence(candidate, full, k) for k in (1, 2, 64)]
    # The exact test for p < 1/100 avoids any issue at a rounded decimal threshold.
    def tiny(x):
        ratios = (float(p).as_integer_ratio() for p in x.ravel())
        return sum(100*a < b for a, b in ratios)
    checks = {"loses_one": early["mean_sign"] < 0, "wins_two": second["mean_sign"] > 0,
              "positive_squared_prefixes": second["positive_prefixes"],
              "margin_64": late["margin_0.15"], "smaller_tail": 2*tiny(candidate) < tiny(full),
              "gradient": evidence(candidate, values["gradient"], 1)["positive_prefixes"],
              "flat_rotate": evidence(values["flat"], candidate, 1)["positive_prefixes"],
              "flat_sft": evidence(values["flat"], full, 1)["positive_prefixes"]}
    return {"summary_sha256": digest, "criteria": checks, "all": all(checks.values())}


if __name__ == "__main__":
    print(json.dumps(forecast(), sort_keys=True, indent=2))
