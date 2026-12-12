"""Integer enclosures of two finite-horizon predictions, without Monte Carlo."""

from fractions import Fraction as Q
from itertools import islice
import json

import numpy as np

UNITS = 1 << 30
GRID = 65536
ORDERS = ("small", "large")
CASES = tuple((arm, order) for arm in ("equal", "weight", "invert") for order in ORDERS) + (("spread", "both"),)


def schedule(arm, order):
    if (arm, order) not in CASES:
        raise ValueError("unknown schedule")
    steps = []
    for m in (1, 2, 3):
        b = 4+2*m*m
        sizes = (b, b) if arm == "spread" else (1, 2*b-1)
        pressure = {"weight": (1, 6), "invert": (6, 1)}.get(arm, (Q(7, 2),)*2)
        pair = list(zip(sizes, pressure, strict=True))
        steps.extend(reversed(pair) if order == "large" else pair)
    return tuple(steps)


def coins(grid):
    """Floor the probabilities of each binary outcome separately."""
    bottom = (20*grid)**8
    reject = [(16*grid-j)**8 for j in range(grid+1)]
    kept = np.array([[UNITS*(bottom-z)//bottom, UNITS*z//bottom] for z in reject], dtype=np.int64)
    right = np.array([[UNITS*5*j//(4*grid+j), UNITS*4*(grid-j)//(4*grid+j)]
                      for j in range(grid+1)], dtype=np.int64)
    return kept.T.copy(), right.T.copy()


def binomials(pair, count):
    """Table[k, i] lower bounds 2^30 times Binomial(count, prob_i){k}."""
    yes, no = pair
    table = np.full((1, len(yes)), UNITS, dtype=np.int64)
    yield table
    for _ in range(count):
        following = np.zeros((len(table)+1, len(yes)), dtype=np.int64)
        following[1:] = table*yes
        following[:-1] += table*no
        table = following >> 30
        yield table


def transition(value, t, size, pressure, coins):
    """Lower bounds for p, 1-p, low-mass event, and its complement."""
    grid = value.shape[1]-1
    require_int = (value.dtype == np.int64 and value.shape == (4, grid+1)
                   and value.min() >= 0 and value.max() <= UNITS)
    if (not require_int or not 1 <= size <= 43 or not 1 <= t <= 6 or
            type(pressure) not in (int, Q) or pressure not in (1, 6, Q(7, 2))):
        raise ValueError("unregistered grid state or step")
    kept, right = coins
    mass = next(islice(binomials(kept, size), size, None))
    old = size*t*pressure.denominator
    scaled = pressure.numerator
    prior = old*np.arange(grid+1, dtype=np.int64)
    total = np.zeros_like(value)
    for k, success in enumerate(binomials(right, size)):
        denom = old+scaled*k
        num = prior[None]+scaled*grid*np.arange(k+1, dtype=np.int64)[:, None]
        down, up = num//denom, -((-num)//denom)
        prob = (success*mass[k]) >> 30
        # Round the state using monotonicity of the *exact* future functional.
        for j, indices in enumerate((down, up, up, down)):
            total[j] += np.einsum("ij,ij->j", prob, value[j, indices])
    if total.max() > UNITS**2 or total.min() < 0:
        raise ArithmeticError("kernel mass or overflow")
    return total >> 30


def table(steps, grid):
    if type(grid) is not int or grid < 8 or grid > 65536 or UNITS % grid or grid % 8:
        raise ValueError("use a power-of-two grid, 8 through 65536")
    samples = coins(grid)
    j = np.arange(grid+1, dtype=np.int64)
    value = np.stack((j*(UNITS//grid), UNITS-j*(UNITS//grid),
                      UNITS*(20*j < grid), UNITS*(20*j >= grid)))
    for t, (size, pressure) in reversed(list(enumerate(steps, start=1))):
        value = transition(value, t, size, pressure, samples)
    return value


def enclose(steps, grid=GRID):
    p, miss, low, high = (int(v) for v in table(steps, grid)[:, grid//8])
    if p+miss > UNITS or low+high > UNITS:
        raise ArithmeticError("inverted bounds")
    return {"mean": [p, UNITS-miss], "low": [low, UNITS-high]}


def predict(grid=GRID):
    bounds = {arm+"_"+order: enclose(schedule(arm, order), grid) for arm, order in CASES}
    max_width = max(b-a for row in bounds.values() for a, b in row.values())
    difference = [sum(bounds[f"equal_{o}"]["low"][i]-bounds[f"weight_{o}"]["low"][1-i]
                      for o in ORDERS) for i in (0, 1)]
    return {"grid": grid, "units": UNITS, "intervals": bounds, "max_width_units": max_width,
            "low_difference": {"interval": difference, "denominator": 2*UNITS},
            "precision_pass": max_width*100 <= UNITS, "margin_pass": 10*difference[0] >= UNITS}


if __name__ == "__main__":
    print(json.dumps(predict(), indent=2, sort_keys=True))
