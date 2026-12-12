"""The ordering changes first-pass truth. The binomial support calculation is unchanged."""

import json

import numpy as np

from ..conflict.finite import BATCHES, GRID, UNITS, coefficients, enclose, evaluate
from .law import ROUTES, polynomial


def coins(route, grid):
    f, yes, _ = polynomial(route)
    fn, fd = coefficients(f, grid)
    tn, td = coefficients(yes, grid)
    output = np.empty((4, grid+1), np.int64)
    for j in range(grid+1):
        a = evaluate(fn, j)
        u, v = evaluate(tn, j)*fd, a*td
        if not 0 < a <= fd or not 0 <= u <= v:
            raise ArithmeticError("invalid kernel")
        output[:, j] = (a*UNITS//fd, (fd-a)*UNITS//fd, u*UNITS//v, (v-u)*UNITS//v)
    return output[:2], output[2:]


def predict(grid=GRID):
    cells = {}
    for route in ROUTES:
        pair = coins(route, grid)
        for batch in BATCHES:
            cells[f"{route}_{batch}"] = enclose(grid, pair, batch)
    width = max(b-a for row in cells.values() for a, b in row.values())
    return dict(grid=grid, units=UNITS, cells=cells, max_width_units=width, precise=500*width <= UNITS)


if __name__ == "__main__":
    print(json.dumps(predict(), sort_keys=True, indent=2))
