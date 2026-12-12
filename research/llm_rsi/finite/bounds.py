"""Rigorous finite-horizon bounds by monotone state rounding and integer backward induction."""

import argparse
from fractions import Fraction as F
import json
from math import comb

import numpy as np

from ..certificate import LOW, on_line
from ..law import step

SCALE = 1 << 30
PREFIXES = (0, 2, 3, 5, 10)


def binomial_table(m, bits):
    """Floor each mass separately, never renormalize. Discarded mass only weakens the bound."""
    if type(m) is not int or type(bits) is not int or not (1 <= m <= 128 and 1 <= bits <= 17):
        raise ValueError("grid sizes outside certified integer implementation")
    size = 1 << bits
    weights = np.empty((size + 1, m + 1), np.int64)
    coefficients = [comb(m, j) for j in range(m + 1)]
    for i in range(size + 1):
        x = [1]
        y = [1]
        for _ in range(m):
            x.append(x[-1] * i)
            y.append(y[-1] * (size - i))
        weights[i] = [a * b * c * SCALE >> (bits * m)
                      for a, b, c in zip(coefficients, x, reversed(y))]
    slack = SCALE - weights.sum(axis=1)
    if slack.min() < 0 or slack.max() > m:
        raise ArithmeticError("invalid binomial rounding")
    return weights


def q_indices(i, j, grid, m, size):
    """Exact ranked/capped win probabilities at (i/grid, j/m), quantized outwards."""
    # U and R in THEORY.md have the same denominator D on this grid.
    D = 32 * m * grid
    u = D - m * i - (12 * m - 8 * j) * (grid - i)
    r = D - 30 * m * i - (16 * m - 8 * j) * (grid - i)
    den = 32 * grid * D**7
    d8, u8, r8 = D**8, u**8, r**8
    top = (d8 - u8) // (D - u)
    mid = (u8 - r8) // (u - r)
    positive = (d8 - r8) // (D - r)
    low = 2 * r**7
    rank = size * i * (top + 29 * mid + low)
    cap = size * i * (30 * positive + low)
    return rank // den, -(-rank // den), cap // den, -(-cap // den)


def dot_floor(weights, state):
    # Each nonnegative dot product <= SCALE**2 = 2**60, including partial sums.
    return np.einsum("ijk,ik->ij", weights, state, optimize=False) // SCALE


def apply(value, kernel, indices, weights):
    out = np.empty_like(value)
    j = np.arange(value.shape[1])
    for start in range(0, len(value), 128):
        rows = slice(start, start + 128)
        future = value[indices[rows], j]
        out[rows] = dot_floor(weights[kernel[rows]], future)
    return out


def first_step(value, weights, m, grid, p, *, high, cap):
    """Handle the initial fixed point before y lies on the empirical grid."""
    q = step(p, on_line(p), cap=cap)[1]
    sign = -1 if high else 1

    def outward(x):
        return sign * ((sign * x) // 1)

    row = weights[outward(q * (len(weights) - 1))]
    i = [outward(grid * (6 + 20 * F(k, m) + 13 * p) / 39) for k in range(m + 1)]
    return int(row @ value[i, np.arange(m + 1)]) // SCALE


def enclose(m=64, grid=4096, bits=14, horizon=10, prefixes=PREFIXES, initial=LOW):
    """Lower bound on success and lower bound on its complement under the same policy."""
    if any(type(x) is not int for x in (m, grid, bits, horizon, *prefixes)):
        raise TypeError("kernel dimensions require native integers")
    if (len(initial) != 2 or not all(isinstance(x, F) for x in initial) or
            not F(3, 13) <= initial[0] <= initial[1] <= 1):
        raise ValueError("require rational initial bracket on the equilibrium line")
    if not (2 <= grid <= 65536 and 1 <= horizon <= 100 and
            all(0 <= n <= horizon for n in prefixes)):
        raise ValueError("invalid horizon or policy")
    weights = binomial_table(m, bits)
    cells = (q_indices(i, j, grid, m, 1 << bits)
             for i in range(grid + 1) for j in range(m + 1))
    kernels = np.fromiter(cells, dtype=np.dtype((np.int32, 4)), count=(grid+1)*(m+1))
    kernels = kernels.reshape(grid + 1, m + 1, 4)
    if kernels.min() < 0 or kernels.max() >= len(weights):
        raise ArithmeticError("probability grid overflow")
    idx = np.arange(grid + 1, dtype=np.int64)[:, None]
    num = (6*m + 20*np.arange(m+1, dtype=np.int64)) * grid + 13*m*idx
    answers = {n: [] for n in prefixes}
    for high in (False, True):
        # Round down for the increasing success event, up for the decreasing failure event.
        direction = -1 if high else 1
        nxt = direction * ((direction * num) // (39*m))
        end = (50 * idx > 41 * grid) ^ high
        ranked = np.broadcast_to(end * SCALE, nxt.shape)
        rank, cap = kernels[:, :, int(high)], kernels[:, :, 2 + int(high)]
        for t in range(horizon):
            for n in prefixes:
                if t != horizon - max(n, 1):
                    continue
                v = ranked
                for _ in range(n - 1):
                    v = apply(v, cap, nxt, weights)
                mass = first_step(v, weights, m, grid, initial[int(high)], high=high, cap=n > 0)
                answers[n].append(SCALE - mass if high else mass)
            if t + 1 < horizon:
                ranked = apply(ranked, rank, nxt, weights)
    for lo, hi in answers.values():
        if not 0 <= lo <= hi <= SCALE:
            raise ArithmeticError("invalid enclosure")
    return {"m": m, "grid": grid, "bits": bits, "horizon": horizon, "denominator": SCALE,
            "initial": list(map(str, initial)), "intervals": answers}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, default=4096)
    parser.add_argument("--bits", type=int, default=14)
    print(json.dumps(enclose(**vars(parser.parse_args())), sort_keys=True, indent=2))
