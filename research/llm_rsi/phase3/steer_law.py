"""41B. Finite binary teaching with an exact question budget."""

from fractions import Fraction
from math import log, sqrt

import numpy as np


def risk(n, rounds, drift=.5):
    """Leading term for fixed rounds, before any finite-n lattice correction."""
    if n < 2 or rounds < 1 or not 0 < drift < 1:
        raise ValueError("non-degenerate asymptotic parameters required")
    variance = 1.-drift**2
    coeff = variance
    for j in range(1, rounds):
        a = 2.**-j
        b = sqrt(2*variance*(1-a))/drift
        coeff *= b**(2*a)*2**(2*a-1)
    a = 2.**(1-rounds)
    return coeff*n**a*log(n)**(1-a)


def kernels(n):
    """Row j of table t gives 4**t times the count law with j high probes."""
    tables = [np.ones((1, 1), dtype=object)]
    for t in range(1, n+1):
        last = tables[-1]
        p = np.zeros((t+1, t+1), dtype=object)
        p[:-1, :-1] = 3*last
        p[:-1, 1:] += last
        p[-1, :-1] = last[-1]
        p[-1, 1:] += 3*last[-1]
        tables.append(p)
    return tables


def optimal(n, rounds):
    """Exact minimum squared signed imbalance for every horizon up to rounds."""
    if type(n) is not int or type(rounds) is not int or not 1 <= rounds <= n:
        raise ValueError("integer batches must fit the quota")
    tables = kernels(n)
    # At remaining quota m, entry i starts from 2*i - (n-m).
    terminal = np.array([(2*i-n)**2 for i in range(n+1)], dtype=object)
    old = [terminal]
    rows = []
    for r in range(1, rounds+1):
        new = [terminal]
        for m in range(1, n+1):
            best = None
            for t in range(1 if r > 1 else m, m+1):
                windows = np.lib.stride_tricks.sliding_window_view(old[m-t], t+1)
                cost = windows @ tables[t].T
                if m == n and (best is None or cost.min() < best[0]):
                    first = (t, int(cost.argmin()))
                value = cost.min(axis=1)
                best = value if best is None else np.minimum(best, value)
            new.append(best)
        old = new
        rows.append((Fraction(old[n][0], 4**n), *first))
    return rows


def online(n):
    """With single questions, use the drift opposite the current imbalance."""
    if type(n) is not int or n < 1:
        raise ValueError("positive integer budget")
    law = [1]
    for _ in range(n):
        new = [0]*(len(law)+1)
        for i, mass in enumerate(law):
            new[abs(i-1)] += 3*mass
            new[i+1] += mass
        law = new
    return Fraction(sum(i*i*x for i, x in enumerate(law)), 4**n)
