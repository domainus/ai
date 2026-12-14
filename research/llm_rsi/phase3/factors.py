"""Addition-only straight-line programs for batches of three-term sums."""

from dataclasses import dataclass
from itertools import combinations
from math import comb
from random import Random

import numpy as np

from .domain import seed


@dataclass(frozen=True)
class Job:
    n: int
    rows: tuple

    def __post_init__(self):
        if (type(self.n) is not int or self.n < 3 or not self.rows
                or not all(0 <= a < b < c < self.n and all(type(x) is int for x in (a, b, c))
                           for a, b, c in self.rows) or len(set(self.rows)) != len(self.rows)):
            raise ValueError("need distinct sorted triples")

    @property
    def options(self):
        """For each row, the three possible first additions."""
        return np.array([[a*self.n+b, a*self.n+c, b*self.n+c] for a,b,c in self.rows],
                        dtype=np.int32)


def sample(n, density, key):
    rng = Random(seed("addition", n, density, key))
    size = round(density*comb(n, 2))
    return Job(n, tuple(rng.sample(list(combinations(range(n), 3)), size)))


def emit(job, selected):
    """Rows are computed in output order after the shared subexpressions."""
    program = []
    where = {}
    for p in selected:
        if type(p) is not int or p in where:
            raise ValueError("invalid assignment")
        a, b = divmod(p, job.n)
        if not 0 <= a < b < job.n:
            raise ValueError("invalid operands")
        where[p] = job.n+len(program)
        program.append((a, b))
    for a, b, c in job.rows:
        for i, j, k in ((a,b,c), (a,c,b), (b,c,a)):
            if (pos := where.get(job.n*i+j)) is not None:
                program.append((pos, k))
                break
        else:
            raise ValueError("missing output")
    return program


def verify(job, program, budget):
    """Replay over independent formal variables. No rule about circuit shape."""
    if not len(job.rows) <= len(program) <= budget:
        return False
    mem = [1 << i for i in range(job.n)]
    for i, j in program:
        if not all(type(h) is int and 0 <= h < len(mem) for h in (i, j)):
            return False
        # Multiplicity >1 cannot contribute to a 0/1 output. Propagate a sentinel.
        a, b = mem[i], mem[j]
        mem.append(-1 if a & b else a | b)
    return mem[-len(job.rows):] == [sum(1 << j for j in row) for row in job.rows]


def reference(job):
    """Construct a witness. Its verified size alone sets the task budget."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    p, flat = np.unique(job.options.ravel(), return_inverse=True)
    a = np.zeros((len(job.rows), len(p)))
    a[np.arange(len(job.rows))[:,None], flat.reshape(-1,3)] = 1
    result = milp(np.ones(len(p)), integrality=1, bounds=Bounds(0,1),
                  constraints=LinearConstraint(a,lb=1), options={"mip_rel_gap": 0.})
    if not result.success:
        raise RuntimeError(result.message)
    chosen = p[result.x > .5].tolist()
    word = emit(job, chosen)
    if not verify(job, word, len(job.rows)+round(result.fun)) or len(chosen)!=round(result.fun):
        raise ArithmeticError("inconsistent reference")
    return chosen
