"""Public exact cover with two different, locally meaningful worker profile systems."""
from dataclasses import dataclass

import numpy as np

from . import catalogue, crew
from .domain import seed


def rotation(key, d):
    a = np.random.default_rng(key).normal(size=(d,d))
    q, r = np.linalg.qr(a)
    return q*np.sign(r.diagonal())


def direction(key, d):
    return np.random.default_rng(key).normal(size=d)/np.sqrt(d)


@dataclass
class Table:
    x: np.ndarray
    z: np.ndarray
    b: int
    rho: float

    def solve(self, key, theta=None, n=1, factor=2, record=False):
        h = None if theta is None else self.z@theta
        return self.search(key, h, n, factor, record)

    def search(self, key, h, n=1, factor=2, record=False):
        return crew.attempt(self.x, [seed(key, i) for i in range(n)], 4,
                            (factor-1)*self.b, h, record=record)

    def summary(self, solution):
        if (solution.shape != (self.b,) or solution.dtype.kind not in "iu" or solution.min()<0
                or solution.max()>=len(self.x) or not self.x[solution].any(0).all()):
            raise ValueError("expected a verified assignment")
        return self.z[solution].sum(0)


def residual(x, z):
    """Residual profiles and the common squared residual length of every cover."""
    a = x.astype(float)
    n = a.shape[1]
    # Solve simultaneously for the projection and min-norm solution of X' y = 1.
    rhs = np.column_stack((a.T@z, np.ones(n)))
    gram = a.T@a
    try:
        chol = np.linalg.cholesky(gram)
        if np.min(chol.diagonal()) < 1e-5:
            raise np.linalg.LinAlgError("near rank deficiency")
        coeff = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        coeff = np.linalg.lstsq(gram, rhs, rcond=1e-11)[0]
    return z-a@coeff[:, :-1], max(0., n/int(x[0].sum())-coeff[:, -1].sum())


def example(key, theta, b, r, m):
    x, p = catalogue.supply(seed(key,"jobs"),b,r,m,0.)
    z = np.random.default_rng(seed(key,"attributes")).normal(size=(len(x),len(theta)))
    z[p] += theta
    z, rho = residual(x,z)
    return Table(x,z,b,float(rho)), p
