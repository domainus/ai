"""Common prices for coordinated, separately compiled tile programs."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from . import factory as f


def law(n, r):
    """Extra purchase probability and supporting prices, indexed by uses."""
    if not 1 <= r <= n:
        raise ValueError("order size")
    absent = np.ones(n+1)
    # Right slopes, evaluated by a product even deep in the tail.
    price = np.zeros(n+1)
    price[0] = 1.
    k = np.arange(n-r)
    price[1:n-r+1] = np.cumprod((n-r-k)/(n-1.-k))
    absent[1:n-r+1] = np.cumprod(1.-r/(n-k))
    absent[n-r+1:] = 0
    return 1-absent-r/n, price


def single(factory):
    return np.eye(factory.count, dtype=np.uint8)[factory.reach > 0]


@dataclass
class Work:
    seconds: float = 0.
    stats: np.ndarray = field(default_factory=lambda: np.zeros(5, np.int64))

    def run(self, factory, needs, keys, price, start=None):
        before = perf_counter()
        output, counts = f.build(factory, needs, keys, price, start)
        self.seconds += perf_counter()-before
        self.stats += counts.sum(0)
        return output

    def as_dict(self):
        return dict(seconds=self.seconds, work=self.stats.tolist())


@dataclass
class Market:
    plant: f.Factory
    cost: np.ndarray
    width: int

    def __post_init__(self):
        self.roots = single(self.plant)
        self.m = len(self.roots)
        self.loss, self.slope = law(self.m, self.width)

    def value(self, bank):
        use = self.plant.reach > 0
        return float(self.loss[bank.sum(0)[use]] @ self.cost[use])

    def prices(self, bank, method="live"):
        if method not in ('fixed', 'live', 'sqrt', 'inverse', 'list'):
            raise ValueError(method)
        count = bank.sum(0)
        discount = self.slope[count]
        if method == "list":
            return self.cost
        if method == "sqrt":
            discount = np.sqrt(discount)
        if method == "inverse":
            discount = 1./(count+1.)
        return self.cost*discount

    def edit(self, before, prices, keys, work):
        new = work.run(self.plant, self.roots, keys, prices)
        joined = work.run(self.plant, self.roots, keys, prices, new | before)
        trial = np.stack((before, new, joined), axis=1)
        # Keep old plans on exact ties. Charge only the changed columns
        # to avoid losing a small improvement to a common large price.
        change = trial.astype(float)-before[:, None]
        bill = change @ prices
        return trial[np.arange(self.m), bill.argmin(1)]

    def train(self, initial, keys, method):
        history = [initial]
        w = Work()
        for key in keys:
            source = history[0] if method == "fixed" else history[-1]
            prices = self.prices(source, method)
            new = self.edit(history[-1], prices, key, w)
            if method == "live" and self.value(new) > self.value(history[-1])+1e-9:
                raise ArithmeticError("union cost increased")
            history.append(new)
        return history, w

    def link(self, orders, bank):
        # Boolean union. All accepted libraries are closed under this join.
        return (orders[:, self.plant.reach > 0].astype(np.int32) @ bank > 0).astype(np.uint8)


def market(rng, n, works, width):
    m = len(f.t.species(n))
    for _ in range(100):
        sites = [(1 << m)-1]+[f.bits(rng.random(m) < .75) for _ in range(works-1)]
        factory = f.plant(n, sites)
        if factory.stock.bit_count() >= 2*width:
            return Market(factory, 2.**rng.integers(-2, 4, m), width)
    raise ValueError("no eligible factory")
