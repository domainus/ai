"""Public optimizer transfer. A two-stage combiner fits a new solver from examples."""

from dataclasses import dataclass
from hashlib import sha256
from math import sqrt

import numpy as np

from . import network
from .domain import seed

ACTORS = 1024
LENGTH = 512
D = 48
CAP = 64
START = np.ones(ACTORS)


def unit(x):
    return x / np.maximum(1e-15, np.linalg.norm(x, axis=-1, keepdims=True))


def digest(rule):
    return sha256(np.asarray(rule, "<f8").tobytes()).hexdigest()


def law(key, mean=.65):
    rng = np.random.default_rng(seed(key, "curator-prior"))
    w = rng.normal(size=ACTORS)
    return mean*START + sqrt((1-mean**2)*ACTORS)*unit(w-w.mean())


@dataclass(frozen=True)
class Reports:
    left: np.ndarray
    right: np.ndarray
    features: np.ndarray

    def combine(self, rule, other=None):
        """Sum the reported gradients, weighting both their authors and their curators."""
        second = rule if other is None else other
        return np.einsum("wb,wbd->wd", rule[self.left]*second[self.right], self.features)

    def transpose(self, rule, targets):
        """Aggregate gradients on the two ends of an example. Reapply the current rule."""
        labels = np.einsum("wbd,wd->wb", self.features, targets)
        def accumulate(a, b):
            return np.bincount(b.ravel(), (rule[a]*labels).ravel(), minlength=ACTORS)
        return accumulate(self.left, self.right) + accumulate(self.right, self.left)

    @property
    def size(self):
        return self.features.shape[0]

    def subset(self, idx):
        return Reports(self.left[idx], self.right[idx], self.features[idx])


def stream(key, n, length=LENGTH, d=D):
    rng = np.random.default_rng(seed("source-tape", key))
    left, right = rng.integers(ACTORS, size=(2, n, length), dtype=np.int32)
    x = rng.standard_normal((n, length, d), dtype=np.float32)
    x *= 1/sqrt(length)
    return Reports(left, right, x)


@dataclass(frozen=True)
class Exercises:
    reports: Reports
    features: np.ndarray
    graph: np.ndarray

    def collect(self, teacher, cap=CAP):
        x = unit(self.reports.combine(teacher))
        score = np.einsum("wsmd,wd->wsm", self.features, x)
        order = np.argsort(-score, axis=-1, kind="stable")[:, None]
        path, cost = network.solve(self.graph, order, np.zeros(order.shape[:-1], np.int32), cap)
        return path[:, 0], cost.ravel()

    def lessons(self, answers):
        keep = (answers[:, 0] >= 0)
        if not np.array_equal(keep, network.approved(self.graph, answers[:, None])[:, 0]):
            raise ValueError("unverified lesson")
        return Examples(self.reports.subset(keep), self.features[keep], answers[keep])


@dataclass(frozen=True)
class Examples:
    reports: Reports
    options: np.ndarray
    chosen: np.ndarray

    def moment(self):
        picked = np.take_along_axis(self.options, self.chosen[..., None, None], axis=2)[:, :, 0]
        return (picked-self.options.mean(axis=2)).sum(1)


@dataclass(frozen=True)
class Tape:
    data: Reports
    target: np.ndarray

    def append(self, other):
        def cat(k):
            return np.concatenate([getattr(row.data, k) for row in (self, other)])
        return Tape(Reports(cat("left"), cat("right"), cat("features")),
                    np.vstack([self.target, other.target]))

    def gradient(self, rule, reader=None):
        """One application of the combiner to its own gradients."""
        old = self.data.combine(rule)
        norm = np.linalg.norm(old, axis=1, keepdims=True).clip(min=1e-15)
        view = old/norm
        target = self.target
        residual = target - view*(view*target).sum(1, keepdims=True)
        return self.data.transpose(rule if reader is None else reader, residual/norm)


def exercises(key, truth, n=192, sites=16, width=24):
    reports = stream(key, n)
    rng = np.random.default_rng(seed("curator-training", key))
    options = rng.standard_normal((n, sites, width, D), dtype=np.float32)
    goal = unit(reports.combine(truth))
    wanted = np.einsum("wsmd,wd->wsm", options, goal).argmax(2)
    graph = network.draw(rng, wanted, width, .91*width**(-2/(sites-1)))
    return Exercises(reports, options, graph), wanted, goal
