"""One weighted update in either role, and independent-teacher forecasts."""
from math import pi

import numpy as np

from .profile_batch import dot, unit


def axis(rows, width):
    v = np.zeros((rows, width))
    v[:, 0] = 1
    return v


def panel(rng, size, width, prior):
    v = rng.normal(size=(size, width))
    v[:, 0] = 0.
    return prior*axis(size, width) + np.sqrt(1-prior**2)*unit(v)


def tape(rng, theta, u, n, q):
    """A set of directions per panel. Return only average signed x z^T."""
    x = rng.normal(size=(*u.shape[:2], n, u.shape[-1]))
    z = rng.normal(size=(*x.shape[:-1], theta.shape[-1]))
    correct = np.sign(dot(x, u[:, :, None])*dot(z, theta[:, None, None]))
    report = correct*np.where(rng.random(correct.shape) < (1-q)/2, -1., 1.)
    return (x*report[..., None]).swapaxes(-1, -2)@z/n


def apply(matrix, w):
    return (matrix@w[:, None, :, None])[..., 0]


def back(matrix, targets):
    return (matrix.swapaxes(-1, -2)@targets[..., None])[..., 0].mean(1)


def teach(x, y, teacher):
    return back(x, apply(y, teacher))


def credit(x, y, teacher):
    return (teach(x, y, teacher)+teach(y, x, teacher))/2


def teach_moments(rho, d, p, n, m, b, q):
    """Mean in target direction, variance along it, total orthogonal variance."""
    a2 = (2*q/pi)**2
    mu = a2*rho
    noise = d/(n*m) + (1-1/m)*a2*rho**2/n
    parallel = noise + (1-1/n)*a2/m + ((1-1/n)*(1-1/m)-1)*mu**2
    return mu, parallel/b, (p-1)*noise/b


def spectral(x, y):
    a, b = [t.reshape(len(t), -1, t.shape[-1]) for t in (x, y)]
    covariance = a.swapaxes(-1, -2)@b
    _, vec = np.linalg.eigh(covariance+covariance.swapaxes(-1, -2))
    top = vec[:, :, -1]
    return np.where(top[:, :1] < 0, -top, top)


def fit(pairs, initial):
    """All parents see the same pairs. Only the upper scoring rule changes."""
    actors = ("self", "first", "fixed", "pool", "oracle")
    paths = {a:[initial] for a in actors}
    pooled = 0.
    for x, y, u in pairs:
        for a in actors:
            parent = paths[a][-1]
            if a == "oracle":
                g = back((x+y)/2, u)
            else:
                teacher = {"self":parent, "first":paths[a][min(1, len(paths[a])-1)],
                           "fixed":initial, "pool":initial}[a]
                g = credit(x, y, teacher)
            if a == "pool":
                pooled = pooled+g
                value = unit(pooled)
            else:
                value = unit(parent+unit(g))
            paths[a].append(value)
    full = [np.concatenate([p[i] for p in pairs], axis=1) for i in (0, 1)]
    return {**{f"G{i}":v for i, v in enumerate(paths["self"])},
            **{a:paths[a][-1] for a in actors[1:]}, "spectral":spectral(*full)}
