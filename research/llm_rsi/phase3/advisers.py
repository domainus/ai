"""One programmable testing procedure for directional lessons and edit contests."""
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

from .profile_batch import dot, unit

# Ordered values per instruction. All joins and constants are fixed before a run.
KNOBS = {
    "D": (.20, .35, .45, .55, .65, .75, .85, 1., 1.15),   # price of a test
    "S": (1, 2, 3, 4, 5, 6, 8, 10, 64),                   # stop gap
    "E": (-.25, -.125, 0., .125, .25, .375, .50, .625, .75),
    "C": (.125, .2, .25, .33, .40, .50, .6, .70, .8),
    "P": (.1, .25, .5, .75, 1., 1.5, 2., 3., 5.),          # prior sample size
    "R": (.4, .55, .7, .8, .9, 1., 1.1, 1.3, 1.6),
    "A": (-2., -1., -.5, -.25, 0., .25, .5, 1., 2.),     # prefer untested
    "L": (-.75, -.50, -.25, -.125, 0., .125, .25, .50, .75),
}
START = "99365455"
RACE = "56385455"
SLOTS = "".join(KNOBS)


def edit(code, patch):
    if (len(code) != len(SLOTS) or len(patch) != 4 or patch[0] == patch[2] or
            not all(c in "123456789" for c in code+patch[1::2])):
        raise ValueError("invalid program")
    child = list(code)
    for slot, value in zip(patch[::2], patch[1::2], strict=True):
        child[SLOTS.index(slot)] = value
    return "".join(child)


@dataclass(frozen=True)
class Supply:
    target: np.ndarray
    quality: np.ndarray
    draws: np.ndarray
    options: np.ndarray


def sources(rng, rows, count):
    # Each panel has its own mix of precise, mediocre and uninformative sources.
    mix = np.array([[.09, .12], [.33, .59], [.04, .78], [.64, .05]])
    regime = rng.integers(len(mix), size=rows)
    kind = (rng.random((rows, count, 1)) > mix[regime, None].cumsum(-1)).sum(-1)
    return np.choose(kind, [.98, .54, .0])*np.where(rng.random(kind.shape)<.3, -1., 1.)


def lessons(key, rows, steps=48, sources_count=12, width=12):
    rng = np.random.default_rng(key)
    target = unit(rng.normal(size=(rows, width)))
    q = sources(rng, rows, sources_count)
    draws = rng.random((steps, rows))
    questions = unit(rng.normal(size=(steps, rows, 8, width)))
    return Supply(target, q, draws, questions)


def contests(key, values, steps=48, sources_count=12):
    """One requested label contrasts two of the proposed improvements."""
    rng = np.random.default_rng(key)
    rows, width = values.shape
    q = sources(rng, rows, sources_count)
    draws = rng.random((steps, rows))
    left = rng.integers(width, size=(steps, rows, 8))
    right = (left+rng.integers(1, width, size=left.shape)) % width
    eye = np.eye(width)
    questions = (eye[left]-eye[right])/np.sqrt(2)
    return Supply(values, q, draws, questions)


def run(code, supply, *, privileged=False):
    """Hidden rows are used only inside the simulated response and for diagnostics."""
    price, goal, penalty, cap, prior, gain, fresh, late = (
        KNOBS[name][int(k)-1] for name, k in zip(SLOTS, code, strict=True))
    steps, rows = supply.draws.shape
    width = supply.options.shape[-1]
    idx = np.arange(rows)
    count = np.zeros_like(supply.quality)
    net = np.zeros_like(count)
    mean = np.zeros((rows, width))
    var = np.full(rows, 1/width)
    testing = np.ones(rows, dtype=bool)
    trace = np.empty((steps, rows, 4), np.int16)
    for i, coins in enumerate(supply.draws):
        tests = abs(net) - (price+late*i/steps)*count + fresh*(count == 0)
        examiner = tests.argmax(1)
        credit = net/(count+prior)
        expert = abs(credit).argmax(1)
        gap = (abs(net)-penalty*count).max(1)
        testing &= (i < int(steps*cap)) & (gap < goal)
        source = np.where(testing, examiner, expert)
        if privileged:
            source = abs(supply.quality).argmax(1)
            testing[:] = False
        chosen = idx, source
        trust = np.clip(gain*credit[chosen], -.995, .995)
        if privileged:
            trust = supply.quality[chosen]
        # Ask one pair of the eight, closest to the estimated decision boundary.
        options = supply.options[i]
        margins = dot(mean[:, None], options)
        pick = abs(margins).argmin(1)
        x = options[idx, pick]
        sign = np.ones(rows)
        sign[~testing] = np.sign(dot(x[~testing], supply.target[~testing]))
        response = np.where(coins < (1+supply.quality[chosen])/2, 1., -1.)
        # Known positive questions on test turns. A tied pair gives a fair coin.
        y = np.where(sign == 0, np.where(coins < .5, 1., -1.), response*sign)
        net[chosen] += np.where(testing, y, 0.)
        count[chosen] += testing
        z = margins[idx, pick]/np.sqrt(var)
        expected = trust*erf(z/np.sqrt(2))
        scale = trust*np.sqrt(2*var/np.pi)*np.exp(-z*z/2)
        active = ~testing
        mean += x*(active*y*scale/(1+y*expected))[:, None]
        var -= active*scale**2/(1-expected**2)/width
        trace[i] = np.column_stack((source, testing, np.where(testing, -1, pick), y))
    if not np.isfinite(mean).all() or not (var > 0).all():
        raise ArithmeticError("invalid estimate")
    return mean, trace
