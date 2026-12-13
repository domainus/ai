"""An editor update specified by twelve unsigned comparisons between local moves."""

from random import Random

import numpy as np

from .domain import FEATURES, GATES, seed

WIDTH, OFFERS = 12, 64


def move(rng, clashes, gap):
    before = rng.randint(1, min(3, clashes))
    after = rng.randint(0, 3)
    gain = before-after
    age = rng.choice([1, 2, 3, 4, 6, 12])
    recent = age <= 3+clashes//2
    left = recent and rng.randrange(2)
    heat = before*rng.randint(1, 16) - after*rng.randint(0, 16)
    return (1, gain, before, after, before+after+rng.randint(0, 4), age,
            rng.randint(int(age < 12), 12), int(left), int(left and age == 1),
            heat, rng.randint(-4, 4), int(gain > gap))


def question(rng, source=None):
    if source is None:
        clashes = rng.randint(1, 8)
        stuck = rng.randrange(2)
        gap = rng.randint(0, min(2, clashes-1))
        a = move(rng, clashes, gap)
    else:
        clashes, stuck, gap, *options = source
        a = rng.choice(options)
    return clashes, stuck, gap, a, move(rng, clashes, gap)


def row(test):
    """Flatten the interpreter's base term and feature × gate values."""
    clashes, stuck, _, a, b = test

    def flatten(values):
        _, gain, before, _, _, age = values[:6]
        gates = (True, stuck, not stuck, gain <= 0, gain > 0, before >= 2,
                 clashes <= 3, age <= 2)
        return [8*gain]+[v*gate for v in values for gate in gates]

    return np.subtract(flatten(a), flatten(b))


def coefficients(program):
    weights = np.zeros(1+len(FEATURES)*len(GATES), dtype=np.int64)
    weights[0] = 1
    for clause in program[6:]:
        j = FEATURES.index(clause[2])*len(GATES) + GATES.index(clause[3])
        weights[1+j] += int(clause[:2])
    return weights


def features(recipes, codes):
    """R × blocks × menus × candidates × questions, before training."""
    matrix = np.array([[row(t) for t in recipe] for recipe in recipes], dtype=np.int64)
    shape = codes.shape
    answers = np.sign(matrix @ codes.reshape(-1, shape[-1]).T)
    return answers.transpose(0, 2, 1).reshape((len(matrix),)+shape[:-1]+(WIDTH,))


def centered(credits):
    y = np.array(credits, dtype=np.int64)
    return y*y.shape[-1]-y.sum(axis=-1, keepdims=True)


def lessons(x, credit):
    """One update per support menu. Sum over menus for a full support block."""
    return np.einsum("rbmcf,bmc->rbmf", x, centered(credit))


def predict(w, x):
    # Train on block b, predict on block j. First index is the recipe.
    return np.einsum("rbf,rjmcf->rbjmc", w, x).argmax(-1)


def reward(x, credit, hits):
    by_menu = lessons(x, credit)
    weights = by_menu.sum(axis=2)
    if len(credit) == 1:
        other = weights[:, :, None, :]-by_menu
        choices = np.einsum("rbmf,rbmcf->rbmc", other, x).argmax(-1)
        scored = np.take_along_axis(hits[None], choices[..., None], axis=-1)
        return scored.sum(axis=(1, 2, 3))
    choices = predict(weights, x)
    earned = np.take_along_axis(hits[None, None], choices[..., None], axis=-1)[..., 0]
    earned[:, np.arange(len(credit)), np.arange(len(credit)), :] = 0
    return earned.sum(axis=(1, 2, 3))


def initial(key):
    rng = Random(seed("initial-questions", key))
    return [question(rng) for _ in range(WIDTH)]


def propose(current, rng, inherit):
    if not inherit:
        return [question(rng) for _ in range(WIDTH)]
    new = current.copy()
    for j in rng.sample(range(WIDTH), 3):
        source = rng.choice(current) if rng.randrange(2) else None
        new[j] = question(rng, source)
    return new


def contest(key, current, inherit, codes, credit, hits):
    rng = Random(seed("mutate", key, len(credit), inherit))
    bank = [current]+[propose(current, rng, inherit) for _ in range(OFFERS)]
    gains = reward(features(bank, codes), credit, hits)
    i = int(gains.argmax())
    return dict(choice=i, hits=gains.tolist(), recipe=bank[i])
