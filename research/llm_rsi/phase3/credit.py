"""Teach from the exact improvement of a newly fitted stochastic ranker."""
import numpy as np

from . import autodidact as u

TEMP = .75
BUDGETS = (.8, .4, .2, .1, .05, .025, .0125, .00625, 0.)
CHANNELS = ("wins", "cost", "rank", "top", "rare", "quick", "easy", "hard", "shift", "stress")
START = np.eye(len(CHANNELS))[0]
MEAN = u.unit(np.ones_like(START))


def tests(costs, other, tries):
    """Tasks x trials x roots. Five common measures plus horizon and world changes."""
    table = costs[:, :tries].reshape(-1, costs.shape[-1]).T
    basic = u.responses(table)
    basic[:, 1] = (basic[:, 1]+u.CAP+1)/u.CAP
    won = costs[:, :tries] <= u.CAP
    quick = (table <= 35).mean(1)
    shift, stress = 1-other[:, :tries].astype(float).mean(1)/(u.CAP+1)
    return np.column_stack([basic, quick, won[0].mean(0), won[-1].mean(0), shift, stress])


def value_and_grad(pairs, w):
    """One derivative column per channel. Equal weight for each school."""
    values, derivs = [], []
    for x, y in pairs:
        score = (x @ w)/TEMP
        prob = np.exp(score-score.max())
        prob /= prob.sum()
        mean = prob @ y
        values.append(mean)
        derivs.append(x.T @ (prob[:, None]*(y-mean))/TEMP)
    return np.mean(values, axis=0), np.mean(derivs, axis=0)


def fit(schools):
    """Fixed positive preconditioner followed by a common scalar for all channels."""
    zero = np.zeros(schools[0][0].shape[1])
    _, deriv = value_and_grad(schools, zero)
    cov = np.mean([x.T @ x/len(x) for x, _ in schools], axis=0)
    step = np.linalg.solve(cov+.2*np.eye(len(zero)), deriv)
    rms = np.linalg.norm(step)/np.sqrt(step.shape[1])
    return step/rms if rms > 1e-10 else np.zeros_like(step)


def compose(train, assess):
    fitted = fit(train)
    return [(x @ fitted, y) for x, y in assess]


def rotate(slates):
    return [(x, np.roll(y, 1, axis=0)) for x, y in slates]


def move(slates, w, actor):
    """Actor is detached throughout. Backtrack on its objective, never on transfer."""
    baseline, grad = value_and_grad(slates, w)
    direction = grad @ actor
    tangent = direction-w*(w @ direction)
    unit = u.unit(tangent)
    trials = u.unit(w+np.array(BUDGETS)[:, None]*unit)
    trials[-1] = w
    totals = np.zeros((len(trials), len(actor)))
    for x, y in slates:
        score = trials @ x.T/TEMP
        p = np.exp(score-score.max(1, keepdims=True))
        totals += (p/p.sum(1, keepdims=True)) @ y
    delta = totals/len(slates)-baseline
    gain = delta @ actor
    ix = next((i for i, v in enumerate(gain[:-1]) if v > 1e-12), len(trials)-1)
    record = dict(step=BUDGETS[ix], slope=float(np.linalg.norm(tangent)),
                  proxy=float(gain[ix]), success=float(delta[ix, 0]), after=trials[ix].tolist())
    return trials[ix], record


def blank(slates, actor):
    """One cold step, no copy of the actor or of its previous student."""
    _, deriv = value_and_grad(slates, np.zeros_like(START))
    return u.unit(deriv @ actor)
