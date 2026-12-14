"""39B. A word kernel writes tests. Only approved tests can train its replacement."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from . import phrase_encode as ph, sieve as s

q = s.q
SOURCE, RESET, CALIBRATE, DEPLOY = 9150, 9151, 9152, 9153
BLOCK, PUPIL = 128, 384
STEPS = 6
FIXED = ("fixed","near","sparse","schedule","context","context2")
ADAPT = ("live","second","fourth","word","stale","late")
ARMS = FIXED + ADAPT


@dataclass(frozen=True)
class Rule:
    terms: np.ndarray
    context: np.ndarray


@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    z: np.ndarray
    base: np.ndarray
    overlap: np.ndarray


def inputs():
    vectors = q.lesson_rule.load().x.astype(float)
    bag, gram, idf = ph.load()
    return vectors,bag*(idf>np.log(25)),Rule(gram,np.eye(vectors.shape[1]))


def panel(inputs, folds, key):
    ids,y = s.exercise(folds,key)
    x,z = (matrix[ids] for matrix in inputs[:2])
    bag = z/np.maximum(1.,np.linalg.norm(z,axis=1,keepdims=True))
    return Panel(x,z,x@x.T,bag@bag.T),y


def glossary(prior, differences, rate=4.):
    """H - H D' (I/rate + D H D')^-1 D H, with a solve in word space."""
    if rate<=0 or differences.shape[1]!=len(prior):
        raise ValueError("glossary update")
    system = np.eye(len(prior))+rate*(prior @ (differences.T@differences))
    kernel = solve(system,prior)
    if not np.isfinite(kernel).all():
        raise ArithmeticError("nonfinite word kernel")
    return .5*(kernel+kernel.T)


def fit(room, origin, choices, keep):
    left = np.flatnonzero(keep)
    right = choices[left]
    delta = room.z[left]-room.z[right]
    return Rule(glossary(origin.terms,delta), s.train(room.x,left,right))


def choose(scores, start, choices):
    """Consecutive new anchors. Exclude self and all previous unordered questions."""
    a = start+np.arange(len(scores))
    if (start < 0 or a[-1]>=len(choices) or scores.shape[1]!=len(choices)
            or np.any(choices[start:]!=-1) or np.any(choices[:start]<0)
            or not np.isfinite(scores).all()):
        raise ValueError("malformed round")
    i = np.flatnonzero((choices[:start]>=start) & (choices[:start]<=a[-1]))
    scores[choices[i]-start,i] = -np.inf
    scores[np.arange(len(a)),a] = -np.inf
    for i,anchor in enumerate(a):
        scores[i,a[:i][choices[a[:i]]==anchor]] = -np.inf
        b = int(scores[i].argmax())
        if scores[i,b] == -np.inf:
            raise ValueError("no unused partner")
        choices[anchor] = b
    return choices[a]


def picker(arm, history, g):
    if arm not in ARMS:
        raise ValueError("unknown teacher")
    # Context-only adapts the student without letting the writer change.
    index = {"second":min(2,g),"fourth":min(4,g),"stale":max(0,g-2),
             "late":g if g>=3 else 0}.get(arm,g)
    term = 0 if arm in FIXED else index
    context = g if arm in ("context","context2") or arm in ADAPT else 0
    weight, dist, duplicate = .4,1.,.75
    if arm=="word":
        weight,dist = 0.,.6
    if arm=="context2":
        weight,dist,duplicate = .8,1.3,1.
    if arm=="near":
        weight,dist,duplicate = 0.,0.,0.
    if arm=="sparse":
        weight,dist,duplicate = 0.,.5,1.
    if arm=="schedule":
        weight,dist,duplicate = 0.,.2+.09*g,.25+.15*g
    return Rule(history[term].terms,history[context].context), (weight,dist,duplicate)


def write(room, rule, a, choices, coeff):
    weight, dist, duplicate = coeff
    score = s.head(room.z,rule.terms,a) + weight*s.head(room.x,rule.context,a)
    score -= dist*room.base[a] + duplicate*room.overlap[a]
    return choose(score,int(a[0]),choices)


def ask(room, y, origin, eps, key, arm, parent=None):
    """Reset gives the writer one batch, then destroys it before fitting the child."""
    reset = parent is not None
    if reset and arm!="pupil":
        raise ValueError("invalid transplant")
    count, size = (1,PUPIL) if reset else (STEPS,BLOCK)
    choices = np.full(len(y),-1)
    keep = np.zeros(len(y),bool)
    flips = np.random.default_rng(s.task.seed("gloss-coin",key)).random(count*size)<eps
    history = [origin]
    for g in range(count):
        if reset:
            teacher = Rule(parent,origin.context)
            coeff = (0.,.7,.75)
        else:
            teacher,coeff = picker(arm,history,g)
        a = np.arange(size*g,size*(g+1))
        b = write(room,teacher,a,choices,coeff)
        keep[a] = s.collide(y,a,b)^flips[a]
        history.append(fit(room,origin,choices,keep))
    # Audit only. True labels are never passed to the query or fitting methods.
    a = np.arange(count*size)
    b = choices[a]
    truth = s.collide(y,a,b)
    def by_round(bits):
        return bits.reshape(count,size).sum(1).tolist()
    record = dict(questions=b.tolist(),answers=q.pack(keep[a]),hits=by_round(truth),
                  false_approvals=by_round(~truth & keep[a]),approved=by_round(keep[a]),
                  hashes=[[s.checksum(t.terms),s.checksum(t.context)] for t in history])
    return history,record
