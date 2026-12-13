"""Public active calibration. The reusable code fits a new source filter in each world."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .domain import seed

D, ALPHA, STEP = 8192, 6, 3.
SOURCES, SIZES = 96, (6, 18, 54, 162, 486, 1458)
CODES = "ABCDEFGHIJKLMNOPQR"
TRAIN, READS, CLIENT, REF = 48, 5, 8, 5
NOISE = 1/np.sqrt(D*ALPHA)


def unit(x):
    return x/np.maximum(1e-20, np.linalg.norm(x, axis=-1, keepdims=True))


def tag(program):
    h = sha256()
    for code, coef in sorted(program.items()):
        h.update(code.encode())
        h.update(np.asarray(coef, dtype="<f8").tobytes())
    return h.hexdigest()


def law(key):
    """One of three tests at each resolution. Only the simulator uses this."""
    rng = np.random.default_rng(seed("contrast-law", key))
    return {CODES[3*i+rng.integers(3)]: unit(rng.normal(size=p)) for i,p in enumerate(SIZES)}


def panels(key, n, examples=REF):
    rng = np.random.default_rng(seed("contrast-panels", key))

    def coins(shape):
        return 2*rng.integers(2, size=shape, dtype=np.int8)-1

    y = coins((n, examples))
    design = {}
    for i,p in enumerate(SIZES):
        a, b = coins((2,n,examples+SOURCES,p))
        for j, raw in enumerate((a,b,a*b)):
            # Labeled calibrations define fresh per-bit contrasts.
            contrast = np.einsum("ij,ijk->ik", y, raw[:,:examples], dtype=np.float32)
            contrast /= np.sqrt(examples)
            design[CODES[3*i+j]] = raw[:,examples:]*contrast[:,None,:]
    return design


def field(panel, program):
    """Signed challenge weights. Absolute scale is unobservable."""
    out = np.ones(next(iter(panel.values())).shape[:2])
    for code, coef in sorted(program.items()):
        out += np.einsum("wji,i->wj", panel[code], coef)
    return unit(out)


def directions(key, n):
    rng = np.random.default_rng(seed("contrast-axis", key))
    return unit(rng.standard_normal((2,n,D)))


def observe(x, target, reliability, noise):
    return target*((target*x).sum(1)*reliability)[:,None]+noise*NOISE


def learn(key, target, x, reliability, count):
    """Each vector measurement sees only the chosen aggregate."""
    rng = np.random.default_rng(seed("contrast-observe", key))
    for _ in range(count):
        z = observe(x, target, reliability, rng.standard_normal(x.shape))
        x = unit(x+STEP*z)
    return x


@dataclass
class Class:
    key: tuple
    bank: dict
    quiz: dict
    quality: np.ndarray
    goal: np.ndarray
    target: np.ndarray
    x: np.ndarray
    noise: np.ndarray

    def teach(self, program):
        h = field(self.bank, program)
        reliability = (h*self.quality).sum(1)
        state = learn(self.key, self.target, self.x, reliability, READS)
        strength = np.square((state*self.target).sum(1))
        # Fresh sources and challenges. Never return the private axes to the learner.
        paper = strength[:,None]*self.goal+self.noise
        return paper, dict(overlap=float(strength.mean()), correlation=float(reliability.mean()))


def classroom(key, truth, n=TRAIN):
    bank = panels((key, "test"), n)
    quiz = panels((key, "challenge"), n)
    v, x = directions(key, n)
    noise = NOISE*np.random.default_rng(seed("contrast-paper", key)).normal(size=(n,SOURCES))
    return Class(key, bank, quiz, field(bank, truth), field(quiz, truth), v, x, noise)


def moments(quiz, paper):
    return {c: np.einsum("wji,wj->i", x, paper) for c,x in quiz.items()}


@dataclass
class Signal:
    gradient: dict
    scale: float
    power: float

    def __add__(self, other):
        return Signal({c: self.gradient[c]+other.gradient[c] for c in CODES},
                      self.scale+other.scale, self.power+other.power)

    def evidence(self, code):
        g = self.gradient[code]
        return float((g@g/self.power-len(g))/np.sqrt(2*len(g)))

    def block(self, code, shrink=True):
        g = self.gradient[code]
        scale = max(self.scale, 0.)
        amplitude = scale/np.sqrt(scale**2+len(g)*self.power) if shrink else 1.
        return amplitude*unit(g)


def signal(quiz, paper):
    return Signal(moments(quiz, paper), float(paper.sum()), float((paper**2).sum()))
