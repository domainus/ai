"""One comparison program for both runtime calibration and teaching a successor."""
import ctypes as ct
from functools import lru_cache
import subprocess
import tempfile

import numpy as np

from .domain import HERE
from .patches import Author
from .proposer import DIGIT, SIGN

# Balance, overflow, number of answers, large atom, concentration, flatness,
# complete subtrees, height, count balance, cutoff isolation, excess balance.
CUES = "BCNALFPHKIE"
MEDIAN = (1,)+(0,)*(len(CUES)-1)
BASE = (24,)+(0,)*(len(CUES)-1)


class Ideas(Author):
    grammar = (SIGN, DIGIT, CUES)*3+("|",)
    distinct = (CUES,)
    window = 320

    def propose(self, key, g):
        msg = """Design a binary experiment strategy. Identify an unknown machine to schedule a job graph. Query if one kernel's duration is below a cutoff. Later the strategy trains its own replacement by asking which experiment is best. Each possible query has an ordered histogram of possible values under the current hypotheses. Use the same score in both roles.
Maximize 24 times balance (twice smaller mass fraction) plus three signed adjustments. Favor many distinct answer paths and avoid dead ends. C negative mass above remaining binary capacity per branch, N fraction of possible values present, A largest atom, L collision probability, F flatness, P number of values close to a power of two, H low remaining binary height, K cut divides value counts evenly, I isolates one value, E extra mass on side with fewer values, B additional balance.
Return three distinct cue letters, each preceded by a sign then digit one to nine. End with |."""
        return self.draw(key, g, msg)[1]


def delta(words):
    if (len(words) != 10 or words[-1] != "|" or
            any(s not in SIGN or d not in DIGIT or a not in CUES
                for s, d, a in zip(words[:9:3], words[1:9:3], words[2:9:3]))):
        raise ValueError("bad experiment program")
    vals = [0]*len(CUES)
    for j in range(0, 9, 3):
        vals[CUES.index(words[j+2])] += int(words[j:j+2])
    return tuple(vals)


class Histograms:
    """Fixed native kernel for exact completion counts. Each row mask covers ranks 1..n."""
    def __init__(self):
        with tempfile.TemporaryDirectory() as folder:
            so = folder+"/histograms.so"
            subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared",
                            str(HERE/"histograms.cpp"), "-o", so], check=True)
            self.native = ct.CDLL(so).histograms
        self.native.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
        self.native.restype = ct.c_int

    @lru_cache(maxsize=8192)
    def counts(self, masks):
        n = len(masks)
        if not 1 <= n <= 12 or not all(0 < m < (1 << n) for m in masks):
            raise ValueError("rank mask out of bounds")
        a = np.array(masks, dtype=np.int32)
        h = np.zeros((n, n), dtype=np.int64)
        if self.native(n, a.ctypes.data, h.ctypes.data):
            raise ValueError("inconsistent observations")
        h.setflags(write=False)
        return h


def features(h, budget):
    """A row is a measurement, a column is an ordered outcome. Cut AFTER column j."""
    n, q = h.shape
    total = h.sum(axis=1, keepdims=True)
    if not n or q < 2 or total.min() <= 0 or h.min() < 0 or not 1 <= budget <= 33:
        raise ValueError("invalid posterior")
    present = h > 0
    distinct = present.sum(axis=1, keepdims=True)
    mass = np.cumsum(h, axis=1)[:, :-1]
    left = np.cumsum(present, axis=1)[:, :-1]
    right = distinct-left
    ok = present[:, :-1] & (right > 0)
    prob = h/total
    concentration = (prob**2).sum(axis=1, keepdims=True)
    half = 1 << (budget-1)
    cap = (np.minimum(mass, half)+np.minimum(total-mass, half)-np.minimum(total, half*2))/total
    log = np.log2(distinct)
    minor = np.minimum(left, right)
    terms = (2*np.minimum(mass, total-mass)/total, cap, distinct/q,
             prob.max(axis=1, keepdims=True), concentration, 1/(distinct*concentration),
             1-2*abs(log-np.rint(log)), 1-np.ceil(log)/np.ceil(np.log2(q)),
             2*minor/distinct, minor == 1, (2*mass/total-1)*np.sign(right-left))
    x = np.stack(np.broadcast_arrays(*terms), axis=-1)
    # Integer features fix ties across all policy comparisons.
    return np.rint(1000000*x[ok]).astype(np.int64), np.argwhere(ok)


def decide(h, budget, policy):
    x, experiments = features(h, budget)
    if not len(x):
        return None
    i, j = experiments[(x @ policy).argmax()]
    return int(i), int(j)+1


def update(masks, i, threshold, yes):
    low = (1 << threshold)-1
    m = masks[i] & (low if yes else ~low)
    return masks[:i]+(m,)+masks[i+1:]


def ask_policy(kernel, n, budget, policy, ask):
    """The only information from the platform is one response per chosen cut."""
    masks = ((1 << n)-1,)*n
    trace = []
    for k in range(budget, 0, -1):
        i, t = decide(kernel.counts(masks), k, policy) or (0, n)
        yes = ask(i, t)
        masks = update(masks, i, t, yes)
        trace.append((i, t, yes))
    return trace
