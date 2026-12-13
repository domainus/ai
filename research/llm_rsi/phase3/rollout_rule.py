"""Bounded language for editing the update on a new laboratory's trial graphs."""
import numpy as np

from .clinic import unit
from .clinic_step import Calibration, soft
from .patches import Author

HORIZON = 6
CHANNELS = "SLMR"
LEVELS = np.array([[0., .5, .75, 1., 1.5, 2., 2.5, 3., 4.],
                   [.25, .5, .75, 1., 1.5, 2., 2.5, 3., 4.],
                   [0., .25, .5, .75, 1., 1.5, 2., 3., 4.],
                   [0., .125, .25, .375, .5, .625, .75, .875, 1.],
                   [0., .125, .25, .375, .5, .625, .75, 1., 1.5]], dtype=np.float32)
START = "S34111"     # SOFT in clinic_step
RESIDUAL = "S56795"  # CORRECT in clinic_step
INITIAL = ((START,START),)*HORIZON


def values(code):
    if (len(code)!=6 or code[0] not in CHANNELS or
            any(x not in "123456789" for x in code[1:])):
        raise ValueError("invalid instruction")
    return np.array([CHANNELS.index(code[0]), *[int(x)-1 for x in code[1:]]])


class Writer(Author):
    window = 512
    grammar = (CHANNELS,)+("123456789",)*5+("|",)
    distinct = ()


def request(g):
    return f"""Design an optimizer that trains a ranking on two unlabeled compatibility graphs. Each site has 16 instruments with descriptor vectors. A common unknown linear ranker makes a preferred clique, one per site. Other pairs agree at random. Infer its weights by six sweeps. Write ONE candidate update that could replace any one sweep. Aim for varied successful updates.
Step 1. Compute site softmax q of b times the current rank scores. At each option measure the compatible q mass in every other site. Aggregate by S sum, L sum of log masses, M weakest mass or R sum of square roots. Center per site, standardize across board to obtain evidence z.
Step 2. Set target probabilities to softmax(a*z+l*current score) per site.
Step 3. Refit by summing each descriptor times target minus s*q minus (1-s)/16. Average over sites. Add t times previous weights and normalize.
Choose one letter for the aggregate then FIVE separate digits 1..9 indexing these ascending lists:
b focus: 0 .5 .75 1 1.5 2 2.5 3 4
a evidence: .25 .5 .75 1 1.5 2 2.5 3 4
l prior: 0 .25 .5 .75 1 1.5 2 3 4
s subtract: 0 .125 .25 .375 .5 .625 .75 .875 1
t retain: 0 .125 .25 .375 .5 .625 .75 1 1.5
Design brief: {BRIEFS[g-1]}
Return the letter and five digits then |."""


BRIEFS = (
    "Try a broad first vote. No rankings exist before the first sweep.",
    "Concentrate gently on compatible options. Avoid learning from your own errors.",
    "Improve a tentative direction by correcting high-confidence mistakes.",
    "Exploit a good but noisy direction. Seek evidence across every site.",
    "Protect rare correct choices near convergence using negative feedback.",
    "Polish the final ranking while avoiding oscillations. Try a sharp likelihood.",
)


class School:
    def __init__(self, boards):
        self.data = Calibration(boards)
        n, l, k, m, _ = boards.fields.shape
        self.n = n
        self.lk = l*k
        self.k = k
        self.m = m
        self.ix = np.arange(k)
        self.links = boards.links
        # All candidate sites in the source position, one matrix per destination.
        self.kernel = np.ascontiguousarray(
            self.data.a.reshape(n,l,k*m,k,m).swapaxes(2,3))

    def confident(self, w):
        """No ground truth. Fraction of preferred pairs agreeing on practice boards."""
        ids = self.data.score(w).argmax(-1) + self.m*self.ix
        src, dst = np.triu_indices(self.k,1)
        b = np.arange(self.n)[:,None,None]
        t = np.arange(ids.shape[1])[None,:,None]
        links = self.links[b,t,ids[...,src],ids[...,dst]]
        return (3*links.sum((1,2))>=2*links.shape[1]*links.shape[2]) & (w!=0).any(-1)

    def evidence(self,q,ch):
        prob = (self.kernel@q[...,None]).reshape(self.n,-1,self.k,self.k,self.m)
        prob[:,:,self.ix,self.ix,:] = 1
        # Compute all four transforms even when only one is requested.
        stack = np.stack((prob.sum(2), np.log(prob.clip(min=1e-5)).sum(2),
                          prob.min(2),np.sqrt(prob).sum(2)),axis=1)
        vote = stack[np.arange(self.n),ch]
        vote -= vote.mean(-1,keepdims=True)
        return vote/vote.std((-1,-2),keepdims=True).clip(min=1e-6)

    def step(self, w, pair, state=None):
        if state is None:
            state = self.confident(w)
        codes = np.stack([values(x) for x in pair])
        how = codes[state.astype(int)]
        b,a,l,s,t = LEVELS[np.arange(5)[:,None],how[:,1:].T][:,:,None,None,None]
        logits = self.data.score(w)
        q = soft(logits*b)
        z = self.evidence(q,how[:,0])
        target = soft(a*z+l*logits)
        err = target-(s*q+(1-s)/self.m)
        update = (err.reshape(self.n,1,-1)@self.data.x)[:,0,:]
        return unit(update+t[:,0,0]*w*self.lk)

    def apply(self, program, w=None):
        if w is None:
            w = self.data.blank()
        for pair in program:
            w = self.step(w,pair)
        return w
