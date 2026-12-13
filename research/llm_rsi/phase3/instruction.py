"""Model-written proof lessons. No previous fit transfers to another course."""

import numpy as np

from .patches import Author
from .proof_tape import FEATURES, PAIRS

OPS = "XTWHE"
START = ("NETX2",)*6


class Writer(Author):
    grammar = (FEATURES,)*3+(OPS, "1234", "|")
    distinct = (FEATURES,)
    window = 384

    def propose(self, root, j):
        question = f"""Write lesson {j+1} of six for an online estimator of how many case splits are needed to prove a graph has no 3-coloring. Each lesson probes two of four graphs. Predict their proof cost difference, then correct three feature coefficients from its residual. We want to find cheap proofs on new graphs with different orders. Features standardized on unlabelled practice data.
N vertices, E edges, D maximum degree, V degree-three vertices, L degree-four vertices, T triangles, S pairs with multiple common neighbors, Q four-cycles, H vertices of degree at least five, P sum of endpoint degree products, M edges touching degree three, C pairs with three or more common neighbors.
Pick three distinct letters. Then choose how to select a pair. X large spread on the three features, T large spread with similar cost prediction, W widely different predictions, H two costly predictions, E two cheap ones. Finally choose correction size 1 small to 4 full. End with |."""
        _, receipt = self.draw(root, j, question)
        return receipt


def decode(word):
    if (len(word) != 5 or len(set(word[:3])) != 3 or
            any(c not in group for c, group in zip(word, Writer.grammar[:5], strict=True))):
        raise ValueError("bad learning instruction")
    return [FEATURES.index(c) for c in word[:3]], word[3], int(word[4])/4


def choose(x, w, word):
    mask, mode, rate = decode(word)
    a, b = PAIRS.T
    z = x[:, a]-x[:, b]
    u = np.zeros_like(z)
    u[:, :, mask] = z[:, :, mask]
    sq = (u*u).sum(axis=2)
    pred = (x*w[:, None]).sum(axis=2)
    lo, hi = pred[:, a], pred[:, b]
    delta = (hi-lo)**2
    score = {"X": sq, "T": sq/(1+delta), "W": delta, "E": -lo-hi, "H": lo+hi}[mode]
    i = score.argmax(axis=1)
    key = np.arange(len(x)), i
    v = rate*u[key]/(1+sq[key][:, None])
    return PAIRS[i], z[key], v


def learn(course, recipe, cap, plan=False, ridge=False):
    if len(recipe) != 6:
        raise ValueError("six steps required")
    first = np.zeros_like(course.scale)
    first[:, 0] = course.scale[:, 0]/6
    w, labels, designs, taken = first.copy(), [], [], []
    for j, word in enumerate(recipe):
        x = course.x[:, j*4:j*4+4]
        pairs, z, v = choose(x, first if plan else w, word)
        y = course.query(j, pairs, cap)
        d = y[:, 0]-y[:, 1]
        w += v*(d-(z*w).sum(axis=1))[:, None]
        designs.append(z)
        labels.append(d)
        taken.append(pairs)
    if ridge:
        z = np.stack(designs, axis=1)
        dz = z.transpose(0, 2, 1)
        a = dz @ z+4*np.eye(z.shape[-1])
        b = dz @ np.stack(labels, axis=1)[..., None]+4*first[..., None]
        w = np.linalg.solve(a, b)[:, :, 0]
    return w, np.stack(taken, axis=1)


def rank(course, recipe, cap, plan=False, ridge=False):
    w, pairs = learn(course, recipe, cap, plan, ridge)
    # The vertex-only intercept is held constant across all lessons.
    score = (course.target*w[:, None, None]).sum(axis=-1)+course.center[:, None, None, 0]/6
    return score, pairs
