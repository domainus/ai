"""Fixed sparse prior and interventions for the public update mechanism screen."""
from hashlib import sha256

import numpy as np

from .gradient_tape import transform
from .profile_batch import unit


def project(score, votes, scale=3., squash=2., anchor=.45):
    """Shrink normalized coefficients, keep the orientation cue, limit influence."""
    p = score.shape[-1]
    z = unit(score)*np.sqrt(p)
    a = np.clip(scale*z, -60., 60.)
    w = np.sinh(a)/(np.cosh(a)+(p/votes-1)*np.exp(scale**2/2))
    w = unit(w)
    w[..., 0] = np.maximum(w[..., 0], anchor)
    raw = transform(unit(w))
    if squash:
        raw = np.tanh(squash*raw)
    return unit(raw)*np.sqrt(p)


def spectral(evidence, p):
    """Solve the dense relaxation in context space. No channel or clean labels."""
    z = evidence.flags
    gram = np.zeros((p, p))
    np.add.at(gram, (z[:, :, None], z[:, None, :]), evidence.gram)
    _, v = np.linalg.eigh((gram+gram.T)/2)
    h = v[:, -1]*np.sqrt(p)
    return h if h.sum() >= 0 else -h


def fingerprint(x):
    return sha256(x.astype("<f8").tobytes()).hexdigest()


VARIANTS = ((3., 2., .45), (2., 0., 1.), (2., 2., .45), (3., 1., .36),
            (4., 2., .36), (3., 2., .8))


def candidates(evidence, p, votes, mode):
    """All three spend six passes over the very same fixed pairs."""
    if mode not in ("self", "static", "first"):
        raise ValueError(mode)
    hs = [np.ones(p)]
    for i, config in enumerate(VARIANTS):
        parent = {"self":i, "static":0, "first":min(i, 1)}[mode]
        args = VARIANTS[0] if mode == "self" else config
        hs.append(project(evidence.update(hs[parent]), votes, *args))
    return hs


def estimate(fit, judge, p, votes):
    """No truth argument. Choosing G6 itself never uses the validation batch."""
    result, stats = {}, {}
    for mode in ("self", "static", "first"):
        path = candidates(fit, p, votes, mode)
        quality = [judge.objective(h) for h in path]
        selected = int(np.argmax(quality))
        stats[mode] = dict(blind=quality, pick=selected,
                           hashes=[fingerprint(h) for h in path])
        if mode == "self":
            result.update({f"G{i}":h for i, h in enumerate(path)})
            result["best"] = path[selected]
        else:
            result[mode] = path[selected]
    result["dense"] = spectral(fit, p)
    result["sparse"] = project(transform(result["dense"]), votes)
    return result, stats
