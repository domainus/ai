"""Public two-contender pilot in an eight-residue score model. No model or exam inputs."""

import numpy as np


def trial(prior, factor, *, mode="balanced", offset=5, b=176, n=8192, visits=6):
    r = np.random.default_rng(52704121+prior+factor+offset)
    x = np.zeros((n, 8), int)
    x[:, 1] = prior
    rate = np.array([7/8, 1/2]+[1/32]*6)
    out = []
    for g in range(1, visits+1):
        rate[1] = .5+.25/(g+offset)
        w = (65/64.)**(x-x.max(1, keepdims=True))
        Count = r.multinomial(b, w/w.sum(1, keepdims=True))
        if mode == "balanced":
            a = np.floor(Count*rate+r.random(x.shape)).astype(int)
        elif mode == "shared":
            a = Count*(r.random(x.shape) < rate)
        else:
            a = r.binomial(Count, rate)
        x += factor*(r.binomial(a, 1/factor)-r.binomial(Count-a, 1/factor))
        probs = (65/64.)**(x-x.max(1, keepdims=True))
        p = probs[:, 0]/probs.sum(1)
        out.append((p.mean(), (x[:, 0] > x[:, 1]).mean(), (p < .01).mean()))
    return np.array(out)


if __name__ == "__main__":
    for prior in (120, 140, 150, 160, 170, 180, 190, 205, 220, 240):
        cells = [trial(prior, 1, mode="iid"), trial(prior, 1, mode="shared")]
        cells += [trial(prior, h) for h in (1, 2, 4, 8, 16)]
        print(prior, " ".join(f"{arm[-1, 0]:.3f}/{arm[-1, 1]:.3f}" for arm in cells))
