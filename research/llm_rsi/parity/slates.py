"""Pilot with correlated grades in slates of eight. No training or exam data."""

import numpy as np


def path(prior, mode, b=176, n=4096, h=8):
    r = np.random.default_rng(4047138+prior+b+h)
    rate = np.array([7/8, .5]+[1/32]*6)
    x = np.zeros((n, 8), int)
    x[:, 1] = prior
    slates = b//8
    for g in range(1, 7):
        rate[1] = .5+.25/(5+g)
        w = (65/64.)**(x-x.max(1, keepdims=True))
        c = r.multinomial(8, (w/w.sum(1, keepdims=True))[:, None, :], size=(n, slates))
        k = np.floor(c*rate+r.random(c.shape)).astype(int)
        if mode == "slate":
            delta = (h*r.binomial(1,1/h,(n,slates,1))*(2*k-c)).sum(1)
        elif mode == "shared":
            delta = h*r.binomial(1,1/h,(n,1))*(2*k-c).sum(1)
        else:
            plus = k.sum(1)
            minus = (c-k).sum(1)
            if mode == "signed":
                delta = plus-minus
            elif mode == "drop":
                delta = h*(r.binomial(plus, 1/h)-r.binomial(minus, 1/h))
            else:
                total = np.column_stack((plus, minus))
                slots = np.full(n, b//h) if mode == "quota" else 8*r.binomial(slates, 1/h, size=n)
                available = np.full(n, b)
                selected = []
                for j in range(15):
                    y = total[:, j]
                    sample = r.hypergeometric(y, available-y, slots)
                    available -= y
                    slots -= sample
                    selected.append(sample)
                draws = np.column_stack([*selected, slots])
                delta = h*(draws[:, :8]-draws[:, 8:])
        x += delta
    p = (65/64.)**(x-x.max(1, keepdims=True))
    mass = p[:, 0]/p.sum(1)
    return mass.mean(), (x[:, 0] > x[:, 1]).mean(), (mass < .01).mean()


if __name__ == "__main__":
    for prior in (75, 90, 105, 120, 135):
        for b in (176, 184):
            print(prior, b, *["/".join(f"{v:.3f}" for v in path(prior, mode, b))
                              for mode in ("signed", "shared", "slate", "shuffle", "drop", "quota")])
