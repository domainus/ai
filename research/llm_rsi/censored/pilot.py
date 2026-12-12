"""Exploratory shared-judgment pilot on one abstract row. No model or study inputs."""

import numpy as np


def pilot(rule, route, lead, r, c0, slope, size=2048, visits=6, width=22, seed=740):
    gen = np.random.default_rng(seed)
    pref = np.arange(8)
    w = np.zeros((size, 8))
    w[:, 0] = np.log(lead)
    # The favorite is 0. Choose a uniform wrong-extrapolation row.
    truth = gen.integers(1, 8, (size, 1))
    rows = np.arange(size)[:, None]
    totals = np.zeros(5)
    for g in range(1, visits+1):
        c = c0+slope*(g-1)
        v = np.exp(w-w.max(1, keepdims=True))
        p = v/v.sum(1, keepdims=True)
        p = p*(1-1/(128*g*g))+1/(1024*g*g)
        h = w.argmax(1)[:, None]
        exposure = np.broadcast_to(p[:, None, :], (size, width, 8))
        if route == "iid":
            uu = gen.random(exposure.shape)
            slots = (uu[..., None] >= p.cumsum(-1)[:, None, None, :]).sum(-1)
            seen = np.zeros_like(exposure, bool)
            np.put_along_axis(seen, slots, True, axis=-1)
        elif route == "spread":
            a = (8*p).cumsum(-1)[:, None, :]
            u = gen.random((size, width, 1))
            seen = np.diff(np.floor(a+u), axis=-1, prepend=0) > 0
        elif route == "same":
            seen = ((gen.random((size, width, 1)) >= p.cumsum(-1)[:, None, :]).sum(-1)[..., None] == pref)
        else:
            caps = 8*p
            tau = np.minimum(1,(np.cumsum(np.sort(caps),axis=1)[:, 1:]/np.arange(1,8)).min(1))
            incl = np.minimum(tau[:, None], caps)
            incl = np.minimum(incl, np.maximum(0, (7*tau)[:, None]-(incl.cumsum(1)-incl)))
            omit = (tau[:, None]-incl).cumsum(1)[:, None, :]
            draw = gen.random((size, width))
            chosen = (draw[:, :, None] >= omit).sum(-1)
            full = draw < tau[:, None]
            res = (caps-incl)/(8-7*tau[:, None])
            slots = (gen.random(exposure.shape)[..., None] >= res.cumsum(-1)[:, None, None, :]).sum(-1)
            seen = np.where(full[:, :, None], (chosen[:, :, None] != pref) |
                            (slots[..., :1] == pref), False)
            slots[full] = np.broadcast_to(slots[..., :1], slots.shape)[full]
            np.put_along_axis(seen, slots, True, axis=-1)
        coin = gen.integers(0, 8+r+c, (size, width))
        z = np.where(coin < 8, coin, np.where(coin < 8+r, truth, h))
        hit = np.take_along_axis(seen, z[..., None], axis=-1)[..., 0]
        observed = np.where(hit[..., None], z[..., None] == pref, ~seen)
        full = seen.sum(2) >= 7
        known = observed.sum(2) == 1
        base = observed.sum(2)+c*(observed*(pref == h)[:, None, :]).sum(2)
        multiplier = {"full":full, "hit":hit, "all":True, "known":known}[rule]
        w += np.einsum("ijk,ij->ik", observed, np.log1p(r/base)*multiplier)
        totals += [full.mean(), hit.mean(), known.mean(), (h == truth).mean(), p[rows, truth].mean()]
    v = np.exp(w-w.max(1, keepdims=True))
    mass = (v/v.sum(1, keepdims=True))[rows, truth]
    return np.r_[mass.mean(), ((w[rows,truth] > w[:, :1])).mean(), (mass < .01).mean(),
                    (1-(1-mass)**64).mean(), totals/visits]


if __name__ == "__main__":
    for lead in (1, 8):
        for rule, route in (("full","iid"),("full","opt"),("full","spread"),("all","iid"),
                            ("all","opt"),("all","spread"),("hit","opt"),("known","opt"),("all","same")):
            print(lead, rule, route, pilot(rule, route, lead, 2, 4, 5).round(4), flush=True)
    for rule, route in (("hit", "spread"), ("all", "spread"), ("full", "opt"), ("full", "iid")):
        print(rule, route, pilot(rule, route, 8, 2, 4, 5, 4096, 6, 23, 777).round(5))
