"""Design-stage multinomial check of credit allocation at a fixed total conditional variance."""

import numpy as np


def trial(prior, h, mode, *, offset=5, b=176, n=8192, visits=6, target=0):
    r = np.random.default_rng(9104828+prior+h+offset)
    x = np.zeros((n, 8), int)
    x[:, 1] = prior
    rate = np.full(8, 1/32.)
    out = []
    for g in range(1, visits+1):
        rate[1] = .5+.25/(g+offset)
        rate[target] = 7/8
        w = (65/64.)**(x-x.max(1, keepdims=True))
        c = r.multinomial(b, w/w.sum(1, keepdims=True))
        a = np.floor(c*rate+r.random(x.shape)).astype(int)
        if mode == "all":
            qyes, qno = a, c-a
        else:
            order = np.argsort(-x, kind="stable") if mode not in ("lowest", "lowest-") else np.argsort(x, kind="stable")
            blocks = (c-a, a) if mode.endswith("-") else (a, c-a)
            y = np.stack([np.take_along_axis(k, order, axis=1) for k in blocks], 2).reshape(n, 16)
            q = b//2
            raw = np.minimum(y, (q-y.cumsum(-1)+y).clip(0))
            restore = np.argsort(order, axis=1)
            subset = tuple(np.take_along_axis(k, restore, axis=1) for k in (raw[:, ::2],raw[:, 1::2]))
            qyes, qno = subset[::-1] if mode.endswith("-") else subset
        x += 2*a-c-qyes+qno+h*(r.binomial(qyes, 1/h)-r.binomial(qno, 1/h))
        probs = (65/64.)**(x-x.max(1, keepdims=True))
        p = probs[:, target]/probs.sum(1)
        out.append((p.mean(), (x[:, 0] > x[:, 1]).mean(), (p < .01).mean()))
    return np.array(out)


if __name__ == "__main__":
    for prior in (75, 90, 105, 120, 135):
        for h in (4, 8, 16, 32):
            cells = [trial(prior, 1, "all"), trial(prior, h, "all")]
            cells += [trial(prior, 2*h-1, mode) for mode in ("highest","highest-", "lowest","lowest-")]
            print(prior, h," ".join(f"{arm[-1, 0]:.3f}/{arm[-1, 1]:.3f}/{arm[-1, 2]:.2f}" for arm in cells))
