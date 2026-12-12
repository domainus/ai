"""Exploratory skew pilot. One wrong favorite, one truth, six other residues."""

import numpy as np


def trial(lead, gain, skew, b=176, n=4096, steps=6, offset=5):
    stream = np.random.default_rng(502115+lead+b)
    rate = np.full(8, 1/32.)
    rate[0] = 7/8
    x = np.zeros((n, 8), int)
    x[:, 1] = lead
    for g in range(1, steps+1):
        rate[1] = .5+.25/(offset+g)
        w = (65/64.)**(x-x.max(1, keepdims=True))
        c = stream.multinomial(8, (w/w.sum(1, keepdims=True))[:, None, :], size=(n, b//8))
        k = np.floor(c*rate+stream.random(c.shape)).astype(int)
        p, m = k.sum(1), (c-k).sum(1)
        r = np.minimum(p, m)
        d = p-m
        h = np.maximum(0, gain*(p+m)**2-d*d)/4
        h = np.minimum(h, r*r)
        u = np.floor(h/np.maximum(1,r))
        prob = (h+u*(u+1))/np.maximum(1, (r+u)*(r+u+1))
        big = (h-r*u)/(r+u+1)
        coin = stream.random(p.shape)
        y = np.where(coin < prob, -r, u+(coin >= 1-big))
        if type(skew) == int:
            # Give a leading residue a rare large negative change only when far ahead.
            second = np.partition(x,-2,axis=1)[:, -2]
            y = np.where(x-second[:,None] >= skew,y,-y)
        elif skew == "plus":
            y = -y
        elif skew == "center":
            y = r*((coin < h/np.maximum(1,r*r))*(1-2*(stream.random(r.shape) < .5)))
        x += (d+2*y).astype(int)
    w = (65/64.)**(x-x.max(1, keepdims=True))
    mass = w[:, 0]/w.sum(1)
    return tuple(float(round(a, 3)) for a in (mass.mean(), (x[:, 0] > x[:, 1]).mean(), (mass < .01).mean(), (1-(1-mass)**64).mean()))


if __name__ == "__main__":
    for lead in (75,90,105,120,135,150,180):
        print("lead",lead,"signed",trial(lead,0,"minus"),flush=True)
        for gain in (1/32,1/16,1/8,1/4,1/2):
            print(gain,*[trial(lead,gain,skew) for skew in ("minus","plus","center")],flush=True)
