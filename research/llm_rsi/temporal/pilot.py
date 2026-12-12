"""Exploratory design sensitivity only. No trial draws, neural checkpoints or prompts."""

import numpy as np


def pilot():
    rng = np.random.default_rng(92846)
    n = 16384
    for start in (0, 45, 90, 135):
        for schedule in ("774000", "000477", "333333", "000000", "777777", "707040", "070704", "733212"):
            z = np.zeros((n, 8), np.int64)
            z[:, 1] = start
            stats = []
            for level in schedule:
                prob = (65/64)**(z-z.max(-1, keepdims=True))
                prob /= prob.sum(-1, keepdims=True)
                trials = rng.multinomial(176, prob)
                rates = [.875, (25-3*int(level))/32]+[(1+3*int(level)/7)/32]*6
                z += 2*rng.binomial(trials, rates)-trials
                prob = (65/64)**(z-z.max(-1, keepdims=True))
                prob /= prob.sum(-1, keepdims=True)
                stats.append(prob[:, 0].mean())
            print(start, schedule, *[round(x, 3) for x in stats],
                  "loss", round((z[:, 1] > z[:, 0]).mean(), 4))


if __name__ == "__main__":
    pilot()
