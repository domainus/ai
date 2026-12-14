"""Public verification programs written by the local Qwen3-4B model."""

import json
from time import perf_counter

import numpy as np

from .domain import HERE
from .offspring import start
from .patches import Author

KEY = 9190
OUT = HERE / f"probe-menu-{KEY}.json"
LOCAL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PATH = "abcdefghijklmnopqrstu"
PROMPT = """Find which move first ruined an optimal XOR circuit. Every move is row XOR or column XOR between neighbors. Each lowers a gate bound by one. Some destroy the last optimal solution. A failed path is truncated when a mandatory group of possible moves is empty. Proven safe moves were removed. Give a risk score for each remaining step. Use a sum of four signed coefficients on standardized signals, then tanh. Higher means more likely the FIRST fatal mistake.

Use two context signals:
a length, b fraction through path, c log prior candidates, d log remaining, e log real steps until proof, f last real step, g penultimate candidate, h third last, i first, j touches final proof, k on failed boundary, l distance to it, m move in mandatory group, n in group of size two, o group size or zero, p smallest group before, q smallest after, r singleton groups before, s after, t legal choices, u touches proof divided by remaining length including self.

Use two local signals relative to the average available move:
A ones saved, B diagonal restored, C finished rows gained, D singleton gain, E relative savings, F fractional gain, G gain in inverse weight, H target contains source position, I source diagonal, J singleton source, K target column weight, L source column weight, M new weight, N source weight, O views with weight decrease, P mutual inclusion, Q diagonal span saved, R span saved, S sides cleared, T endpoint gain, U savings on source side, V source on that side, W target touches that side, X that side cleared, Y pivot distance, Z reverse also allowed.

{hint}
Return sign digit lowercase, sign digit lowercase, sign digit uppercase, sign digit uppercase then |. No repeated letters."""
HINTS = ("Look for indirect causes of a late contradiction.",
         "Look for subtle mistakes that seem to simplify the circuit.",
         "Look for actions that prematurely remove promising moves.")


class Writer(Author):
    window, batch = 512, 16
    grammar = ("+-", "123456789", PATH)*2 + ("+-", "123456789", LOCAL)*2 + ("|",)
    distinct = (PATH, LOCAL)


def parse(line):
    if (len(line) != len(Writer.grammar) or any(c not in a for c, a in zip(line, Writer.grammar))
            or len(set(line[2::3])) != 4):
        raise ValueError("invalid program")
    w = np.zeros(len(PATH)+32)
    for i in range(0, 12, 3):
        w[(PATH+LOCAL).index(line[i+2])] = int(line[i:i+2])
    return w / np.linalg.norm(w)


def programs(data):
    return np.stack([parse(line) for draw in data["draws"] for line in draw["raw"]])


def write():
    clock = perf_counter()
    info = start([])
    gen = Writer()
    draws = []
    for h, hint in enumerate(HINTS):
        _, draw = gen.draw(KEY, h, PROMPT.format(hint=hint))
        for line in draw["raw"]:
            parse(line)
        draws.append(draw)
        print(h, draw["unpadded"], draw["seconds"], draw["raw"][:2])
    files = ("domain.py", "proposer.py", "offspring.py", "patches.py", "probe_menu.py")
    return dict(key=KEY, model=info["weights"], temperature=info["temperature"], setup=gen.setup,
                hashes={p: info["sources"][p] for p in files}, draws=draws,
                forwards=len(draws)*gen.batch*(gen.window-1+len(gen.grammar)),
                seconds=perf_counter()-clock)


if __name__ == "__main__":
    if OUT.exists():
        raise FileExistsError(OUT)
    result = write()
    with OUT.open("x") as f:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False), file=f)
