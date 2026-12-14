"""Qwen writes cross terms used by the compiler and by its replacement."""

import json
from time import perf_counter

from .domain import HERE
from .offspring import start
from .patches import Author
from .wrap import CUES

KEY = 9331
FILE = HERE/f"wrap-bank-{KEY}.json"
QUESTION = """Design a value function to help a register compiler remain extensible.
Every new flag needs a pair of pulses. Each pulse swaps two pairs of lanes. We keep one pair of left and right swap instructions for every possible failed flag set. A candidate extension is allowed only when its two pulses send ALL those pairs and the original pair to commuting pairs by conjugation. The new state includes all transformed pairs as well as the old ones. Left and right instructions commute when their 4-lane supports are disjoint, equal or overlap in a shared swap. The original supports conflict at lanes 0 and 1. We must survive as many rounds of random offers as possible.
Summary features for the new state, excluding the original pair:
A log state count. B active lanes. C lanes used on both sides. D new lanes outside the initial 6. E,F average and minimum size of left/right unions. G,H same for intersections. I fraction disjoint. J fraction with equal supports. K mean new lanes used per pair. L,M average and minimum lane retention on the two sides. N,O same for exact original instructions.
Mark every ordered left-right lane pair occurring together. P mark count per lane. Q diagonal count. R marks on original 6. S incidence on 0,1. T marks present in both directions. U squared row/column counts. V fully covered lanes. W lanes in every support. X count of {0,1} used on both sides.
A linear model already includes these. Write four nonlinear features as products of two standardized features each. A regression will learn their signs and weights. Choose eight distinct feature letters in order, paired consecutively, then |."""
THEMES = ("Think about future conflicts caused by reusing a lane.",
          "Think about how to stop the number of distinct pairs from exploding.")


class Writer(Author):
    window = 448
    batch = 8
    grammar = (CUES,)*8 + ("|",)
    distinct = (CUES,)


def columns(draws):
    selected = set()
    for batch in draws:
        for line in batch["raw"]:
            if len(line) != 9 or len(set(line[:8])) != 8 or line[-1] != "|":
                raise ValueError("bad feature program")
            for t in range(0, 8, 2):
                selected.add(tuple(sorted(map(CUES.index, line[t:t+2]))))
    return sorted(selected)


def main():
    if FILE.exists():
        raise FileExistsError(FILE)
    clock = perf_counter()
    origin = start([])
    writer = Writer()
    draws = [writer.draw(KEY, i, QUESTION+" "+q)[1] for i, q in enumerate(THEMES)]
    files = ["wrap_bank.py", "wrap.py", "domain.py", "proposer.py", "editor.py",
             "patches.py", "offspring.py"]
    data = dict(key=KEY, model=origin["weights"], temperature=origin["temperature"],
                sources={f: origin["sources"][f] for f in files},
                setup=writer.setup, draws=draws, seconds=perf_counter()-clock,
                window=writer.window, columns=columns(draws))
    payload = json.dumps(data, sort_keys=True, allow_nan=False)
    with FILE.open("x") as f:
        print(payload, file=f)
    print("features", len(data["columns"]), [r["raw"] for r in draws], data["seconds"])


if __name__ == "__main__":
    main()
