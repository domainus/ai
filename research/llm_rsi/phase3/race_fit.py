"""Six self-application steps. Freeze every optimizer before public transfer."""

from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import domain as d, race_parts as parts, race_program as u

KEY = 9326
ROUNDS = 6
ELECTIONS, EXAMPLES, QUESTIONS, JURY = 48, 12, 2, 8
FILE = d.HERE/f"race-fit-{KEY}.json"


@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    labels: np.ndarray
    future: np.ndarray

    def outcomes(self, rules):
        j = u.choose(self.x, self.labels, rules)
        return np.take_along_axis(self.future, j, 1)


def sample(rng, trials, n, exams=JURY):
    q = rng.integers(len(trials), size=n)
    labels, cells = u.indices(rng, n)
    decks = rng.random((n, trials.shape[2])).argsort(1)[:, :QUESTIONS+exams]
    obs = trials[q[:, None, None], cells[:, :, None], decks[:, None, :QUESTIONS]]
    future = trials[q[:, None, None], np.arange(64)[None, :, None], decks[:, None, QUESTIONS:]]
    return Panel(u.design(-obs), labels, (future == 0).mean(2))


def election(panel, books, labels, cells):
    scores = panel.outcomes(books).reshape(len(labels), EXAMPLES, 64).swapaxes(1, 2)
    obs = np.take_along_axis(scores, cells[:, :, None], 1)
    return Panel(u.design(obs), labels, scores.mean(2))


def pick(panel, voter):
    if voter is None:
        # Full-information ceiling. Tie order is independent of mutation width.
        score = np.take_along_axis(panel.future, panel.labels, 1)
        return panel.labels[np.arange(len(score)), score.argmax(1)]
    return u.choose(panel.x, panel.labels, [voter])[:, 0]


def update(candidates, ids):
    chosen = candidates[ids].mean(0)
    return chosen/np.linalg.norm(chosen)


def fit(a, key=KEY):
    algorithms = {"live": 0, "fixed": 0, "once": 0, "factor": 0, "ordinal": 0, "full": 0}
    books = {k: [u.G0/np.linalg.norm(u.G0)] for k in algorithms}
    records = []
    for g in range(1, ROUNDS+1):
        rng = np.random.default_rng(d.seed("fit", key, g))
        panel = sample(rng, a, ELECTIONS*EXAMPLES)
        labels, cells = u.indices(rng, ELECTIONS)
        noise = rng.normal(size=(3, 3, 8))
        ballot = {}
        for name, history in books.items():
            w = history[-1]
            candidates = u.variations(w, noise, .85/np.sqrt(g))
            meta = election(panel, candidates, labels, cells)
            rules = dict(live=w, fixed=history[0], once=history[min(g-1, 1)],
                         factor=u.FIXED["add"], ordinal=u.FIXED["ordinal"], full=None)
            ids = pick(meta, rules[name])
            history.append(update(candidates, ids))
            ballot[name] = dict(votes=ids.tolist(), score=float(meta.future[np.arange(ELECTIONS), ids].mean()))
            if name == "live":
                ballot[name]["swaps"] = {k: dict(votes=(j := pick(meta, voter)).tolist(),
                                              value=update(candidates, j).tolist())
                                        for k, voter in {**rules, "lag": history[max(0, g-2)]}.items()}
        records.append(ballot)
    return {k: np.array(v) for k, v in books.items()}, records


def main():
    if FILE.exists():
        raise FileExistsError(FILE)
    start = perf_counter()
    a, _ = parts.read(parts.FIT)
    books, records = fit(a)
    data = dict(key=KEY, records=records, rules={k: v.tolist() for k, v in books.items()},
                seconds=perf_counter()-start)
    files = ("race_fit.py", "race_program.py", f"race-parts-{parts.FIT}.json")
    data["sources"] = {name: sha256((d.HERE/name).read_bytes()).hexdigest() for name in files}
    print(data["seconds"])
    with FILE.open("x") as file:
        print(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")), file=file)


if __name__ == "__main__":
    main()
