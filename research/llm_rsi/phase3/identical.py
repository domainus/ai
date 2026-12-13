"""Pair a compiler and a challenger under a common uniform order at each layer."""
import argparse
from fractions import Fraction as F
from functools import lru_cache
import json

from .compiler import School, menus
from .domain import HERE


def coincidence(school, left, right):
    """Exact probability that all purchased sets coincide, including all downstream rounds."""
    @lru_cache(None)
    def common(i, mask):
        if i == len(school.table):
            return F(1)
        opts = menus(int(school.table[i][mask]))
        scores = school.values[i][opts]
        x, y = scores @ left, scores @ right
        a, b = x == x.max(), y == y.max()
        return (sum((common(i+1, int(z)) for z in opts[a & b]), F(0))
                / int((a | b).sum()))
    return common(0, 7)


def examine(record, effect):
    data = {}
    for mode, history in record["history"].items():
        study = []
        for g, row in enumerate(history["self"]):
            schools = [School(w["key"], w["support"]) for w in record["practice"][g]]
            offers = row["candidates"]
            hits = effect["trials"][mode][g]["transfer"]
            for i, actor in enumerate(offers[1:], 1):
                p = [coincidence(s, offers[0], actor) for s in schools]
                study.append(dict(g=g+1, offer=i, common=list(map(str, p)),
                                  blind=all(t == 1 for t in p), delta=hits[i]-hits[0]))
        data[mode] = study
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    key = parser.parse_args().seed
    source = json.loads((HERE/f"academy-{key}.json").read_bytes())
    intervention = json.loads((HERE/f"review-effect-{key}.json").read_bytes())
    rows = examine(source, intervention)
    for mode, detail in rows.items():
        late = [x for x in detail if x["g"] > 2]
        print(mode, "blind / all", sum(x["blind"] for x in late), len(late),
              "blind better / better", sum(x["blind"] and x["delta"] > 0 for x in late),
              sum(x["delta"] > 0 for x in late))
    with (HERE/f"coincidence-{key}.json").open("x") as f:
        json.dump(rows, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
