"""Public 9338. Exhaust the finite obstruction and replay the generated programs."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from . import and_tree, and_word as w, hinge as h, hinge_bound as b, tower_tree, tower_check


def verify():
    bounds = b.separate()
    bounds["projected"] = b.relaxed()
    tables = {}
    for n in range(2, 21):
        code = h.template(n)
        if w.counts(n, code) != tuple(h.price(j) for j in range(n)):
            raise ArithmeticError("bad weights")
        tables[n] = tower_check.table(n, code)
    sizes = (8, 12, 16, 41, 45, 64, 128, 141, 256, 1024, 10**6, 10**12)
    costs = {n: [and_tree.cost(n), tower_tree.cost(n, True), h.cost(n)] for n in sizes}
    expanded = h.compile_and(1024)
    if len(expanded) != h.cost(1024):
        raise ArithmeticError("incorrect expansion price")
    return dict(census=bounds, assignments=tables, exponent=h.exponent(), costs=costs,
                order=["51A", "51C", "51D"], samples=tower_check.samples(1024, expanded),
                first_win=next(n for n in range(1, 65) if h.cost(n) < tower_tree.cost(n, True)),
                sha256=sha256(bytes(u for i, p in expanded for u in (i//256, i%256, *p))).hexdigest())


if __name__ == "__main__":
    start = perf_counter()
    base = Path(__file__).parent
    record = verify()
    record["seconds"] = round(perf_counter()-start, 3)
    record["sources"] = {x+".py": sha256((base/(x+".py")).read_bytes()).hexdigest() for x in
                         ("and_word", "and_census", "and_tree", "tower", "tower_tree",
                          "tower_check", "hinge", "hinge_bound", "hinge_check")}
    with (base/"hinge-9338.json").open("x") as f:
        print(json.dumps(record, indent=2), file=f)
    print(record["census"], record["costs"], record["seconds"])
