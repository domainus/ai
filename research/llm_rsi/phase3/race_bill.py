"""Zero-shot transfer to a joint order with three independent suppliers."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import factory as f, factory_share as sh, race_program as u, race_read as read

KEY = 9328
FILE = f.HERE/f"race-bill-{KEY}.json"


def instance(rng, works, work):
    a = sh.market(rng, 7, works, 12)
    batches = a.plant.requests(rng, 96, 12)
    allocated = np.zeros((3, *batches.shape), np.uint8)
    for j, order in enumerate(batches):
        for b, ids in enumerate(rng.permutation(np.flatnonzero(order)).reshape(3, 4)):
            allocated[b, j, ids] = 1
    supplier = []
    for orders in allocated:
        plans = []
        for method in ("list", "live", "sqrt", "inverse"):
            keys = rng.bit_generator.random_raw((4, a.m))
            base = work.run(a.plant, a.roots, keys[0], a.cost)
            for tape in keys[1:]:
                base = a.edit(base, a.prices(base, method), tape, work)
            plans.append(a.link(orders, base))
        supplier.append(np.stack(plans)[rng.permutation(4)])
    i, j, k = u.CROSS.T
    out = supplier[0][i] | supplier[1][j] | supplier[2][k]
    f.replay(a.plant, np.tile(batches, (64, 1)), out.reshape(-1, a.plant.count))
    costs = (out-batches) @ a.cost
    best = work.run(a.plant, batches, rng.bit_generator.random_raw(96), a.cost)
    f.replay(a.plant, batches, best)
    return costs, (best-batches) @ a.cost


def main():
    if FILE.exists():
        raise FileExistsError(FILE)
    start = perf_counter()
    rng = np.random.default_rng(KEY)
    work = sh.Work()
    all_rows = [instance(rng, w, work) for w in (3, 4, 5, 6)*6]
    table, joint = map(np.stack, zip(*all_rows, strict=True))
    choices, errors, _ = read.estimate(table, KEY, read.programs())
    scores = read.deployed(table, choices, False)
    files = [read.fit.FILE, *(f.HERE/x for x in ("race_bill.py", "race_read.py", "race_latin.py",
             "race_program.py", "factory.py", "factory_share.py", "factory.cpp", "inflate.py",
             "inflate_fast.py", "inflate_fast.cpp"))]
    data = dict(key=KEY, work=work.as_dict(), seconds=perf_counter()-start, mse=errors,
                quarter_bills=(4*table).astype(int).tolist(), joint=(4*joint).astype(int).tolist(),
                choices={k: ids.tolist() for k, ids in choices.items()}, fixed=scores,
                sources={x.name: sha256(x.read_bytes()).hexdigest() for x in files})
    print(data["seconds"], errors, scores["g6"])
    with FILE.open("x") as file:
        print(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")), file=file)


if __name__ == "__main__":
    main()
