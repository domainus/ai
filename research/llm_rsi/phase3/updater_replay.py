"""Post hoc fixed-polynomial challenger from the 21A review, no new observations."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import crew, gradient_trial as assignment, updater as up, updater_trial as t
from .domain import HERE, seed
from .gradient_rule import fingerprint
from .market_trial import save
from .pilot import digest
from .profile_batch import unit


def twice(a, v, shift):
    for _ in range(2):
        v = up.back(a, up.apply(a, v))-shift*v
    return unit(v)


def challenger(key):
    rng = np.random.default_rng(seed(key, "parent"))
    truth = up.panel(rng, t.ROWS, t.WIDTH, .2)
    parts = []
    base = up.axis(t.ROWS, t.WIDTH)
    check = base
    for _ in range(6):
        u = unit(rng.normal(size=(t.ROWS, t.B, t.D)))
        x, y = [up.tape(rng, truth, u, t.N, t.Q) for _ in range(2)]
        check = unit(check+unit(up.credit(x, y, check)))
        parts.append((x+y)/2)
    fixed = twice(np.concatenate(parts, axis=1), base, t.D/(2*t.N))
    return {"polynomial":fixed, "G6":check}, truth


def main():
    path = HERE/f"updater-replay-{t.KEY}.json"
    if path.exists():
        raise FileExistsError("spent")
    before = perf_counter()
    lock = json.loads((HERE/f"updater-rules-{t.KEY}.json").read_text())
    teachers, truth = challenger(t.KEY)
    kids, target, logs = t.children(t.KEY, teachers, truth)
    if (logs["G6"] != lock["logs"]["G6"] or
            any(fingerprint(kids[a]) != lock["ids"][a] for a in ("clean", "given"))):
        raise ArithmeticError("different parent or replacement")
    def select(job):
        k, u, actors, rungs, _ = job
        return k, u, {"polynomial":actors["polynomial"]}, rungs, {}
    kids["G0"] = kids["G6"]  # unused in select, required by the shared Extra constructor
    crew.kernel()
    work = map(select, t.tasks(t.KEY, kids, target))
    with ThreadPoolExecutor(7) as pool:
        scores = assignment.solve(pool, work)["polynomial"]
    save(path, dict(seed=t.KEY, lock=digest(lock), code=sha256(Path(__file__).read_bytes()).hexdigest(),
                    scores=scores, log=logs["polynomial"], seconds=perf_counter()-before))
    print(scores["work"], scores["passes"])


if __name__ == "__main__":
    main()
