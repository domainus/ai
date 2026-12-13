"""Public value of recovering a fresh convention. No learning algorithm or model calls."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import conventions as cv, crew, gradient_trial as gt
from .domain import seed, HERE
from .market_trial import save
from .profile_batch import unit

KEY = 7901
N = 48
ACC = (50, 80, 90, 95, 98, 100)


def exercise(depth):
    k = seed(KEY, depth)
    study = cv.school(seed(k, "panel"), N)
    coins = np.random.default_rng(seed(k, "errors")).random((*study.replies.shape, depth))
    cols, table = {}, {}
    for a in ACC:
        mask = np.prod(np.where(coins < a/100, 1, -1), -1)
        name = f"a{a}"
        cols[name] = cv.diagnose(study.replies*mask)
        table[name] = cv.theory(2*a/100-1, depth)
    cols.update(swap=np.roll(cols["a100"], 1, 0), exact=study.conventions)
    estimates = {name:cv.statistics(study, h) for name, h in cols.items()}
    vectors = {name:unit(cv.train(study.lessons, h)) for name, h in cols.items()}
    vectors["none"] = np.zeros_like(study.u)
    vectors["extra"] = vectors["none"]
    jobs = [(seed(k, "solve", i), u, {a:w[i] for a,w in vectors.items()},
             gt.RUNGS, {"extra":4}) for i,u in enumerate(study.u)]
    return jobs, dict(expected=table, observed=estimates)


def main():
    path = HERE/f"convention-screen-{KEY}.json"
    if path.exists():
        raise FileExistsError(path)
    begin = perf_counter()
    crew.kernel()
    jobs, check = [], {}
    for d in cv.DEPTHS:
        sample, check[d] = exercise(d)
        jobs.extend(sample)
    with ThreadPoolExecutor(7) as pool:
        results = gt.solve(pool, jobs)
    for k, v in results.items():
        print(k, v["work"][0], [round(p["mean"],4) for p in v["passes"].values()],
              v["passes"]["1"]["d"])
    code = {p.name:sha256(p.read_bytes()).hexdigest() for p in HERE.iterdir()
            if p.suffix in (".py",".cpp") or p.name == "CONVENTIONS.md"}
    save(path, dict(seed=KEY, code=code, stats=check, results=results,
                    seconds=perf_counter()-begin))


if __name__ == "__main__":
    main()
