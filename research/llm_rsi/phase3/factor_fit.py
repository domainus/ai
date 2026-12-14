"""A cost gradient from sampled, verified output programs."""

import numpy as np

from . import factor_search as search


def contrast(lengths, scores):
    """Independent attempts on one job, with a leave-one-out baseline."""
    sizes = np.asarray(lengths, float)
    n = sizes.size
    if n<2 or sizes.ndim!=1 or len(scores)!=n:
        raise ValueError("need multiple independent attempts")
    return ((sizes-sizes.mean())@scores)/(n-1)


def estimate(jobs, table, key, count=8):
    diff, means, spread, work, steps = [], [], [], 0, 0
    for i,job in enumerate(jobs):
        paths = search.run(job,table,count,[key,i],gradient=True)
        paths.replay(job)
        diff.append(contrast(paths.sizes,paths.gradient))
        means.append(float(paths.sizes.mean()))
        spread.append(float(paths.sizes.std()))
        work+=int(paths.info[:,1].sum())
        steps+=int(paths.info[:,0].sum())
    return np.stack(diff), dict(size=float(np.mean(means)), sd=float(np.mean(spread)),
                                choices=steps, alternatives=work)
