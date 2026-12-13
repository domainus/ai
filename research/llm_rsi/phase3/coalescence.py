"""Can the public 7101 decisions be made without building the intermediate teacher?"""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from . import autodidact as u, clash, credit as c, downstream as d, intervene, self_update as s
from .domain import HERE, seed
from .pilot import digest


def audit(job):
    key, j, row, logs, old = job
    identity = seed(key, "course", j)
    offers = row["draw"]["raw"]
    slates, lessons = d.batch(seed(identity, "blank"), offers)
    fresh, inputs = d.lesson(seed(identity, "fresh"), s.PRACTICE, offers)
    if lessons != row["lessons"] or inputs != row["fresh"]:
        raise ValueError("practice replay")
    examples = []
    for i in range(s.EXAM):
        task = intervene.build(seed(seed(key, "exit", j), i), True)
        examples.append(clash.expand(clash.signals(task), offers))
    out = {}
    for r in s.REGIMES:
        # Direct calculation from the uniform-action covariance identity.
        g = np.mean([x.T @ (y-y.mean(0))/(len(y)*c.TEMP) for x, y in slates[r]], axis=0)
        b = c.fit(fresh[r])
        product = b @ g
        left, sigma, right = np.linalg.svd(product, full_matrices=False)
        dominant = np.outer(left[:, 0], right[0])*sigma[0]
        # Moving g into the response first changes only the scalar in fit.
        one = c.fit([(x, y @ g) for x, y in fresh[r]])
        if not np.allclose(u.unit(one.ravel()), u.unit(product.ravel()), atol=1e-10):
            raise ArithmeticError("fit inequivalence")
        summary = {}
        for label, t in d.actors(logs[r]).items():
            expect = old[f"{r}-double-{label}"]
            if np.linalg.norm(g @ t) < 1e-8:
                raise ArithmeticError("blank step at cutoff")
            exact = clipped = certified = 0
            for x, chosen in zip(examples, expect, strict=True):
                exact += int((x @ one @ t).argmax() == chosen)
                clipped += int((x @ dominant @ t).argmax() == chosen)
                diff = x[chosen]-np.delete(x, chosen, axis=0)
                envelope = np.linalg.norm(diff @ (product-dominant), axis=1)*np.linalg.norm(t)
                certified += int(np.all(diff @ dominant @ t > envelope+1e-9))
            if exact != len(examples):
                raise ArithmeticError("decision mismatch")
            summary[label] = dict(exact=exact, top=clipped, margin=certified)
        out[r] = dict(singular=sigma.tolist(), energy=float(sigma[0]**2/(sigma @ sigma)),
                      cases=summary)
    return out


def run():
    data = json.loads((HERE/"credit-7101.json").read_bytes())
    result = data["results"]
    if (digest(data["courses"]) != data["lock"] or digest([data["offers"], data["logs"]]) != data["history"]
            or digest(np.array(result["picks"]).T.tolist()) != result["lock"]):
        raise ValueError("binding mismatch")
    actions = dict(zip(result["order"], result["picks"], strict=True))
    jobs = [(data["key"], i, row, data["logs"], {k: v[i*s.EXAM:(i+1)*s.EXAM] for k, v in actions.items()})
            for i, row in enumerate(data["courses"])]
    with ProcessPoolExecutor(max_workers=6) as pool:
        return list(pool.map(audit, jobs))


if __name__ == "__main__":
    output = run()
    print(json.dumps(output, sort_keys=True, allow_nan=False, separators=(",", ":")))
