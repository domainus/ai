"""Can teacher weights retained from practice substitute for student feedback?"""

import json

import numpy as np

from . import lessons as l, questions as q
from .editor import START


def evaluate(r, g=l.e.STEPS):
    recipe = [r["history"]["edit"][g-1]["recipe"]]

    def responses(role):
        return q.features(recipe, l.encode(r["seed"], role, r[role]))

    def weights(role):
        return q.lessons(responses(role), [x["credit"] for x in r[role]]).sum(2)

    ref = weights("practice").sum(1, keepdims=True)
    actual = weights("support")
    query = responses("query")
    signs = ((ref*actual).sum(-1) >= 0)
    full = q.predict(actual, query)[0]
    assert full.tolist() == r["selection"]["choices"][f"Q{g}"]
    fixed = np.broadcast_to(ref, actual.shape)
    result = {"nonnegative": int(signs.sum()), "disagree": int((np.ptp(full, 0) != 0).sum())}
    prior = q.features(recipe, q.coefficients(START)[None])
    for name, model in [("frozen", fixed), ("one_bit", np.where(signs[..., None], fixed, -fixed)),
                        ("start", np.broadcast_to(prior, actual.shape))]:
        selected = q.predict(model, query)[0]
        hits = np.take_along_axis(np.array(r["hits"])[None], selected[..., None, None], axis=3)
        result[name] = dict(matches=int((selected == full).sum()), total=int(hits.sum()),
                            rates=[v["mean"] for v in l.e.measure(hits, l.e.SIZES).values()])
    return result


if __name__ == "__main__":
    for p in sorted(l.e.HERE.glob("lessons-*.json")):
        r = json.loads(p.read_bytes())
        for g in sorted({next(iter(r["result"]["changed"]), l.e.STEPS), l.e.STEPS}):
            print(p.name, g, evaluate(r, g))
