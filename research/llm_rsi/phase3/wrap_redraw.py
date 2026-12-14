"""51B public sensitivity check. Change only futures after the chosen fork."""

from hashlib import sha256
import json
from time import perf_counter

import numpy as np

from . import wrap as w, wrap_train as tr, wrap_teach as t, wrap_trial as rpt
from .domain import HERE

KEYS = (9335, 9336)
FILE = HERE/"wrap-redraw-9336.json"


def redraw(exam, key):
    b, h, m, _ = exam.deck.shape
    sample = w.series(exam.n, key, b//2, h, m).repeat(2, axis=0)
    past = np.arange(h) <= exam.index[:, None]
    sample[past] = exam.deck[past]
    return t.Exam(exam.n, sample, exam.forced, exam.index, exam.work)


def refit(key, record, original):
    terms = tr.bases()["qwen"]
    exams = [redraw(q, [key, j]) for j, q in enumerate(original)]
    rules, scores = {}, {}
    for name in ("g0", "g1", "g6", "keep", "duo", "base"):
        teacher = np.array(record["rules"][name])
        x, y, work = tr.teach(exams, teacher)
        old = record["fresh"]["arms"][name]
        if tr.digest(x) != old["inputs"] or tr.digest(teacher) != old["teacher"]:
            raise ArithmeticError("changed fork or teacher")
        rule = t.fit(x, y, terms)
        scores[name] = dict(target=y.tolist(), changed=int(sum(y != old["target"])), work=work,
                            inputs=tr.digest(x), rule=tr.digest(rule))
        rules[name] = rule
    return rules, scores


def main():
    if FILE.exists():
        raise FileExistsError(FILE)
    start = perf_counter()
    record = json.loads(rpt.FILE.read_bytes())
    if record["passed"]:
        raise ValueError("not a follow-up to a failed pilot")
    original = tr.questions(tr.RESET, (15, 17), 256)
    series = [(n, rpt.decks(n, rpt.KEY)) for n in rpt.WIDTHS]
    common = {}
    for n, deck in series:
        fixed = np.full(deck.shape[:2], -1, np.int32)
        fixed[:, 0] = w.play(n, deck[:, :1].copy(), t.HAND["duo"]).pick[:, 0]
        common[n] = fixed
    rows = {}
    for key in (tr.RESET, *KEYS):
        if key == tr.RESET:
            rules = {name: np.array(record["students"][name]) for name in ("g1", "g6")}
            data = dict()
        else:
            rules, scores = refit(key, record, original)
            data = dict(refit=scores, free=rpt.contest(series, rules))
        data["fixed"] = rpt.contest(series, {k: rules[k] for k in ("g1", "g6")}, common)
        rows[key] = data
    files = (rpt.FILE, HERE/"wrap_redraw.py")
    data = dict(seconds=perf_counter()-start, rows=rows,
                hashes={f.name: sha256(f.read_bytes()).hexdigest() for f in files})
    with FILE.open("x") as f:
        print(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
