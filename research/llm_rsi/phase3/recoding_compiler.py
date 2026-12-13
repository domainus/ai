"""Wire synthesis and test extraction. No assignment scores used to learn."""
from functools import lru_cache
from itertools import product

import numpy as np

from . import recoding as r

FORMS = tuple(map("".join, product(r.GATES, repeat=2)))


@lru_cache(1)
def catalog():
    """Compile every distinct two-gate truth table once in form, wire order."""
    abcde = r.SIGN[r.WIRES.T]
    columns, codes, starts = [], [], [0]
    for pair in FORMS:
        new = r.gate(pair[1], r.gate(pair[0], *abcde[:3]), *abcde[3:])
        first = np.unique(np.packbits(new > 0, axis=1), axis=0, return_index=True)[1]
        first.sort()
        columns.append(new[first])
        codes.extend(pair+"".join(r.FLAGS[i] for i in r.WIRES[j]) for j in first)
        starts.append(len(codes))
    return tuple(codes), np.vstack(columns).astype(np.float32), tuple(starts)


def histogram(words, labels):
    if words.shape != labels.shape or words.ndim != 2 or words.shape[1] > 1024:
        raise ValueError("expected paired small audits")
    hist = np.zeros((len(words), len(r.WORDS)), dtype=np.float32)
    np.add.at(hist, (np.arange(len(words))[:, None], words), labels)
    return hist


def compile_all(words, labels, width=128):
    """All forms and wires. Signed integer votes using exact small FP32 sums."""
    codes, tab, _ = catalog()
    h = histogram(words, labels)
    best = np.empty(len(h), dtype=int)
    for i in range(0, len(h), width):
        best[i:i+width] = (h[i:i+width]@tab.T).argmax(1)
    return tuple(codes[i] for i in best)


def choices(words, labels, forms):
    if len(words) != len(forms) or words.shape != labels.shape:
        raise ValueError("each offer needs its own forms")
    return tuple(max((r.synthesize(f, w, y) for f in menu), key=lambda row:row[1])[0]
                 for w,y,menu in zip(words, labels, forms, strict=True))


def teach(lesson, library, **kwargs):
    return lesson.encoded*r.bind(lesson.audit, library, **kwargs)


def fidelity(truth, hypotheses):
    return np.asarray([(r.table(t) == r.table(h)).mean() if h is not None else .5
                       for t,h in zip(truth, hypotheses, strict=True)])


def codebook(program):
    return r.BASE+tuple(h for h in program if h is not None)
