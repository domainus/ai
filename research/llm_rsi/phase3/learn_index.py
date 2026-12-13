"""Transfer only a synthesized matcher. Relearn every proof from an empty index."""
from collections import Counter
from random import Random

from . import fold, foundry as f, matcher_audit as audit, motif, obstruction as o, preplan as p
from .domain import seed

ARMS = ("strong", "one")


class Panel(p.Matcher):
    def __init__(self, code):
        super().__init__(code)
        self.negatives = []
        self.positive = 0

    def test(self, a, b):
        ok = super().test(a, b)
        # Audit both conditions, even where the learner sees only one selected rejection.
        if fold.align(a, b) is None:
            self.negatives.append((a, b))
        elif ok:
            self.positive += 1
        else:
            raise ValueError("eliminated a true map")
        return ok


def school(agenda, key, menus, author, regime, live):
    if regime not in ARMS:
        raise ValueError("regime")
    lib, rules, transcript, seen = fold.Library(), motif.Sketch(()), [], []
    for j, group in enumerate(agenda):
        index = lib.prefix(len(lib.facts))
        check = Panel(rules if live else motif.Sketch(()))
        stats, row = Counter(), []
        for i, g in enumerate(group):
            proof, cost, deps = p.candidate(g, index, menus[j], seed(key, "search", j, i),
                                            "one", stats, check)
            if proof is not None:
                lib.add(fold.Fact(g, proof))
            stats["work"] += cost
            row.append([cost, list(deps), f.fingerprint(proof)])
        errors = check.negatives if regime == "strong" else check.errors
        delta = [motif.parity(a) ^ motif.parity(b) for a, b in errors]
        seen.extend(delta)
        if stats["pairs"] != len(check.negatives)+check.positive:
            raise ValueError("lost proposal")
        log = dict(stats=stats, pairs=len(check.negatives), positive=check.positive, added=delta,
                   count=len(lib.facts), trace=row)
        if j > 0:  # no premise exists before the first wave
            suggestions = author.offer(key, j, rules, seen)
            words = [w.removesuffix("|") for w in suggestions["raw"]]
            rules, scores = motif.choose(rules, seen, words)
            log.update(llm=suggestions, scores=scores)
        log["words"] = rules.words
        transcript.append(log)
    return transcript


def exports(history, key):
    out = {"g0": motif.Sketch(()), "degree": p.degree, "digest": motif.hashed, "exact": fold.signature}
    rng = Random(seed(key, "draw-index"))
    out["random"] = motif.Sketch(tuple("".join(rng.sample(motif.ALPHABET, 3)) for _ in range(5)))
    for regime in ARMS:
        for suffix in ("live", "static"):
            rows = history[regime+"."+suffix]
            for k in range(2, f.STEPS+1):
                if suffix == "live" or k == f.STEPS:
                    name = f"{regime}.g{k}" if suffix == "live" else f"{regime}.static"
                    # The learner receives no model, margin, graph, solver weight or training trace.
                    out[name] = motif.Sketch(tuple(rows[k-1]["words"]))
    return out


def independent(key, past, distinct=False):
    """Exclude even unlabeled whole-statement overlap in the new discovery batch."""
    forbidden = p.Plan()
    for group in past:
        for graph in group:
            forbidden.assume(graph)
    new = [[] for _ in range(f.STEPS)]
    origins = []
    for i in range(f.LINES):
        for trial in range(128):
            source = seed(key, "different", i, trial)
            seq = f.chain(source, i)[:f.STEPS]
            if all(forbidden.match(x.g) is None for x in seq):
                break
        else:
            raise ValueError("no disjoint practice")
        for j, crit in enumerate(seq):
            new[j].append(o.shuffle(crit.g, Random(seed(key, "shuffle", i, j))))
            if distinct:
                forbidden.assume(crit.g)
        origins.append(source)
    return new, origins


def graduates(agenda, incoming, menus, key):
    libraries, reports, cache = {}, {}, {}
    for name, code in incoming.items():
        if code not in cache:
            cache[code] = audit.active(agenda, menus, key, code)
        lib, row = cache[code]
        libraries[name] = lib
        reports[name] = dict(**row, library=f.fingerprint(lib.facts))
    fixed, frozen = p.plan(agenda, menus, key, "one", p.Matcher(fold.signature))
    libraries["offline"] = fixed
    reports["offline"] = dict(**frozen, library=f.fingerprint(fixed.facts))
    return libraries, reports
