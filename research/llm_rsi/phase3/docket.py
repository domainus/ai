"""Construct public proof workloads. The compiler receives only conditional deductions."""
from hashlib import sha256
from random import Random
from time import perf_counter

from . import obstruction as o, refutation as check, wheels
from .catalog import Index
from .domain import seed

WIDTH = 12
QUOTA = 8
CLIENTS = 8
RUNGS = (4, 8, 16, 32, 64, 128)


def demands(key, shift, n):
    order = list(range(n))
    Random(key).shuffle(order)
    return [1/(i+1)**(.85 if shift else 1.) for i in order]


def capture(proof_log, index, statement):
    # A conditional certificate can be checked once with named hypotheses.
    # Its bit mask must be contained in the actual library to discharge them.
    plans = index.plans(statement)
    conditions = []
    for pair, proof in sorted(plans.items()):
        leaves, required = check.verify(statement, proof, index.graphs, limit=2)
        if leaves != 2 or tuple(sorted(required)) != pair:
            raise ArithmeticError("invalid lemma plan")
        proof_log.update(repr((statement, proof)).encode())
        conditions.append((1 << pair[0]) | (1 << pair[1]))
    return conditions


def layer(key, prior, index, weights, n, shift, proof_log, existing=()):
    rng = Random(key)
    graphs, bodies, requirements = [], [], []
    for _ in range(n):
        for attempt in range(500):
            x, y = rng.choices(range(len(prior)), weights, k=2)
            body = wheels.splice(prior[x], prior[y], rng, fork=shift)
            g = o.shuffle(body.g, rng)
            if not any(True for _ in Index([*existing, *graphs]).matches(g)):
                break
        else:
            raise RuntimeError("could not draw fresh statements")
        rule = capture(proof_log, index, g)
        if ((1 << x) | (1 << y)) not in rule:
            raise AssertionError("missed constructive proof")
        graphs.append(g)
        bodies.append(body)
        requirements.append(rule)
    return bodies, graphs, requirements


def workload(key, shift):
    """Disjoint support and client randomness. Never issue a client as a registration goal."""
    start = perf_counter()
    proof_log = sha256()
    rims = (5, 7, 9) if shift else (3, 5, 7)
    level = [wheels.wheel(k) for k in rims]
    menu = [x.g for x in level]
    for i, g in enumerate(menu):
        check.verify(g, "wheel", (), 1)
        proof_log.update(repr((i, g)).encode())
    docket, users, decoys, size = [], [], [], []
    for k in range(len(RUNGS)+1):
        weights = (demands(seed(key, k, "weights"), shift, WIDTH) if k else [1]*len(rims))
        index = Index(menu)
        later, new, rule = layer(seed(key, k, "support"), level, index, weights,
                                 WIDTH, shift, proof_log)
        docket.append(rule)
        if k:
            sample, clients, success = layer(seed(key, k, "clients"), level, index, weights,
                                              CLIENTS, shift, proof_log, new)
            users.append(success)
            rng = Random(seed(key, k, "decoy"))
            neg, witness = wheels.switch(sample[0], rng)
            if (not check.valid(neg) or any(witness[i] == witness[j] for i, j in neg)
                    or capture(proof_log, index, neg) or check.mass(neg) != RUNGS[k-1]):
                raise AssertionError("false refutation or broken counterexample")
            decoys.append(sha256(repr((neg, witness)).encode()).hexdigest())
            size.append([o.size(g) for g in clients])
            if any(check.mass(g) != RUNGS[k-1] for g in clients):
                raise AssertionError("difficulty")
        menu, level = new, later
    return dict(key=key, shift=shift, proof_sha256=proof_log.hexdigest(),
                decoys=decoys, support=docket, clients=users, sizes=size,
                seconds=perf_counter()-start)
