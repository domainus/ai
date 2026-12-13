"""History-dependent experiment selection in a fixed eight-probe round."""
from functools import lru_cache

from . import links, shortlist as h

ZONES = "EKNPFCRSDAIX"
ROUTE = "VUMBH"
WEIGHTS = "TCDMXPLBYQWHJ"
MAX = 8
OLD = (-1000,)+(0,)*12


@lru_cache(1)
def kernel():
    return h.compile_kernel("inquiry", "inquire")


def setup(prior, recipe=()):
    if isinstance(prior, str):
        if set(prior)-set(WEIGHTS):
            raise ValueError("unknown feature")
        prior = tuple(prior.count(c) for c in WEIGHTS)
    if (len(prior) != len(WEIGHTS) or len(recipe)>MAX
            or (prior != OLD and any(type(v) is not int or abs(v)>32 for v in prior))):
        raise ValueError("structure")
    steps = []
    for code in recipe:
        if len(code)!=4 or code[0] not in "+-" or code[1] not in "123456789" or code[2] not in ZONES or code[3] not in ROUTE:
            raise ValueError("acquisition")
        steps.extend((ZONES.index(code[2]), ROUTE.index(code[3]), int(code[0]+"1")*(1<<(int(code[1])-1))))
    return tuple(prior)+tuple(steps)+(0,)*(3*MAX-len(steps))


def solve(problem, menu, table, cap, key, setting):
    if (len(setting) != len(WEIGHTS)+3*MAX or
            any(type(v) is not int or abs(v)>1000 for v in setting)):
        raise ValueError("wrong instruction layout")
    return h.invoke(problem, menu, table, cap, key, kernel().inquire, 5, setting)


def verify(graph, proof, cap, _setting):
    return links.verify(graph, proof, cap)
