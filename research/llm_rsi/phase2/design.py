"""One unit is the cost of a complete 28-position policy forward, including all logits."""

from dataclasses import asdict

from .model import Shape
from .views import JUDGES

GENERATIONS = 5
GROUPS = 768
WIDTH = 8
HOLDOUT = 96
BATCH = 256
ANCHORS = 1024
EXAMPLES = 4096
HISTORY = 256
SUPERVISED = 8192
ARITIES = (4, 5, 6, 7, 8)
CANDIDATE = "early"
RECURSIVE = ("early", "late", "recent", "native", "rank", "frozen", "perfect")
SFT = ("sft", "matched")
ARMS = RECURSIVE+SFT
TEMPERATURE = 1.30
LEARNING_RATE = 3e-5
CUTOFF = .70
WIDTHS = (1, 4, 16, 64)
DECISIONS = 128
POOL = 1408
UPDATES = 16


def config():
    return dict(visits=GENERATIONS, groups=GROUPS, width=WIDTH, holdout=HOLDOUT, batch=BATCH,
                anchors=ANCHORS, examples=EXAMPLES, history=HISTORY, sft=SUPERVISED,
                arities=ARITIES, arms=ARMS, temperature=TEMPERATURE, lr=LEARNING_RATE,
                cutoff=CUTOFF, retries=WIDTHS, draws=DECISIONS, frozen_pool=POOL,
                updates=UPDATES, prior_anchors=HISTORY, policy=asdict(Shape()),
                panel=[asdict(s) for s in JUDGES])


def exploration(arm, g):
    if not 1 <= g <= GENERATIONS or arm not in RECURSIVE:
        raise ValueError("unregistered visit")
    order = (GROUPS, GROUPS, GROUPS//2, 0, 0)
    return order[-g] if arm == "late" else order[g-1]


def work(arm):
    if arm not in ARMS:
        raise ValueError("unregistered arm")
    f = Shape().flops()
    proposals = 0 if arm in SFT else GROUPS*WIDTH
    examples = SUPERVISED if arm in SFT else EXAMPLES
    judges = sum(q.flops() for q in JUDGES)
    total = f*(3*examples+proposals)+judges*proposals
    if f != judges or total != 3*SUPERVISED*f:
        raise ArithmeticError("unequal nominal training budget")
    return dict(policy_forward=f, panel_forward=judges, generated=proposals,
                judged=proposals*len(JUDGES), targets=examples, training_flops=total,
                steps=UPDATES, batch=examples//UPDATES,
                supplied_labels=SUPERVISED if arm == "sft" else ANCHORS,
                privileged=proposals if arm == "perfect" else 0)


def search_width(g, k):
    if g not in range(GENERATIONS+1) or k not in WIDTHS:
        raise ValueError("invalid deployment")
    extra, residue = divmod(3*g*SUPERVISED, 2*k*HOLDOUT)
    if residue:
        raise ArithmeticError("fractional search budget")
    return 1+extra
