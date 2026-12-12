"""Postfix program alphabet shared by the policy and public data producer."""

import numpy as np

SLOTS = 8
STEPS = 2*SLOTS-1
ADD, SUB, MUL, DIV = range(SLOTS, SLOTS+4)
ACTIONS = SLOTS+4
PAD, GO, TARGET, NUMBERS = range(ACTIONS, ACTIONS+4)
DIGIT, CARD = 16, 32
VOCAB = 144
PREFIX = 1+3+1+SLOTS+1
CONTEXT = PREFIX+STEPS-1


def check_programs(tasks, programs):
    """Only check structure. Reject invalid references before any view transformation."""
    if (tasks.shape != (len(tasks), 1+SLOTS) or tasks.dtype.kind not in "iu"
            or programs.shape != (len(tasks), STEPS) or programs.dtype.kind not in "iu"):
        raise ValueError("task or program layout")
    n = (tasks[:, 1:] > 0).sum(1, keepdims=True)
    live = np.arange(STEPS) < 2*n-1
    cards = programs < SLOTS
    height = np.cumsum(np.where(live, np.where(cards, 1, -1), 0), axis=1)
    if ((n < 3).any() or (tasks[:, 1:] < 0).any()
            or not np.array_equal(tasks[:, 1:] > 0, np.arange(SLOTS) < n)
            or (programs < 0).any() or (programs > PAD).any()
            or not np.array_equal(programs != PAD, live) or (height < 1).any()
            or (height[:, -1] != 1).any() or ((programs >= n) & cards).any()):
        raise ValueError("invalid expression layout")
    for i in range(SLOTS):
        if not np.array_equal((programs == i).sum(1), i < n[:, 0]):
            raise ValueError("missing or repeated card")
