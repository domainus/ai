from fractions import Fraction

import numpy as np
import pytest

from research.llm_rsi.phase2 import public
from research.llm_rsi.phase2.syntax import ADD, DIV, MUL, PAD, SLOTS, STEPS, SUB


def run_reference(row, tokens):
    """Independent scalar interpreter used only for public test fixtures."""
    target, *values = map(int, row)
    remaining = {i for i, x in enumerate(values) if x}
    stack = []
    for token in tokens:
        if token == PAD:
            continue
        if token in remaining:
            stack.append(Fraction(values[token]))
            remaining.remove(token)
        else:
            if len(stack) < 2 or token not in (ADD, SUB, MUL, DIV):
                return public.ILLEGAL
            y, x = stack.pop(), stack.pop()
            z = {ADD: x+y, SUB: x-y, MUL: x*y, DIV: x/y}[token]
            if z.denominator > 1 or z <= 0:
                return public.ILLEGAL
            stack.append(z)
    if remaining or len(stack) != 1:
        return public.ILLEGAL
    if stack[0] == target:
        return public.EXACT
    return public.BELOW if stack[0] < target else public.ABOVE


def test_public_answers_and_split():
    rng = np.random.default_rng(9701)
    for dev in (True, False):
        tasks, programs = public.problems(rng, 800, tuple(range(3, 9)), dev=dev)
        assert (public.development(tasks) == dev).all()
        assert (public.grade(tasks, programs) == public.EXACT).all()
        assert all(run_reference(q, z) == public.EXACT for q, z in zip(tasks, programs))
        shuffled = tasks.copy()
        shuffled[:, [1, 2]] = shuffled[:, [2, 1]]
        np.testing.assert_array_equal(public.key(shuffled), public.key(tasks))
        mutated = programs.copy()
        mutated[mutated >= ADD] = np.where(mutated[mutated >= ADD] == PAD, PAD,
                                          rng.integers(ADD, DIV+1, size=(mutated >= ADD).sum()))
        np.testing.assert_array_equal(public.grade(tasks, mutated),
                                      [run_reference(q, z) for q, z in zip(tasks, mutated)])


def test_public_rejects_malformed_programs_and_nonpublic_requests():
    q = np.array([[13, 8, 2, 3, 0, 0, 0, 0, 0]], np.int16)
    programs = [[0, 1, 2, ADD, ADD], [0, 1, ADD, 2, MUL], [0, 1, DIV, 2, ADD],
                [0, 2, DIV, 1, ADD], [0, 0, ADD, 2, ADD], [1, 0, SUB, 2, ADD],
                [0, 1, ADD, 2, PAD], [0, 1, 2, ADD, ADD, 1], [0, 1, 9, 3, ADD],
                [1, -1, ADD, 2, ADD], [0, 1, 2, ADD, 900]]
    ys = np.array([z+[PAD]*(STEPS-len(z)) for z in programs], np.int16)
    assert public.grade(q.repeat(len(ys), 0), ys).tolist() == [0, 2, 1]+[3]*8
    for values in ([7, 7, 4], [0, 4, 8], [2, 0, 0], [5, 2, 11], [5, 50, 25]):
        x = q.copy()
        x[0, 1:4] = values
        with pytest.raises(ValueError):
            public.check(x)
    with pytest.raises(ValueError):
        public.worked(np.random.default_rng(1), 1, SLOTS, 2)
