"""Local exam primitives. No policy, panel, trainer, public grader or filesystem imports."""

from math import comb, factorial

import numpy as np


def problems(stream, arities, per_cell, n_large):
    """Generate soluble targets independently of the public data generator."""
    result, seen = [], set()
    if not arities or not 1 <= per_cell <= 1000 or n_large not in (0, 1, 2):
        raise ValueError("requested ladder")
    for index, n in enumerate(arities, 1):
        if not 3 <= n <= 8:
            raise ValueError("arity")
        for _ in range(10000):
            small = stream.choice(np.arange(1, 11), n-n_large, replace=False)
            large = stream.choice([12, 15, 20, 25, 50, 75, 100], n_large, replace=False)
            cards = tuple(map(int, stream.permutation(np.concatenate((small, large)))))
            values = list(cards)
            while len(values) > 1:
                x = values.pop(int(stream.integers(len(values))))
                y = values.pop(int(stream.integers(len(values))))
                op = stream.integers(100)
                high, low = max(x, y), min(x, y)
                if op < 29:
                    value = x+y
                elif op < 56:
                    value = high-low if high != low else x+y
                elif op < 85:
                    value = x*y
                else:
                    value = high//low if high % low == 0 else x+y
                values.append(value)
            goal = values[0]
            identity = (goal, *sorted(cards))
            if 10 <= goal <= 999 and goal not in cards and identity not in seen:
                seen.add(identity)
                result.append([goal, *cards, *([0]*(8-n))])
                if len(result) == index*per_cell:
                    break
        else:
            raise RuntimeError("challenge rejection limit")
    return np.array(result, np.int16)


def total_programs(n):
    """Binary tree shapes times leaf orderings times operator assignments."""
    return (comb(2*n-2, n-1)//n)*factorial(n)*4**(n-1)


def splits(mask):
    """Unordered nonempty bipartitions, visiting each once."""
    a = (mask-1) & mask
    while a:
        b = mask ^ a
        if a < b:
            yield a, b
        a = (a-1) & mask


def solve(task):
    """Number of ordered postfix solutions and minimum operator depth. Leaves have depth 0."""
    goal = int(task[0])
    values = [int(x) for x in task[1:] if x]
    root = (1 << len(values))-1
    tables = {1 << i: {x: (1, 0)} for i, x in enumerate(values)}
    for mask in range(1, root+1):
        if mask in tables:
            continue
        out = {}
        for a, b in splits(mask):
            left, right = tables[a], tables[b]
            if len(left) > len(right):
                left, right = right, left
            for x, (cx, dx) in left.items():
                if mask == root:
                    # A root join only needs partners capable of making the target.
                    allowed = {goal-x, goal//x, x-goal, x+goal, x*goal, x//goal}
                    partners = allowed.intersection(right)
                else:
                    partners = right
                for y in partners:
                    cy, dy = right[y]
                    mult, depth = cx*cy, max(dx, dy)+1
                    high, low = max(x, y), min(x, y)
                    for number, ways in ((x+y, 2), (x*y, 2), (high-low, 1),
                                         (high//low if high % low == 0 else 0, 1+(x == y))):
                        if not number or (mask == root and number != goal):
                            continue
                        count, best = out.get(number, (0, depth))
                        out[number] = (count+ways*mult, min(best, depth))
        tables[mask] = out
    return tables[root].get(goal, (0, None))


def describe(tasks):
    rows = []
    for i, task in enumerate(tasks):
        n = int(np.count_nonzero(task[1:]))
        count, depth = solve(task)
        total = total_programs(n)
        if not 0 < count <= total or not 1 <= depth < n:
            raise ValueError("impossible task")
        rows.append(dict(row=i, arity=n, solutions=count, programs=total, depth=depth))
    return rows


def layout(tasks, z):
    if (tasks.ndim != 2 or tasks.shape[1] != 9 or tasks.dtype != np.int16
            or z.ndim != 3 or z.shape[0] != len(tasks) or z.shape[2] != 15
            or z.dtype != np.uint8 or not z.shape[1]):
        raise ValueError("exam array layout")
    cards = tasks[:, 1:]
    n = (cards > 0).sum(1)
    if ((n < 3).any() or (cards < 0).any() or (cards > 100).any()
            or not np.array_equal(cards > 0, np.arange(8) < n[:, None])
            or (tasks[:, 0] < 10).any() or (tasks[:, 0] > 999).any()):
        raise ValueError("invalid exam inputs")
    return n


def integer_stack(tasks, z):
    """Vectorized exact label. Stack top is column zero, padded references are forbidden."""
    arities = layout(tasks, z)
    n = np.repeat(arities, z.shape[1])
    rows = np.repeat(tasks, z.shape[1], axis=0).astype(np.int64)
    codes = z.reshape(-1, 15)
    live = np.arange(15) < 2*n[:, None]-1
    ok = ((codes == 12) == ~live).all(1) & (codes <= 12).all(1)
    for i in range(8):
        ok &= (codes == i).sum(1) == (i < n)
    stack = np.zeros((len(rows), 8), np.int64)
    depth = np.zeros(len(rows), np.int8)
    for j, op in enumerate(codes.T):
        card = op < 8
        binary = (op >= 8) & (op < 12)
        ok &= ~binary | (depth >= 2)
        left, right = stack[:, 1], stack[:, 0]
        div = np.maximum(1, right)
        value = np.where(op == 8, left+right, np.where(op == 9, left-right,
                         np.where(op == 10, left*right, left//div)))
        ok &= ~binary | ((value > 0) & ((op != 11) | (left % div == 0)))
        stack[binary, :-1] = stack[binary, 1:]
        stack[binary, 0] = np.where(ok, value, 1)[binary]
        stack[card, 1:] = stack[card, :-1]
        stack[card, 0] = rows[card, op[card]+1]
        depth += card.astype(np.int8)-binary
    ok &= depth == 1
    diff = stack[:, 0]-rows[:, 0]
    return np.where(~ok, 3, np.where(diff == 0, 0, np.where(diff < 0, 1, 2))).astype(
        np.uint8).reshape(z.shape[:2])


def scalar(cards, target, program):
    """Independent Python integer interpreter, 0 exact, 1 below, 2 above, 3 illegal."""
    stack, used = [], set()
    size = 2*len(cards)-1
    if any(t != 12 for t in program[size:]):
        return 3
    for t in program[:size]:
        if t < len(cards):
            if t in used:
                return 3
            stack.append(cards[t])
            used.add(t)
            continue
        if t not in (8, 9, 10, 11) or len(stack) < 2:
            return 3
        b, a = stack.pop(), stack.pop()
        if t == 8:
            result = a+b
        elif t == 9:
            result = a-b
        elif t == 10:
            result = a*b
        else:
            result, remainder = divmod(a, b)
            if remainder:
                return 3
        if result < 1:
            return 3
        stack.append(result)
    if len(stack) != 1 or len(used) != len(cards):
        return 3
    return 0 if stack[0] == target else (1 if stack[0] < target else 2)


def reference(tasks, z):
    layout(tasks, z)
    labels = np.empty(z.shape[:2], np.uint8)
    for i, row in enumerate(tasks):
        target, *cards = map(int, row)
        live = list(filter(bool, cards))
        labels[i] = [scalar(live, target, a) for a in z[i].tolist()]
    return labels
