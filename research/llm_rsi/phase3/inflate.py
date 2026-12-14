"""Build and replay geometric substitution programs on free polyominoes."""

from functools import cache
from string import ascii_letters

LETTERS = ascii_letters[26:] + ascii_letters[:26]


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def name(mask):
    return "".join(LETTERS[i] for i in indices(mask))


def code(symbols):
    return sum(1 << LETTERS.index(c) for c in set(symbols))


def anchor(cells):
    a, b = map(min, zip(*cells))
    return tuple(sorted((x-a, y-b) for x, y in cells))


def images(shape):
    for swap in (False, True):
        for sx in (1, -1):
            for sy in (1, -1):
                yield tuple((sx*y, sy*x) if swap else (sx*x, sy*y) for x, y in shape)


@cache
def forms(shape):
    return tuple(sorted(set(map(anchor, images(shape)))))


@cache
def species(n):
    if n == 1:
        return (((0, 0),),)
    if n < 1:
        raise ValueError(n)
    return tuple(sorted({forms(p+(w,))[0] for p in species(n-1) for x, y in p
                         for w in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)) if w not in p}))


def scale(shape, k=2):
    return tuple(sorted((k*x+i, k*y+j) for x, y in shape for i in range(k) for j in range(k)))


def covers(tile, board):
    cells = {c: j for j, c in enumerate(board)}
    for form in forms(tile):
        x0, y0 = form[0]
        for x, y in board:
            placement = 0
            for i, j in form:
                at = cells.get((i-x0+x, j-y0+y))
                if at is None:
                    break
                placement |= 1 << at
            else:
                yield placement


def recipes(tiles, board):
    """One dissection per inclusion-minimal set of required species."""
    start = [[] for _ in board]
    for j, tile in enumerate(tiles):
        for mask in covers(tile, board):
            start[next(indices(mask))].append((mask, j))

    @cache
    def solve(rest):
        if not rest:
            return {0: ()}
        found = {}
        for mask, j in start[next(indices(rest))]:
            if mask & rest == mask:
                for need, moves in solve(rest ^ mask).items():
                    found.setdefault(need | (1 << j), ((mask, j),) + moves)
        # Every proper submask of a four-species set is cheap to check.
        return {q: moves for q, moves in found.items() if not dominated(q, found)}

    result = solve((1 << len(board)) - 1)
    solve.cache_clear()
    return result


def dominated(q, found):
    part = q
    while part:
        part = (part - 1) & q
        if part in found:
            return True
    return False


@cache
def atlas(n):
    tiles = species(n)
    return tuple(recipes(tiles, scale(target)) for target in tiles)


def apply(book, seed):
    return sum(1 << j for j, options in enumerate(book)
               if any(q & seed == q for q in options))


def orient(model, patch, drawing, side):
    """Lift a unit-cell isometry to blocks of size side and flatten the drawing."""
    x0, y0 = map(min, zip(*patch))
    for small, large in zip(images(model), images(scale(model, side))):
        if anchor(small) == anchor(patch):
            dx, dy = map(min, zip(*large))
            src = scale(model, side)
            tr = {p: (u-dx+side*x0, v-dy+side*y0) for p, (u, v) in zip(src, large)}
            return tuple(tuple(tr[p] for p in piece) for piece in drawing)
    raise ValueError("wrong shape")


def compile_book(n, seed, keep):
    """Only the selected programs pass to each successive compiler."""
    tiles = species(n)
    book = atlas(n)
    jobs = {j: (tiles[j],) for j in indices(seed)}
    levels = []
    for g, goals in enumerate(keep):
        out, calls = {}, {}
        for j in indices(goals):
            need = min(q for q in book[j] if q & seed == q)
            calls[LETTERS[j]] = name(need)
            board = scale(tiles[j])
            drawing = []
            for mask, s in book[j][need]:
                patch = tuple(board[k] for k in indices(mask))
                drawing.extend(orient(tiles[s], patch, jobs[s], 1 << g))
            out[j] = tuple(drawing)
        levels.append(calls)
        jobs, seed = out, goals
    return jobs, levels


def check(allowed, target, drawing):
    """Verify final primitive placements, with no access to intermediate rules."""
    remaining = set(target)
    styles = {f for tile in allowed for f in forms(tile)}
    for piece in drawing:
        if not piece or anchor(piece) not in styles or not remaining.issuperset(piece):
            raise ValueError("invalid tile or overlap")
        remaining.difference_update(piece)
    if remaining:
        raise ValueError("hole")
