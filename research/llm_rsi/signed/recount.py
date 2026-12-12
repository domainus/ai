"""Decode deployment votes independently and bind every sign-test input to a winner."""

import numpy as np

from ..aliases.recount import compare
from ..dependence.panels import CUTS, M, TICKS, channel
from ..law import winner
from ..metrics import covered, discoveries
from ..prepare import require


def decode(data, *, initial):
    truth = data["valid"]
    bits = data["middle"]
    coin, top, tie = data["coin"], data["top"], data["tie"]
    require(bits.shape == (*truth.shape, (M+7)//8) and bits.dtype == np.uint8 and
            not (bits[..., -1] & 31).any() and coin.shape == truth.shape and
            coin.dtype == np.int64 and np.all((0 <= coin) & (coin < TICKS)) and
            top.shape == bits.shape and top.dtype == np.uint8 and not (top[..., -1] & 31).any() and
            not (top & bits).any() and tie.dtype == np.uint8 and tie.shape == truth.shape and
            (tie < 125).all(), "packed votes")
    votes = np.unpackbits(bits, count=M, axis=-1)
    counts = votes.cumsum(axis=-1, dtype=np.uint8)
    fallback = CUTS[counts[..., -1]] > coin
    # At the advertised stopping point even the least favorable continuation must agree.
    # With the last revealed vote removed the outcome must still have been open.
    times = data["first_decision"]
    require(times.dtype == np.uint8, "integer stopping times")
    j = times.astype(np.int64)
    require(j.shape == truth.shape and np.all((1 <= j) & (j <= M)), "stopping times")
    loc = (*np.indices(j.shape), j-1)
    seen = counts[loc].astype(int)
    prev = seen-votes[loc]
    require(np.array_equal(CUTS[seen] > coin, fallback) and
            np.array_equal(CUTS[seen+M-j] > coin, fallback) and
            ((j == 1) | ((CUTS[prev] <= coin) & (CUTS[prev+M-j+1] > coin))).all(),
            "decision prefix")
    if not initial:
        require(np.array_equal(data["scores"], fallback), "fallback vote")
        return float(times.mean())
    high = top[..., 0] >= 128
    rank = votes[..., 0]+2*high
    n = counts[..., 24]
    wanted = {"rank": rank, "cap": rank > 0, "fallback": fallback, "short5": counts[..., 4] > 3,
              "copy25": ((n > 13) & (n != 25)) | ((n == 25) & (data["tie"] <= 30)),
              "perfect": truth}
    for rule, grade in wanted.items():
        require(np.array_equal(grade, data["grades_"+rule]), "frozen vote "+rule)
    return float(times[:, :, 0].mean())


def search_compare(row, q, valid, data):
    require(np.all((q > 0) & (q <= 1)), "selected path mass")
    # The inherited raw-count checker uses probabilities only for the coverage bit.
    # A positive miss can round away in binary64. Keep the original q in the independent
    # analytic checks. Supply an interior equivalent for the count checker alone.
    interior = np.minimum(q, np.nextafter(1., 0.))
    require(np.array_equal(covered(q), covered(interior)), "rounded coverage")
    compare(row, interior, valid, data)


def recount(folder, bank, design):
    total = 0
    for s in design.SEEDS:
        base = folder/str(s)
        with np.load(base/"initial.npz", allow_pickle=False) as f:
            p, truth = f["p"], f["valid"]
            compare(bank[s, "initial", 0], p, truth[:, :, 0], f)
            require(decode(f, initial=True) == bank[s, "initial", 0]["early_calls"], "warm early calls")
            grades = {arm: f["grades_"+design.deploy(arm)] for arm in design.SEARCH}
            total += 1
        for g in range(1, design.K+1):
            for arm in design.ARMS:
                with np.load(base/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    compare(bank[s, arm, g], f["p"], f["valid"], f)
                    if design.deploy(arm) == "perfect":
                        require(np.array_equal(f["scores"], f["valid"]), "privileged grader")
                    else:
                        require(decode(f, initial=False) == bank[s, arm, g]["early_calls"], "early calls")
                total += 1
            for arm in design.SEARCH:
                rule, n = design.deploy(arm), g+1
                choice = grades[arm][:, :, :n].argmax(-1)
                good = np.take_along_axis(truth, choice[:, :, None], axis=2)[:, :, 0]
                q = discoveries(p, n) if rule == "perfect" else winner(p, n, channel(rule).floating())[0]
                with np.load(base/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    require(np.array_equal(choice, f["index"]), "search choice")
                    search_compare(bank[s, arm, g], q, good, f)
                total += 1
    require(total == len(bank), "missing recount")
    return total
