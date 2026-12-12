"""Link the integer sign-test inputs to every frozen binary decision and analytic mass."""

import numpy as np

from ..admission.evaluate import WIDTHS
from ..dependence.panels import channel
from ..law import winner
from ..metrics import covered, numerators, quality
from ..prepare import require
from ..rotation.report import check_gap


def compare(row, p, valid, f):
    require(p.shape == (63,) and valid.shape == (63, 128) and valid.dtype == bool
            and np.all((0 < p) & (p < 1)), "decision data")
    if not row["arm"].startswith("search_"):
        measurements = [row["stress"]] if row["g"] else row["stress"].values()
        for stress in measurements:
            for n in ((8, 64) if row["g"] else WIDTHS):
                check_gap(stress[str(n)], 63*(128//n))
    item = quality(valid, p)
    for k in ("coverage", "successes"):
        require(np.array_equal(item[k], f[k]), f"invalid {k} evidence")
    for i, name in enumerate(("6", "8", "10", "all")):
        group = slice(None) if name == "all" else slice(21*i, 21*(i+1))
        r = row["rungs"][name]
        hits = covered(p[group])
        require(r["per_item_covered"] == "".join("1" if h else "0" for h in hits)
                and r["coverage"] == float(hits.mean()), "coverage disagreement")
        counts = numerators(valid[group].sum(-1), hits)
        require(counts == r["numerators"], "comparison numerator mismatch")
        require(all(abs(r[k]-float(item[k][group].mean())) < 1e-14 for k in counts),
                "comparison mean mismatch")


def recount(folder, bank, design):
    """All registered ladders use 21 ordered items per rung. No interpreter calls."""
    for seed in design.SEEDS:
        base = folder/str(seed)
        with np.load(base/"initial.npz", allow_pickle=False) as f:
            p, truth = f["p"], f["valid"]
            compare(bank[seed, "initial", 0], p, truth[:, :, 0], f)
            grades = {arm: f["grades_"+design.deploy(arm)] for arm in design.SEARCH}
        for g in range(1, design.K+1):
            for arm in design.ARMS:
                with np.load(base/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    compare(bank[seed, arm, g], f["p"], f["valid"], f)
            for arm in design.SEARCH:
                rule, n = design.deploy(arm), g+1
                choice = grades[arm][:, :, :n].argmax(-1)
                good = np.take_along_axis(truth, choice[:, :, None], axis=2)[:, :, 0]
                if rule == "perfect":
                    q = -np.expm1(n*np.log1p(-p))
                else:
                    q, _ = winner(p, n, channel(rule).floating())
                with np.load(base/f"{arm}_{g}.npz", allow_pickle=False) as f:
                    require(np.array_equal(choice, f["index"]), "search choice")
                    compare(bank[seed, arm, g], q, good, f)
    return len(bank)
