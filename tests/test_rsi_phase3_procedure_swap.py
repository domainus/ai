"""Transfer scores, cross-panel controls and their public receipts."""
from itertools import permutations
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from research.llm_rsi.phase3 import procedure as p, procedure_swap as swap, procedure_trial as trial
from research.llm_rsi.phase3.pilot import measure, digest


def test_donor_index_and_derangement_average():
    keys = [103, 208, 771, 34]
    data = p.Tape.make(keys, 10)
    judge = p.judge(keys, "informed")
    actor = p.start().append("G-C+XL3", torch.full((6, 10), .21, dtype=p.DT))
    trace = []
    h = p.teach(actor, data, trace)
    out, table = swap.cross(data, judge, actor, swap.rule.fingerprint(h.numpy()))
    w = np.asarray(table["matrix"])
    means = [w[range(4), x].mean() for x in permutations(range(4))
             if all(i != j for i, j in enumerate(x))]
    assert np.mean(means) == pytest.approx(table["comparison"]["other"])
    assert np.allclose(judge(p.tensor(out)).numpy(), w[range(4), [2, 3, 0, 1]])
    for j in range(4):
        donor = p.Program(torch.stack([row[1][j] for row in trace]))
        assert np.allclose(judge(p.teach(donor, data)).numpy(), w[:, j])
    with pytest.raises(ArithmeticError):
        swap.cross(data, judge, actor, "changed")


def test_actual_7602_after_reset():
    code, main, supplement = [json.loads((swap.HERE/f"procedure-{tag}-7602.json").read_bytes())
                              for tag in ("code", "tasks", "swap")]
    assert digest(code) == main["lock"] and digest(main) == supplement["scores"]
    labels, programs = trial.read(code)
    assert all(main["labels"][tag] == name for tag, name in labels.items())
    for source in (main, supplement):
        for row in source["summary"].values():
            assert np.asarray(row["counts"]).shape == (192, 6)
            assert np.sum(row["counts"]) == row["work"][0]
            assert row["passes"] == measure(row["counts"], swap.gt20.RUNGS)
    for m in swap.editor.MODES:
        assert trial.screen(main["summary"], main["labels"], m) == main["screen"][m]
        g6 = labels[m+"/G6"]
        assert programs[g6].key() == g6
        for group, scored in enumerate(supplement["cross"]):
            r = scored[m]
            assert swap.compare(r["matrix"]) == pytest.approx(r["comparison"])
            assert np.allclose(np.diag(r["matrix"]), main["check"][group][g6]["orientation"])
        own = main["summary"][g6]["work"][0]
        other = supplement["summary"][m]["work"][0]
        assert (own-other)/18432 == pytest.approx(supplement["result"][m]["delta"])
        assert own < other
        assert not all(main["screen"][m].values()) and not supplement["result"][m]["passed"]
