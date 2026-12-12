"""Independent public fixtures for the abstention update and one-shot experiment."""

from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from research.llm_rsi.dependence import exam, panels, pressure, report, task
from research.llm_rsi.dependence.design import ARMS, K, SEARCH, SEEDS
from research.llm_rsi.dependence.evaluate import score_seed
from research.llm_rsi.dependence.moments import TICKS
from research.llm_rsi.dependence.prepare import worker
from research.llm_rsi.dependence.train import train_seed, update
from research.llm_rsi.exam import opening
from research.llm_rsi.law import project, winner
from research.llm_rsi.metrics import numerators
from research.llm_rsi.policy import BUDGET, Meter, deterministic, inputs, new_model, rng
from research.llm_rsi.records import digest, encode, load, write
from research.llm_rsi.train import adam


def test_exact_prefix_admission_and_pressure():
    for p, pmf, attr in ((F(1, 8), panels.BAD, "f"), (F(29, 32), panels.GOOD, "a")):
        mu = sum(k*q for k, q in pmf.items())
        assert mu == panels.M*p
        joint = sum(k*(k-1)*q for k, q in pmf.items())/(panels.M*(panels.M-1))
        assert (joint-p**2)/(p*(1-p)) == F(1, 200)
        # Propagate the prefix count by drawing without replacement one vote at a time.
        for n in (5, 25):
            estimate = 0
            for k, weight in pmf.items():
                row = [F(1)]
                for t in range(n):
                    new = [0]*(t+2)
                    for j, mass in enumerate(row):
                        hit = F(k-j, panels.M-t)
                        new[j] += mass*(1-hit)
                        new[j+1] += mass*hit
                    row = new
                estimate += weight*(sum(row[4:]) if n == 5 else sum(row[14:25])+F(31, 125)*row[25])
            assert estimate == getattr(panels.SHORT if n == 5 else panels.COPY, attr)
    assert 1-(1-panels.ROBUST.f)**64 < F(1, 10) < 1-(1-panels.ROBUST.f)**65


def test_abstaining_projection_and_fallback():
    for v in (panels.ROBUST, panels.COPY, panels.SHORT):
        for n in (1, 2, 8, 64):
            for p in (F(1, 1000), F(1, 4), F(3, 4), F(999, 1000)):
                q, accepted = winner(p, n, v)
                reject = 1-(v.a*p+v.f*(1-p))
                correct = q-p*(1-v.a)*reject**(n-1)
                for alpha in (F(1), F(10, 13)):
                    for beta in (F(1, 2), F(10)):
                        den = 1-alpha+alpha*accepted+beta
                        selective = (1-alpha+alpha*correct+beta*p)/den
                        delta = p*(1-p)*(v.a-v.f)*sum(reject**j for j in range(n))
                        assert selective-p == ((1-alpha)*(1-p)+alpha*delta)/den
                        assert selective > project(p, q, alpha, beta)


def test_prefix_coins_and_lossless_panels():
    coins = np.concatenate(([0, TICKS-1], panels.CUTS[panels.CUTS < TICKS],
                            panels.CUTS[panels.CUTS > 0]-1))
    valid = np.arange(len(coins)) % 2 == 1
    trace = panels.panel(valid, 450, rng("tie-boundary"))
    trace["coin"] = coins
    votes = np.unpackbits(trace["middle"], axis=-1, count=195)
    top = np.unpackbits(trace["top"], axis=-1, count=195)
    assert not (votes & top).any()
    assert np.isin(votes[valid].sum(-1), list(panels.GOOD)).all()
    assert np.isin(votes[~valid].sum(-1), list(panels.BAD)).all()
    got, used = panels.decide("fallback", trace)
    for v, u, result, n in zip(votes, coins, got, used, strict=True):
        n = int(n)
        hits = int(v[:n].sum())
        assert result == (u < panels.CUTS[int(v.sum())])
        assert (u < panels.CUTS[hits]) == (u < panels.CUTS[hits+195-n])
        before = int(v[:n-1].sum())
        assert panels.CUTS[before] <= u < panels.CUTS[before+196-n]
    assert np.array_equal(panels.decide("rank", trace)[0], votes[:, 0]+2*top[:, 0])


@deterministic
def test_only_cross_entropy_is_gated():
    model, ref = new_model(9), new_model(4)
    ops, lengths, y = task.labelled(rng("c4-loss"), 5, full_generation=3)
    x = inputs(ops, y)
    learn = np.array([False, False, True, True, True])
    with torch.no_grad():
        q = model(x)[:, :5, :16].log_softmax(-1)
        old = ref(x)[:, :5, :16].log_softmax(-1)
        ce = -sum(q[i, j, int(y[i, j])] for i in (2, 3, 4) for j in range(5))
        kl = torch.nn.functional.kl_div(q, old, log_target=True, reduction="sum")
        expected = float((ce+.5*kl)/25)
    loss = update(model, adam(model, .001), Meter(), ops, lengths, y, learn, ref)
    assert loss == pytest.approx(expected, abs=1e-6)


def test_public_mask_and_saved_score_indices(tmp_path):
    arms = ("abstain", "fallback", "frozen_abstain", "perfect")
    train_seed(tmp_path, 993, arms=arms, generations=1)
    base = tmp_path/"993"
    with np.load(base/"abstain/examples_1.npz") as a, np.load(base/"fallback/examples_1.npz") as b:
        for k in ("ops", "tokens", "selected", "scores", "top", "middle", "coin", "anchor_target"):
            assert np.array_equal(a[k], b[k])
        assert b["learn"].all()
        assert np.array_equal(a["learn"], a["scores"].any(-1)) and not a["learn"].all()
    assert (base/"abstain/model_1.npz").read_bytes() == (base/"frozen_abstain/model_1.npz").read_bytes()
    ops, lengths = task.challenges(rng("c4-test"), 5, 5)
    folder, log = tmp_path/"sample", tmp_path/"journal"
    folder.mkdir()
    with opening(log, "public"):
        score_seed(tmp_path, folder, log, "toy", 993, ops, lengths, arms=arms, generations=1)
    rows = load(folder/"993/rows.json")
    assert len(rows) == 1+len(SEARCH)*K+len(arms)
    for row in rows:
        if row["arm"] in SEARCH:
            assert row["deployment_flops"]*63 == 5*(1+row["g"])*BUDGET
    with np.load(folder/"993/abstain_1.npz") as sample:
        assert np.array_equal(sample["index_8"], sample["scores"].reshape(5, 16, 8).argmax(-1))
        assert np.array_equal(sample["scores"], sample["coin"] < panels.CUTS[
            np.unpackbits(sample["middle"], axis=-1, count=195).sum(-1)])


def test_fixture_ladder_order_and_independent_permutation(tmp_path, monkeypatch):
    path, log = tmp_path/"dummy", tmp_path/"fixture-log"
    path.write_bytes(bytes(range(32)))
    monkeypatch.setattr(exam, "COMMITMENT", digest(path.read_bytes()))
    stream = np.random.Generator(np.random.PCG64(int.from_bytes(bytes(range(32)), "big")))
    expected = []
    for length in (6, 8, 10):
        for j in range(3, 8):
            group = []
            while len(group) < 4:
                row = stream.integers(3, size=length).tolist()
                pos = stream.permutation(length).tolist()
                for k in pos[:length//2-1]:
                    row[k] = j
                if row not in group:
                    group.append(row)
            expected.extend(group)
        row = stream.integers(3, size=length).tolist()
        for j, k in enumerate(stream.permutation(length)[:5], 3):
            row[k] = j
        expected.append(row)
    with opening(log, "dummy"):
        ops, lengths = exam.ladder(path, log)
    assert [row[:n].tolist() for row, n in zip(ops, lengths)] == expected
    for j in range(3, 8):
        keys = [sha256(f"domainus-rsi-c4/{j}/{x}".encode()).hexdigest() for x in range(8)]
        assert task.TABLE[j].tolist() == [sum(v < k for v in keys) for k in keys]


def test_noise_codes_replay_without_assuming_independence():
    code, expected = pressure.block(rng("sample-volley"), 1000)
    assert set(np.unique(code)) <= {0, 1, 2, 6}
    for i, n in enumerate(pressure.WIDTHS):
        assert np.array_equal(expected[:, i], (code[:, :n] == 6).any(-1))


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(),
                    reason="canonical macOS host only")
def test_c4_sandbox(tmp_path):
    worker(tmp_path/"stage", 993, probe=True)


def test_report_on_complete_synthetic_layout(tmp_path):
    item = {m: .25 for m in (*report.METRICS, "exact@1", "unique", "alias_diversity",
                             "collision_fraction", "mean_token_entropy", "gap", "certified")}
    item.update(tp=500, fn=172, items=21, numerators=numerators(np.full(21, 32), np.ones(21)))
    rungs = {t: item for t in report.RUNGS}
    rungs["all"] = {**item, "items": 63, "tp": 1500, "fn": 516,
                    "numerators": numerators(np.full(63, 32), np.ones(63))}
    ranks = {"weights": {"w": 2.}, "activations": {"all": 1.5}}
    stress = {}
    for n in report.WIDTHS:
        size = 63*(128//n)
        bins = {name: dict(hits=0, groups=0, items=0, expected_hits=0.)
                for name in ("low", "high", "boundary")}
        stress[str(n)] = dict(groups=size, tp=size//4, fn=0, predicted_accuracy=.25,
                              strata=bins, bounded=True, predicted_gap=.01, accuracy=.25)
    rules = ("rank", "cap", "short5", "copy25", "perfect", "fallback")
    base = {"arm": "initial", "g": 0, "deployment_flops": BUDGET, "rungs": rungs, "ranks": ranks,
            "early_calls": 99, "stress": {r: stress for r in rules}, "proposal": {r: {"gap": 0} for r in rules}}
    cells = [base] + [{**base, "g": g, "arm": arm, "deployment_flops": (g+1)*BUDGET,
                       "stress": stress, "training": {"selected_valid": 30, "learned": 31, "selected": {"acceptance": .5}}}
                      for arm in ARMS+SEARCH for g in report.G]
    for cell in cells:
        arm = cell["arm"]
        size = 63*128*(1+cell["g"] if arm in SEARCH else 1)
        cell.update(checks=size, grade_draws=0 if arm.endswith("perfect") else size*195)
        if not cell["g"]:
            cell.update(all_search_checks=size*(1+K), all_search_grades=size*195*(1+K))
    for seed in SEEDS:
        (tmp_path/str(seed)).mkdir()
        write(tmp_path/str(seed)/"rows.json", cells)
    (tmp_path/"pressure").mkdir()
    write(tmp_path/"pressure/report.json", {"pass": False, "trials": 0, "slates": 0})
    result = report.analyze(tmp_path)
    assert len(encode(result)) and len(result["contrasts"]) == 90
    assert result["passed_of_90"] == 0 and not result["numeric_gates"]
    assert result["sampling"]["pass"] and not result["discovery"]["pass"]
