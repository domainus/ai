"""Enumerate actual shuffle-and-retry decisions, including score ties."""

from fractions import Fraction as Q
from itertools import permutations, product
from math import comb, factorial

import numpy as np
import pytest

from research.llm_rsi.phase2 import shuffle as s


def brute(score, valid, n, k):
    m = len(score)//n
    total = 0
    for order in permutations(range(len(score))):
        winners = [max(order[i:i+n], key=score.__getitem__) for i in range(0, m*n, n)]
        hits = sum(int(valid[i]) for i in winners)
        total += comb(m-hits, k)
    return 1-Q(total, factorial(len(score))*comb(m, k))


def exact(score, valid, n, k):
    pairs = s.blocks(np.array(score), np.array(valid, bool))
    assert pairs == s.decode(s.encode(pairs), len(score))
    return s.all_shuffles(pairs, n, k)


def test_exhaustive_partitions_and_leftovers():
    for score in ((3, 2, 1, 0), (2, 2, 2, 1), (3, 2, 2, 1, 1), (4, 4, 4, 4), (0, 1, 0, 1, 0)):
        for valid in product(range(2), repeat=len(score)):
            for n in range(1, len(score)+1):
                for k in range(1, len(score)//n+1):
                    assert exact(score, valid, n, k) == brute(score, valid, n, k)


def test_disjoint_retries_are_not_independent_given_the_pool():
    # Only one draw can return the unique valid program, even with ties.
    for valid in ((1, 0, 0, 0), (0, 1, 0, 0)):
        assert exact([4]*4, valid, 2, 1) == Q(1, 4)
        assert exact([4]*4, valid, 2, 2) == Q(1, 2) != 1-Q(3, 4)**2
    # The best score is correct. Any grouping succeeds iff that draw is used.
    for k in (1, 4, 16, 64):
        n = 1+640//k
        assert s.all_shuffles([(1, 0), (1407, 1407)], n, k) == Q(n*k, 1408)
        assert s.all_shuffles([(1408, 1299)], n, k) == 1-Q(comb(1299, k), comb(1408, k))


def test_width_one_validity_and_feasibility():
    blocks = ((2, 1), (1, 0), (2, 2), (1, 0))
    for k in range(1, 7):
        assert s.all_shuffles(blocks, 1, k) == 1-Q(comb(3, k), comb(6, k))
    for groups in ([], [(0, 0)], [(1, -1)], [(2, 3)], [(2, True)]):
        with pytest.raises(ValueError):
            s.all_shuffles(groups, 1, 1)
    with pytest.raises(ValueError):
        s.all_shuffles(blocks, 2, 4)
    with pytest.raises(ValueError):
        s.blocks(np.array([np.nan]), np.ones(1, bool))
    for pair in (("0", "1"), ("2", "1"), ("1", "1"), ("9", "0")):
        with pytest.raises(ValueError):
            s.decode(pair, 3)


def test_disjoint_hit_sandwich_for_all_small_score_patterns():
    # Every three-grade histogram by truth class, including empty blocks and all ties.
    from itertools import combinations_with_replacement

    for m in range(2, 9):
        for x in combinations_with_replacement(range(6), m):
            groups = tuple((len(y), sum(y)) for i in range(3)
                           if (y := [j % 2 for j in x if j//2 == i]))
            for k in range(2, 1+m):
                for n in range(1, 1+m//k):
                    hit, plugin, upper = s.fixed_pool(groups, n, k)
                    assert plugin <= hit <= upper
                    if n == 1:
                        assert hit == upper


def test_one_top_hit_and_a_rule_outside_the_theorem():
    for k in (2, 4, 16, 64):
        hit, plugin, upper = s.fixed_pool([(1, 0), (3*k-1, 3*k-1)], 3, k)
        assert hit == upper == 1 and hit-plugin == Q(k-1, k)**k
    # Valid items come in two classes A,B, invalid in C,D. Choose a valid item
    # only from the pairs AC, BD. Pick the best available on pairs AB, CD.
    def wins(pair):
        return set(pair) in (set("AB"), set("AC"), set("BD"))
    pairs = [(wins(a[:2]), wins(a[2:])) for a in permutations("ABCD")]
    assert sum(x for x, _ in pairs) == 12
    assert Q(sum(x or y for x, y in pairs), 24) == Q(2, 3) < 1-Q(1, 2)**2

def test_forecast_radius():
    # A lower bound on exp(2s * .009^2) suffices.
    x = 2*16*96*32*Q(9, 1000)**2
    assert 16 < Q(6, 1000)*sum(x**j/factorial(j) for j in range(20))


def test_export_compares_all_terminal_permutations_and_winners(monkeypatch):
    from research.llm_rsi.phase2 import retry, shuffle_audit as replay
    monkeypatch.setattr(retry.d, "HOLDOUT", 3)
    monkeypatch.setattr(retry.d, "SUPERVISED", 256)
    rng = np.random.default_rng(103)
    scores = rng.integers(5, size=(3, 1408))
    valid = rng.random(scores.shape) < .21
    admit = rng.random(scores.shape) < .03
    admit[0], admit[1] = False, True
    _, _, obs = retry.services(901, scores, admit, valid)
    svc = np.stack([obs[f"g5_k{k}"] for k in (1, 4, 16, 64)])
    replay.check_permutations(901, scores, admit, valid, svc)
    svc[-1, -1, 0, 0] += 1
    with pytest.raises(ValueError, match="shuffle"):
        replay.check_permutations(901, scores, admit, valid, svc)
    pools = replay.compact(scores, admit, valid)
    for i, row in enumerate(pools):
        rank, guard = replay.unpack(row)
        assert rank == s.blocks(scores[i], valid[i])
        assert guard == s.blocks(admit[i].astype(int), valid[i])
        assert replay.compare((rank,), 11, 64, Q(0), Q(0))["old_win"] is False
    with pytest.raises(ValueError, match="guard"):
        replay.unpack([*pools[0][:2], [[1407, 0]]])


def test_shuffle_supplement_report_from_invented_counts(tmp_path, monkeypatch):
    import json

    from research.llm_rsi.phase2 import shuffle_audit as replay
    monkeypatch.setattr(replay, "SEEDS", [3101])
    monkeypatch.setattr(replay.recount, "verify", lambda p: None)
    (tmp_path/"schema.json").write_text(json.dumps(dict(cell=["initial", "early/5"])))
    (tmp_path/"manifest.json").write_text("fixture")
    counts = np.zeros((1, 2, 96), int)
    counts[:, 1] = 1
    wins = np.zeros((1, 5, 4, 32, 5, 96), int)
    np.savez(tmp_path/"tables.npz", solutions=counts, service=wins)
    scores = np.zeros((96, 1408))
    pools = replay.compact(scores, scores.astype(bool), scores.astype(bool))
    path = tmp_path/"pools.json"
    entries = dict(source=replay.digest(tmp_path/"manifest.json"), pools={"3101": pools})
    path.write_text(json.dumps(entries))
    receipt = replay.digest(path)
    result = replay.summarize(tmp_path, path, receipt)
    assert result["within_bound"] and len(result["services"]) == 8
    for row in result["services"].values():
        assert row["wins"] == row["conditional_wins"] == 1
        assert row["change"] == row["means"]["redraw"] == 0
    # Same first 128 outcomes and same guard count. Move a single success
    # from top score to bottom on one task without touching the other 95.
    top = [*s.encode([(1, 0), (1407, 1407)]), [[1408, 1407]]]
    bottom = [*s.encode([(1407, 1407), (1, 0)]), [[1408, 1407]]]
    entries["pools"]["3101"] = [top]*96
    path.write_text(json.dumps(entries))
    receipt = replay.digest(path)
    assert s.all_shuffles(replay.unpack(top)[0], 11, 64) == Q(1, 2)
    assert s.all_shuffles(replay.unpack(bottom)[0], 11, 64) == 0
    entries["pools"]["3101"][0] = bottom
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="changed pool receipt"):
        replay.summarize(tmp_path, path, receipt)
    entries["source"] = "changed"
    path.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="source of search pools"):
        replay.summarize(tmp_path, path, replay.digest(path))


def test_retirement_rebuilds_source_and_binds_all_four_digests(tmp_path, monkeypatch):
    from hashlib import sha256
    import json

    from research.llm_rsi.phase2 import release, runtime
    monkeypatch.setattr(release, "TRIAL", tmp_path)
    monkeypatch.setattr(release, "committed", lambda path: path.read_bytes())

    def put(name, item):
        raw = json.dumps(item, separators=(",", ":"), sort_keys=True)+"\n"
        (tmp_path/name).write_text(raw)
        return sha256(raw.encode()).hexdigest()

    pools = dict(source="source", pools={"3101": [("a", "c", ((2, 0), (1, 1)))]})
    digest = put("pools.json", pools)
    report = dict(source="source", pools=digest, maximum=.001)
    put("shuffle.json", report)
    coupling = dict(source="source", results={8: [1/3], 64: [1/8]})
    turnover = dict(source="source", checks={"a": True})
    runtime.write(tmp_path/"coupling.json", coupling)
    runtime.write(tmp_path/"turnover.json", turnover)
    monkeypatch.setattr(release.shuffle_audit, "closed_pools", lambda: pools)
    monkeypatch.setattr(release.shuffle_audit, "summarize", lambda root, path, h: dict(report, pools=h))
    monkeypatch.setattr(release.coupling, "read_table", lambda _: coupling)
    monkeypatch.setattr(release.turnover, "read_table", lambda _: turnover)
    receipts = release.supplements("source")
    assert len(receipts) == 4 and receipts["pools.json"] == digest
    release.replay_supplements(receipts)
    with pytest.raises(ValueError, match="supplement source"):
        release.supplements("other")
    for name in receipts:
        with pytest.raises(ValueError, match=name+" replay"):
            release.replay_supplements({**receipts, name: "0"*64})
    put("pools.json", dict(pools, pools={"3101": [("a", "8", ((2, 0), (1, 1)))]}))
    with pytest.raises(ValueError, match="pool digest"):
        release.supplements("source")
