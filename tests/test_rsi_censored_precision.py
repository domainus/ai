"""A diagnostic opening cannot regain eligibility or lose the failed-bound evidence."""

import numpy as np
import pytest
import torch

from research.llm_rsi.censored import precision
from research.llm_rsi.records import save


def test_original_rejection_cannot_be_dropped():
    flags = [list(k) for k in precision.FLAGGED]
    risk = dict(flagged=flags, ball_witnesses=[29., 30.54, 30.18], promotion_eligible=False, position_screen_pass=False, first_pair_bound=12.)
    record = dict(training=precision.TRAINING, diagnostic_only=risk, pair_log_odds=31.93, logit_range_bound=52.8)
    precision.check_lock(record)
    for new in (dict(ball_witnesses=[]), dict(flagged=flags[1:]), dict(promotion_eligible=True), dict(first_pair_bound=30.),
                dict(position_screen_pass=True)):
        with pytest.raises(ValueError, match="diagnostic lock"):
            precision.check_lock(dict(record, diagnostic_only={**risk, **new}))
    with pytest.raises(ValueError, match="diagnostic lock"):
        precision.check_lock(dict(record, training="new-run"))
    for value in (29.9, 32, np.nan):
        with pytest.raises(ValueError, match="diagnostic lock"):
            precision.check_lock(dict(record, pair_log_odds=value))


def test_hook_and_diagnostic_veto(tmp_path, monkeypatch):
    flagged = (77777, "static", 4)
    monkeypatch.setattr(precision, "FLAGGED", (flagged,))
    out = tmp_path/str(flagged[0])
    out.mkdir()
    layer = torch.nn.Identity()
    x = torch.zeros((precision.POSITIONS, 1, 16), dtype=torch.float64)
    x[0, :, [4, 12]] = 33
    x[precision.ROLLOUTS:, 0, 1] = torch.arange(1260) % 11
    with precision.capture(layer, out, *flagged):
        assert layer(x) is x
    assert not layer._forward_hooks
    ref = x[precision.ROLLOUTS:precision.ROLLOUTS+630, 0].numpy().reshape(10, 63, 16).transpose(1, 0, 2)
    save(out/"static_4.npz", path_logits=ref)
    result = precision.annotate({"numeric_gates": True}, tmp_path)
    assert not result["numeric_gates"] and not result["promotion_eligible"] and result["outcome_gates_only"]
    item, = result["position_diagnostics"]
    assert not item["below_30"] and item["max_odds_log"] == pytest.approx(33-np.log(7))
    with pytest.raises(ValueError, match="reference path"):
        precision.measure(x[:, 0].numpy(), ref+.01)
    x[1, 0, 12] = 80
    with pytest.raises(ValueError, match="saturation"):
        precision.measure(x[:, 0].numpy(), ref)


def test_direction_witness():
    from research.llm_rsi.censored.audit import odds_screen
    w, h, b = np.zeros((16, 32)), np.ones(32), np.zeros((64, 8))
    w[[0, 8], 0] = 6.
    exact = 6*np.sqrt(32)-np.log(7)
    assert precision.witness(w, h, b) == pytest.approx(exact)
    assert odds_screen(w, h, b) == pytest.approx(exact)
