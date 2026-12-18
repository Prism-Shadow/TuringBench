"""Small score changes can affect support even if the full margin remains unchanged."""

import pytest

from turingbench.origin import counts_devices as devices

SAMPLE = [(0, 8, 21, 4, 450), (1, 12, 5, 24, 530)]
PARAMS = dict(n=32, groups=12, dev_auc=0.7, offset=0, slope=1, human=[-1.5] * 32, model=[1.5] * 32)


def result(margin, delta, corrections=0):
    return {
        "full": dict(margin=margin, corrections=corrections, tokens=60, choice=int(margin > 0)),
        "model": margin - delta,
        "human": margin + delta,
    }


def test_withdrawal_can_change_but_probability_need_not():
    full = result(2, 0.11)
    weak = result(2, 0.075, 2)
    x = devices.compare(full, weak, SAMPLE, PARAMS)
    assert x["absolute"] == x["margin_change"] == 0
    assert x["ablation_change"] == 2 and x["changed"] and x["to_uncertain"]
    assert x["correction_flip"] and x["changes_to_count"] and not x["different_choice"]
    assert not x["opposite"]
    with pytest.raises(ValueError):
        devices.compare(full, dict(weak, full=dict(weak["full"], tokens=32)), SAMPLE, PARAMS)


def test_pair_level_counting():
    m, h, u = result(2, 0.1), result(-2, 0.1), result(-1, 0.1)
    rows = [
        dict(devices.compare(a, b, SAMPLE, PARAMS), group=i // 2, tag="HM"[i % 2])
        for i, (a, b) in enumerate([(m, h), (h, m), (m, u), (u, m)])
    ]
    out = devices.summarize(rows)
    assert out["n"] == out["changed"] == 4 and out["groups"] == out["opposite"] == 2
    assert out["from_uncertain"] == out["to_uncertain"] == 1
    assert out["ablation_change"] == 0 and out["absolute"]["median"] > 0.5
    assert out["M"]["decisions"] == {"human_model": 1, "uncertain_model": 1}
    with pytest.raises(ValueError):
        devices.summarize(rows[:3])
