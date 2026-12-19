"""Keep the live deletion diagnostic separate from formal decisions, including refusals."""

from collections import Counter

import pytest

from turingbench.origin import counts_reader as reader
from turingbench.origin import counts_sensitivity as s


def rates(fpr=0.03, tpr=0.25):
    return dict(fpr=fpr, tpr=tpr, correct_human=0.2, reverse=0.05, human_error=0.2, model_error=0.4)


def test_low_prior_uses_conditional_denominators_and_no_silent_substitute_for_no_alert():
    small = s.mixture(rates(), 0.01)
    assert small["per_thousand_true"] == pytest.approx(2.5)
    assert small["per_thousand_false"] == pytest.approx(29.7)
    assert small["alert_precision"] == pytest.approx(2.5 / 32.2)
    assert small["coverage"] == pytest.approx(0.99 * 0.23 + 0.01 * 0.30)
    assert small["brier"] == pytest.approx(0.202)
    assert s.mixture(rates(0.0, 0.0), 0.1)["alert_precision"] is None
    with pytest.raises(ValueError):
        s.mixture(rates(), 1.0)


def test_large_groups_remain_whole_and_identical_scores_keep_multiplicity():
    pytest.importorskip("scipy")
    rows = [
        (str(g), y, dict(chinese=float(y + g % 2))) for g in range(15) for i in range(g + 1) for y in (0, 1)
    ]
    groups = s.split_keys(v[0] for v in rows)
    assert groups == s.split_keys(reversed(sorted(groups)))
    assert Counter(Counter(groups.values()).values()) == Counter({1: 5, 2: 5})
    removed = s.exclusions(rows)
    cal = dict(
        omissions=removed,
        groups=15,
        n=120,
        dev_auc=0.65,
        human=sorted(r[2]["chinese"] for r in rows[::2]),
        model=sorted(r[2]["chinese"] for r in rows[1::2]),
    )
    for j, fit in enumerate(s.reduced(cal)):
        for y, name in enumerate(("human", "model")):
            expected = [v["chinese"] for g, k, v in rows if k == y and groups[g] != j]
            assert fit[name] == sorted(expected)
            assert len(fit[name]) == fit["n"]
        assert fit["groups"] == 15 - removed[j]["groups"]
    wrong = rows[:]
    wrong[1] = (wrong[2][0], *wrong[1][1:])
    with pytest.raises(ValueError, match="both sides"):
        s.exclusions(wrong)
    removed[-1]["model"][0] = 999.0
    with pytest.raises(ValueError, match="partition"):
        s.reduced(cal)


def test_small_calibration_loses_gate_and_returns_uncertain_with_same_numeric_reading():
    entry = dict(n=75, groups=5, dev_auc=0.75, human=[-2] * 75, model=[2] * 75, offset=0, slope=2)
    cal = dict(
        **entry,
        omissions=[dict(human=[-2] * 15, model=[2] * 15, groups=1, offset=0, slope=2) for _ in range(5)],
    )
    obs = dict(raw=2, delta=dict(model=0.3))
    before = reader.decide(obs, cal)
    summary = s.spread(obs, s.reduced(cal), before)
    assert before["direction"] == "model" and before == reader.decide(obs, entry)
    assert summary["changed"] == summary["blocked"] == 5
    assert summary["max_change"] == 0 and summary["decisions"] == {"uncertain": 5}
    assert "暂缓" in s.describe(summary)
    frozen = reader.decide(obs, cal, 0.1, ["route"])
    assert not s.spread(obs, s.reduced(cal), frozen, 0.1, ["route"])["changed"]


def test_manual_band_uses_balanced_probability_only():
    profile = {"bands": [None] * 9 + [dict(n=7)]}
    assert s.band(profile, 1)["all"] == dict(n=7)
    assert s.band(profile, 0.9)["low"] == 0.9
    assert s.band(profile, 0.89)["all"] is None
    assert not s.band(profile, 0.9, automatic=True)


def test_equal_domain_alert_precision_uses_equal_rates_before_bayes():
    a, b = (
        dict(
            priors={str(p): s.mixture(rate, p) for p in s.PRIORS},
            sensitivity=dict(
                n=14,
                issued=1,
                changed=1,
                changes_among_issued=0,
                mean_max_change=0.3,
                fraction_changed=1 / 14,
                fraction_changed_among_issued=0,
                maximum=0.4,
            ),
        )
        for rate in (rates(0.01, 0.1), rates(0, 0))
    )
    b["sensitivity"].update(issued=0, fraction_changed_among_issued=None)
    z = s.summary([a, b])
    assert z["priors"]["0.1"]["alert_precision"] == pytest.approx(10 / 19)
    assert z["sensitivity"]["domains_issued"] == 1
    assert z["sensitivity"]["issued"] == 1
