"""Cross-check selection before feedback, both horizon interventions and aggregate timing."""

from __future__ import annotations

import math

import pytest

from turingbench.origin.catalog import RESULTS, load_json
from turingbench.origin.common import RELEASE, read

HOME = RESULTS / "choices"


def test_snapshot_counts_and_time_cutoffs():
    raw = [r for r in read(RELEASE / "sources/files.jsonl.gz") if r["study"] == "choices"]
    info = load_json(HOME / "archive.json")
    assert {r["asof"] for r in raw} == {"2019"}
    assert {r["sha256"] for r in raw} == set(info["hashes"].values()) and len(raw) == 2
    assert (info["scenarios"], info["prompts"]) == (20154, 80524)
    estimates = load_json(HOME / "baseline.json")["experiments"]
    for task, people, slow, fast in [("1", 45, 10, 36), ("2", 44, 0, 77)]:
        row = info["summary"][task]
        assert (row["people"], row["n"], row["slow"], row["fast"]) == (people, 200 * people, slow, fast)
        assert 1 < row["residual_variance"] < 1.2
        assert sum(row["changed"].values()) == 0 and max(row["max_change"].values()) < 0.0024
        decisions = estimates[task]["actions"]
        assert sum(decisions[k]["n"] for k in ("first", "interior", "last")) == row["analyzed"]
        assert decisions["first"]["states"] == 1
        assert decisions["last"]["mean"]["myopic.loss"] == decisions["last"]["mean"]["dynamic.loss"]
        assert all(x["interval"][0] < 1 < x["interval"][1] for x in estimates[task]["time"].values())
    assert estimates["1"]["actions"]["shared_change"]["groups"] == 0
    assert estimates["2"]["actions"]["shared_change"]["n"] == 420


def test_one_step_smoothing_matches_a_closed_form_normal_option():
    pytest.importorskip("scipy")
    from scipy.special import ndtr

    from turingbench.origin import choice_values as cv

    table = cv.Bellman(1, "published", 0.01)
    # With two steps left, choosing 2 preserves today's information. Choosing 1 updates the mean.
    # E[max(Z,0)] = sd*phi(mean/sd) + mean*Phi(mean/sd).
    for i in [0, 2, 5, 8]:
        sd = math.sqrt(10 / (1 + i) - 10 / (2 + i))
        for d in (-2.0, -0.1, 0.0, 0.3, 1.4):
            expected = (
                d
                + sd * math.exp(-0.5 * (d / sd) ** 2) / math.sqrt(2 * math.pi)
                + d * ndtr(d / sd)
                - max(0.0, d)
            )
            assert table.gap(i, 8 - i, d) == pytest.approx(expected, abs=1.2e-5)
            assert table.gap(i, 9 - i, d) == pytest.approx(d)
    assert cv.position(1, "published", ([-2, 1], [0]))[0] == pytest.approx(-1 / 3)
    assert cv.opportunity(-2, 0.75) == 1.5 and cv.opportunity(2, 0.75) == 0.5


def test_equal_uncertainty_symmetry_and_nonzero_value_of_information():
    pytest.importorskip("scipy")
    from turingbench.origin import choice_values as cv

    for setting in cv.SETTINGS:
        table = cv.Bellman(2, setting, 0.01)
        for a, b in [(0, 0), (0, 2), (4, 4), (3, 6)]:
            for d in (-1.5, 0.2, 4):
                assert table.gap(a, b, d) == pytest.approx(-table.gap(b, a, -d), abs=1e-9)
        assert table.gap(0, 2, 0) > 0
        assert abs(table.gap(4, 4, 0)) < 1e-9


def test_letter_and_line_permutations_are_balanced_and_answer_blind():
    pytest.importorskip("scipy")
    from turingbench.origin import choice_tasks as ct

    past = [[3, -2], [1]]
    job, flip = ct.task_spec(2, past, 7)
    other, reverse = ct.task_spec(2, past[::-1], 7)
    assert job == other and flip != reverse
    assert set(job) == {"case", "task", "history", "remaining"}
    messages = ct.presentations(job)
    final = ct.presentations(ct.task_spec(2, past, 1)[0])
    assert len(set(messages)) == 4
    assert [s.replace("this one: 7.", "this one: 1.") for s in messages] == final
    past[1].append(999)
    assert messages == ct.presentations(job)
    a, b = math.log(0.7), math.log(0.1)
    rows = [[a, b], [b, a], [a, b], [b, a]]
    position_blind = ct.summarize(rows)
    assert position_blind["p"] == pytest.approx(0.875)
    assert position_blind["mass"] == pytest.approx(0.8)
    assert position_blind["consistent"] == 1
    letter_only = ct.summarize([[a, b]] * 4)
    assert letter_only["p"] == 0.5 and letter_only["action"] == 0.5
    assert letter_only["letter_change"] == 1 and letter_only["line_change"] == 0
    assert ct.summarize([[a, b], [b, a], [b, a], [a, b]])["line_change"] == 1


def test_timing_is_matched_by_person_and_step():
    pytest.importorskip("scipy")
    from turingbench.origin import choice_study as cs

    def sample(tag, step, delay, hard):
        ref = dict(probe=None, dynamic=0.5, gap=0.0, myopic=0.5, posterior=0.5, z=0.25 if hard else 2.0)
        return dict(
            case=tag,
            step=step,
            ms=delay,
            group=tag,
            complete=True,
            human=1,
            delta=0,
            comparison={s: ref for s in cs.TIME},
        )

    rows = [
        sample("a", 4, 1000, True),
        sample("a", 4, 500, False),
        sample("a", 4, 99, True),
        sample("a", 7, 250, True),
        sample("a", 4, 20000, False),
        sample("b", 7, 300, False),
    ]
    a, b = cs.aggregate_one(rows, {})
    assert not b["time"]
    assert a["time"]["published"]["layers"] == 1
    assert a["time"]["published"]["effect"] == pytest.approx(math.log(2))
    assert a["stats"]["all"]["n"] == 4 and a["stats"]["all_latencies"]["n"] == 5
