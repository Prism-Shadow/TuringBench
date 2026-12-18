"""Cross-group diagnostics cannot vote for their own block or change an origin estimate."""

from collections import Counter

import pytest

from turingbench.origin import counts as c
from turingbench.origin import cue_transfer as t
from turingbench.origin.catalog import load_json


def test_one_group_can_supply_many_votes_but_still_counts_only_once():
    terms = [dict(column=0, cuts=[2], cells=[[6, 2, 4], [2, 6, 4]])]
    entries = [(str(i), "group-a") for i in range(6)] + [(str(j), "other" + str(j)) for j in range(6, 9)]
    rows = [dict(case=k, group=g) for k, g in entries]
    variants = {k: [[[3], [0]]] if g == "group-a" else [[[0], [3]]] for k, g in entries}
    den, regions = t.collect(rows, variants, terms, ("original",))
    overall = regions["0.0"][t.ALL]
    assert overall == ["mixed", ["mixed"], [[6, 3, 1, 3, 0]]]
    assert den[t.ALL] == [9, 4]
    omitted = c.fold("group-a")
    assert den[omitted][0] <= 3 and regions["0.0"][omitted][0] == "sparse"
    assert regions["0.0"][omitted][2][0][0] == 0
    for code, series in regions.items():
        for i in range(5):
            a = series[i][2][0]
            expected = [(k, g) for k, g in entries if c.fold(g) != i]
            assert sum(a[:2]) == len(expected)
            assert sum(a[2:]) == len(set(g for k, g in expected))


def test_sign_requires_both_subject_and_group_information():
    assert t.classify([6, 1, 6, 1, 0], 1) == "sparse"
    assert t.classify([7, 2, 1, 2, 0], 1) == "sparse"
    assert t.classify([7, 2, 1, 2, 1], 1) == "mixed"
    assert t.classify([7, 2, 2, 1, 1], 1) == "same"
    assert t.classify([7, 2, 2, 1, 1], -1) == "opposite"
    assert t.label(["sparse", "opposite"]) == "opposite"
    assert t.label(["mixed", "sparse"]) == "sparse"
    assert t.label(["same", "mixed"]) == "mixed"


def test_all_saved_cues_have_a_cross_group_frequency_table():
    summary = load_json(t.SUMMARY)
    assert set(summary["domains"]) == set(c.NAMES)
    assert len(t.CHANGES) == 3
    for d in c.NAMES:
        doc = t.book(d)
        assert all(v == summary["domains"][d][k] for k, v in doc.items() if k not in ("bins", "denominators"))
        den = doc["denominators"]
        for i in range(2):
            assert sum(a[i] for a in den[:5]) == 4 * den[5][i]
        counts = doc["shown"]
        assert all(counts["all"][k] == counts["model"][k] + counts["human"][k] for k in counts["all"])
        assert sum(counts["all"][k] for k in t.STATUS) == counts["all"]["n"]
        reference = c.reference(d)
        assert set(doc["bins"]) == {f"{ix}.{k}" for ix, k in t.bins(reference["terms"])}
    total = summary["totals"]
    assert total["systems"]["paired"] == 14650
    assert total["systems"]["total"]["n"] == 60257
    assert total["processing"]["total"]["n"] == 61450
    assert sum(v["test"] for v in total.values()) == 30587


def test_replay_excludes_current_group_and_a_new_item_uses_all_controls():
    d = "architecture"
    ref = c.reference(d)
    rows = [v for v in c.matrix(d) if v["split"] == "test"]
    r = rows[0]
    items = c.clues(ref, r["x"][0])
    local = t.evidence(d, ref, items)
    replay = t.evidence(d, ref, items, r["case"])
    assert local and set(local) == set(replay)
    n = sum(c.fold(q["group"]) != c.fold(r["group"]) for q in rows)
    assert n < len(rows)
    assert all(v["pairs"] == n and v["excluded"] for v in replay.values())
    assert all(v["pairs"] == len(rows) and not v["excluded"] for v in local.values())
    assert c.clues(ref, r["x"][0]) == items
    with pytest.raises(KeyError):
        t.evidence(d, ref, items, "nonexistent")


def test_published_code_example_exposes_reversal():
    ref = c.reference("python")
    name = str(ref["columns"].index("n_import")) + ".0"
    cell = t.detail(t.book("python"), name, t.ALL)
    assert [(r["model"], r["human"]) for r in cell["ratings"]] == [(13, 3), (8, 9), (8, 25), (10, 10)]
    assert Counter(r["status"] for r in cell["ratings"]) == {"same": 1, "opposite": 2, "mixed": 1}
    assert cell["status"] == "opposite"
