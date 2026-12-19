"""Only anonymous survey numbers are available to the offline reader analysis."""

from collections import Counter

import pytest

from turingbench.origin import puns
from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import read


def test_distinct_survey_panels_and_no_cross_page_rater_identity():
    info = load_json(puns.INDEX)
    assert info["file"] == sha256(puns.SURVEYS)
    assert info["pages"] == 78 and info["human_matched"] == 156
    assert sum(v["ratings"] for v in info["surveys"].values()) == 11544
    changes = Counter()
    for row in read(puns.SURVEYS):
        assert set(row) == {"group", "surveys", "trials"}
        assert all(set(t) == {"case", "same_as", "blank"} for t in row["trials"])
        assert all(
            type(x) is int
            for page in row["surveys"].values()
            for person in page
            for ballot in person
            for item in ballot
            for x in item
        )
        changes[tuple(sorted(row["surveys"]))] += 1
    assert changes == {("fun", "grammar", "pun"): 70, ("fun", "grammar"): 4, ("pun",): 4}
    tasks = list(puns.trials())
    assert len(tasks) == 156
    assert len({t["case"] for t in tasks}) == 156
    assert sum(not t["blank"] and len(t["ratings"]) == 3 for t in tasks) == 137


def test_unnumber_alternatives_and_preserve_repeated_text():
    sample = {
        "Input.Pun_word_1": "tale",
        "Input.Pun_alter_1": "tale-tail",
        "Input.order_info_1": "5-4-0-1-3-2",
    }
    for j in range(1, 7):
        sample[f"Input.Sentence1_{j}"] = f"v{j}"
        sample[f"Answer.Sentence1_{j}"] = j % 6
    task, v = puns.restore(sample, 1, range(6))
    assert task["options"] == ["v3", "v4", "v6", "v5", "v2", "v1"]
    assert v == [3, 4, 0, 5, 2, 1]
    assert puns.classes(["A", "B", "A", "C"]) == [0, 1, 0, 3]
    sample["Input.order_info_1"] = "5-4-0-1-3-3"
    with pytest.raises(ValueError):
        puns.restore(sample, 1, range(6))


def test_scores_treat_na_before_averaging_and_keep_readers_together():
    pytest.importorskip("scipy")
    from turingbench.origin import puns_study as s

    row = {"ratings": {"fun": [[[1, 0], [3, 0]], [[5, 0]]]}}
    assert s.outcome(row, "fun", 0) == 3
    assert s.outcome(row, "fun", 0, distinct=True) == 3.5
    assert s.outcome(row, "fun", 1) == 0
    assert s.outcome(row, "fun", 1, minimum=True) == 1
    assert s.numeric("pun", 1) == 1 and s.numeric("pun", 2) == 0
    report = load_json(s.REPORT)
    assert report["inventory"] == sha256(puns.INDEX)
    assert report["tests"] == 15
    assert [report["measures"]["complete"][k]["tasks"] for k in ("pun", "fun", "grammar")] == [145, 140, 140]
    assert report["measures"]["complete"]["fun"]["versus_human"]["topic"]["comparisons"]["lower"] == 121


def test_all_six_positions_are_equal_and_no_known_source_enters_prompt():
    pytest.importorskip("scipy")
    from turingbench.origin import pun_choice as c
    from turingbench.origin import pun_selection as s

    job = dict(case="sample", word="tale", alternative="tail", options=["u", "v", "w", "", "", "x"])
    msgs = c.presentations(job, "fun")
    assert len(msgs) == 12 and all(m.count(c.EMPTY) == 2 for m in msgs)
    assert all("human" not in m.lower() for m in msgs)
    for col in zip(*c.shuffled(job), strict=True):
        assert sorted(col) == sorted(list(range(6)) * 2)
    assert s.same_text(dict(same_as=puns.classes(job["options"])), 3, [1, 2, 3, 4, 5, 6]) == 4.5
