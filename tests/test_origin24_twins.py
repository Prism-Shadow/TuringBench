"""Checks on the two available snapshots and order-neutral scoring of invented versions."""

from collections import Counter

import pytest

from turingbench.origin import twins
from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import RELEASE, read


def test_historical_balanced_units_and_no_original_sentences():
    files = [row for row in read(RELEASE / "sources/files.jsonl.gz") if row["study"] == "twins"]
    assert {v["name"].split("/")[-1]: v["sha256"] for v in files} == twins.HASHES
    assert max(v["asof"] for v in files) < "2022"
    idx = load_json(twins.INDEX)
    labels = list(read(twins.LABELS))
    assert sha256(twins.LABELS) == idx["labels"]
    assert idx["counts"] == Counter(r["section"] for r in labels) == dict(zh=148, train_xl=5000, dev=284)
    assert idx["audit"]["dev"]["singles"] + idx["counts"]["dev"] * 2 == 1267
    assert idx["audit"]["train_xl"]["duplicate_pair"] == 4
    assert idx["audit"]["zh"]["variable_answers"] == 6
    assert sum(1 for v in labels if v["section"] == "zh" and v["same_question"]) == 31
    assert len(set(v["pair"] for v in labels)) == 5432
    assert all(
        set(r) == {"group", "lengths", "section", "pair", "same_question", "y"} and sorted(r["y"]) == [0, 1]
        for r in labels
    )


def test_common_words_removed_once_including_insertions():
    assert twins.difference([1, 2, 3, 4], [1, 5, 4]) == ([2, 3], [5])
    assert twins.difference([1], [1, 1]) == ([], [1])
    assert twins.difference("abc", "bc") == ("a", "")
    assert twins.difference("same", "same") == ("", "")
    with pytest.raises(ValueError):
        twins.assemble("zh", 1, 1, ["a", "b"], ["a", "b"], ["same", "same"])


def test_each_version_is_a_separate_question():
    pytest.importorskip("scipy")
    from turingbench.origin import twin_tasks as t

    label, private = twins.assemble(
        "dev", 3, 3, ["Row X small .", "Row X big ."], ["", ""], ["table", "desk"]
    )
    assert len(t.labels()) == 5432 and sorted(label["y"]) == [0, 1]
    full = t.present(private, "full")
    cue = t.present(private, "cue")
    for left, right in zip(full, cue, strict=True):
        assert ("small" in left) != ("big" in left)
        assert ("small" in left) == ("small" in right)
        assert "Row X" in left and "Row X" not in right
        assert all(v in right and v in left for v in ("desk", "table"))
    assert len(set(full)) == len(set(cue)) == 4
    assert "y" not in private


def test_swapping_a_favored_letter_does_not_solve_a_pair():
    pytest.importorskip("scipy")
    from turingbench.origin.twin_study import scores

    a, b = [-0.5, -2], [-2, -0.5]
    opposite = scores([0, 1], [a, b, b, a])
    assert opposite["accuracy"] == opposite["both"] == opposite["robust"] == 1 and opposite["same"] == 0
    fixed = scores([0, 1], [a, b, a, b])
    assert fixed["one"] == fixed["same"] == 1 and fixed["both"] == 0
    letter = scores([0, 1], [a, a, a, a])
    assert letter["both"] == letter["same"] == 0 and letter["tied"] == 1
    mixed = scores([0, 1], [a, [-1, -1.5], b, a])
    assert mixed["both"] == 1 and mixed["robust"] == 0
    assert mixed["consistent"] == 0.5
