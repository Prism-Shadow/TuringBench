"""Leave-one-out comparisons must never count a reader as part of their own reference."""

import itertools
import math

import pytest

from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import RELEASE, read, rng

HOME = RELEASE / "data/indirect"


def helpers():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import indirect as src
    from turingbench.origin import indirect_study as analysis

    return np, src, analysis


def test_just_five_counts_are_public():
    sample = load_json(HOME / "sample.json")
    rows = list(read(HOME / "votes.jsonl.gz"))
    assert sample["votes"] == sha256(HOME / "votes.jsonl.gz")
    assert sample["votes_per_row"] == {"4": 20, "5": 34248}
    assert sample["kept"] == len(rows) == len({r["case"] for r in rows}) == 3312
    assert all(set(r) == {"case", "scene", "votes"} and len(r["votes"]) == sum(r["votes"]) == 5 for r in rows)
    assert sum(5 in r["votes"] for r in rows) == 2316


def test_five_vote_holdout_no_majority_after_removing_vote():
    np, _, st = helpers()
    # AAABB loses its majority when any A is withheld. Both B votes still have AAA as reference.
    matrix = st.heldout([3, 2, 0, 0, 0])
    assert matrix.sum() == matrix[0, 1] == 2
    assert st.heldout([2, 2, 1, 0, 0]).sum() == 0
    with pytest.raises(ValueError):
        st.heldout([4, 0, 0, 0, 0])
    for labels in itertools.combinations_with_replacement(range(5), 5):
        exp = np.zeros((5, 5), int)
        for j, v in enumerate(labels):
            left = labels[:j] + labels[j + 1 :]
            for k in set(left):
                if left.count(k) >= 3:
                    exp[k, v] += 1
        assert np.array_equal(exp, st.heldout(np.bincount(labels, minlength=5)))


def test_merged_bins_duplicate_filter_and_privacy():
    _, src, _ = helpers()
    assert (
        src.bins(
            "Probably yes / sometimes yes#Probably no#Yes, subject to some conditions#I am not sure how X will interpret Y’s answer#Other"
        )
        == [1] * 5
    )
    ex = {"question-X": "Tea?", "answer-Y": "Only with sugar.", "judgements": "No#No#No#No#No"}

    def row(i, q, a):
        return {**ex, "id": str(i), "question-X": q, "answer-Y": a}

    data = [row(0, "Tea?", "Hot."), row(1, "TEA", " Cold."), row(2, "Soup!", "HOT")]
    chosen = list(src.choose(data))
    assert chosen == list(src.choose(data[::-1]))
    assert all(len({src.norm(r[k]) for r in chosen}) == len(chosen) for k in ("question-X", "answer-Y"))
    job = dict(case="hidden-case", context="Cafe", question="Tea?", reply="I only drink coffee.")
    texts = src.presentations(job, src.GOAL)
    assert len(texts) == 10
    assert all(job["case"] not in t and "Tea?" in t and "coffee." in t for t in texts)
    assert all(sorted(p) == list(range(5)) for p in src.shuffled(job))
    assert all(sorted(x) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4] for x in zip(*src.shuffled(job), strict=True))


def test_human_agreement_and_constant_comparison():
    np, src, st = helpers()
    votes = np.array([r["votes"] for r in src.trials()])
    cells = np.stack([st.heldout(v) for v in votes])
    counts, human, den = st.summarize(votes, cells)
    assert counts["denominators"] == [15271, 5707, 1238]
    assert counts["unique"] == [3257, 1196, 274]
    assert counts["reader_hits"] == [13992, 127, 129]
    assert counts["pairs_agree"] == pytest.approx(0.8497282608695652)
    base, hits = st.current(votes, cells, np.zeros(len(cells), int))
    assert base["hits"] == [7803, 5707, 1238]
    deltas = np.stack([hits - human] * 3, 1)
    out = st.intervals(deltas, den, draws=48)
    assert out["contrasts"]["q25"] == out["contrasts"]["phi"]
    assert out["contrasts"]["phi"]["no_as_yes"]["diff"] == pytest.approx(1 - 127 / 5707)


def test_every_leave_one_out_matrix_from_anonymous_votes_and_ten_presentations():
    """Independent scalar check, including ties and changes when option order is reversed."""
    summary = load_json(RELEASE / "results/indirect/interpretations.json")
    for name, reported in summary["models"].items():
        matrix = [[0] * 5 for _ in range(5)]
        changed = 0
        for ballot, output in zip(read(HOME / "votes.jsonl.gz"), read(HOME / f"{name}.jsonl.gz"), strict=True):
            assert output["case"] == ballot["case"] and output["goal"] == "interpret"
            ids = list(range(5))
            rng("circa-read-v1", ballot["case"]).shuffle(ids)
            orderings = [items[i:] + items[:i] for items in (ids, ids[::-1]) for i in range(5)]
            rows = [
                [scores[order.index(k)] for k in range(5)]
                for scores, order in zip(output["scores"], orderings, strict=True)
            ]

            def winner(values):
                sums = [math.fsum(column) for column in zip(*values, strict=True)]
                return sums.index(max(sums))

            selected = winner(rows)
            changed += winner(rows[:5]) != winner(rows[5:])
            choices = [k for k, count in enumerate(ballot["votes"]) for _ in range(count)]
            for omit in range(5):
                rest = choices[:omit] + choices[omit + 1:]
                for k in set(rest):
                    if rest.count(k) >= 3:
                        matrix[k][selected] += 1
        assert changed == reported["checks"]["direction_changed"]
        assert matrix == reported["matrix"]
        assert [sum(matrix[i][i] for i in range(5)), matrix[1][0], matrix[2][0]] == reported["hits"]
