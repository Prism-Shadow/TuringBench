from collections import Counter
from itertools import product

import pytest

from turingbench.origin import leads
from turingbench.origin.catalog import load_json


def test_checked_offsets_and_newlines_in_xsum():
    assert leads.locate(r"it's a note", r"it\'s", 1, 5) == (0, 4, False)
    assert leads.locate(r"it\'s a note", r"\nit", 0, 3) == (0, 2, False)
    assert leads.locate("two words", r"words\n", 0, 6) == (4, 9, True)
    with pytest.raises(ValueError):
        leads.locate("another word", "word", 1, 5)
    with pytest.raises(ValueError):
        leads.locate("another word", r"another\n", 0, 8)
    assert leads.letters("ABC。 １２!") == "abc12"


def test_mark_votes_distinct_from_shared_spans():
    workers = {"A": [("intrinsic", 0, 3), ("intrinsic", 0, 2)], "B": [("intrinsic", 4, 7)], "C": [None]}
    r = leads.classify("one two", workers, {})
    assert r["intrinsic"] == 2 and not r["intrinsic_shared"] and not r["mixed"]
    workers["B"].append(("intrinsic", 0, 1))
    workers["C"].append(("intrinsic", 2, 3))
    v = leads.classify("one two", workers, {"a": "yes", "b": "NULL"})
    assert v["intrinsic"] == 3 and v["intrinsic_shared"] and v["mixed"]
    assert v["extrinsic"] == 0 and v["followup"] == {"yes": 1, "no": 0, "NULL": 1}


def test_reuse_all_supplied_pairs_without_imputing_votes():
    rows = leads.records()
    assert len(rows) == 500
    assert Counter(r["detector"] for r in rows) == dict(included=413, screened=86, incomplete=1)
    assert sum(r["complete"] for r in rows) == 499
    votes = load_json(leads.OUT / "ratings.json")
    assert votes["followup"]["Gold"]["observed"] == 0
    for name in leads.MODELS:
        for key in leads.CATEGORIES:
            comparisons = votes["analyses"]["primary"][key][name]
            counts = Counter(
                int(r["summary"][name][key]) - int(r["summary"][leads.HUMAN][key])
                for r in rows
                if r["complete"]
            )
            assert all(counts[int(k)] == n for k, n in comparisons["differences"].items())
            estimate = sum(k * n for k, n in counts.items()) / (3 * 499)
            assert comparisons["means"]["vote_difference"] == pytest.approx(estimate)
            assert 0 < comparisons["p"] <= comparisons["holm"] <= 1


def test_exact_paired_probability_matches_every_swap():
    pytest.importorskip("numpy")
    from turingbench.origin.lead_study import exact_tail

    for votes in ([0], [3, 2, 0, -1], [3, 2, 2, 3, 1, 1], [-2, -1, -3, -2, 0, 1, 1, 3]):
        alternatives = [
            abs(sum(a * b for a, b in zip(votes, s))) for s in product((-1, 1), repeat=len(votes))
        ]
        assert exact_tail(votes) == sum(w >= abs(sum(votes)) for w in alternatives) / len(alternatives)
    with pytest.raises(ValueError):
        exact_tail([1, 4])


def test_article_ranking_has_no_scores_from_the_reference():
    pytest.importorskip("numpy")
    from turingbench.origin.lead_study import rank_versions

    version = {
        k: dict(intrinsic=int(i == 1), extrinsic=2, units=i, new_terms=3 - i, new_pairs=0)
        for i, k in enumerate(leads.MODELS)
    }
    scores = dict(zip(leads.MODELS, [0, 0, 0, 1]))
    assert rank_versions(version, scores, "extrinsic") == (0, {})
    n, ranks = rank_versions(version, scores, "intrinsic")
    assert n == 3 and ranks == pytest.approx(
        dict(detector=1 / 3, units=1 / 3, new_terms=2 / 3, new_pairs=1 / 2)
    )
    assert leads.novelty("a b b", "b a c") == dict(units=3, new_terms=1 / 3, new_pairs=1)


def test_reader_counts_and_all_four_way_scores():
    result = load_json(leads.OUT / "identification.json")
    assert result["n"] == 413
    assert set(result["readings"]) == set(leads.VIEWS)
    for view, rows in result["readings"].items():
        for item in rows.values():
            assert sum(item["decisions"].values()) == sum(item["domains"].values()) == 413
        tests = result["diagnostics"][view]["scores"]
        for name in leads.MODELS:
            q = tests[name]
            assert q["real"] == q["synthetic"] == q["groups"] == 413
            assert q["issued_fpr"] == pytest.approx(rows[leads.HUMAN]["decisions"].get("model", 0) / 413)
            assert q["issued_tpr"] == pytest.approx(rows[name]["decisions"].get("model", 0) / 413)
        rank = result["diagnostics"][view]["rank"]
        assert [(rank[k]["n"], rank[k]["pairs"]) for k in ("intrinsic", "extrinsic")] == [
            (338, 1347),
            (248, 937),
        ]
        assert all(t["interval"]["detector"][0] <= 0.5 <= t["interval"]["detector"][1] for t in rank.values())
    choices = Counter()
    for source in leads.MODELS:
        choices.update(result["readings"]["native"][source]["decisions"])
    assert choices == {"model": 9, "human": 79, "uncertain": 1564}
