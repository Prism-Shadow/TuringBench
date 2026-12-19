"""Matched order partition, real abstentions, and empirical random-question references."""

from itertools import product

import pytest

from turingbench.origin.catalog import RESULTS, load_json


def test_tested_sets_and_macro_averages():
    panel = load_json(RESULTS / "matched/review.json")
    assert panel["engine"] == "review" and len(panel["archives"]) == 16
    primary = [r for r in panel["archives"].values() if not r["meta"]["external"]]
    assert len(primary) == 12
    m = panel["macro"]["all"]
    assert m["native"]["n"] == 7335 and m["equal"]["n"] == m["matched"]["n"] == 7183
    for r in panel["archives"].values():
        t = r["meta"]
        assert t["total"] == t["n"] + t["omitted"]
        for mode in ("held",) if t["external"] else ("held", "all"):
            arm = r[mode]
            for view in ("native", "equal", "matched"):
                x = arm[view]
                n = x["n"]
                c = x["counts"]
                assert sum(c[k] for k in ("mixed", "ties_at_end", "all_above", "all_below", "all_equal")) == n
                assert c["complete"] <= c["all_alerts"] <= c["any_alert"] <= n
                assert c["complete"] + c["abstained"] <= n
                assert c["reversed"] <= min(c["any_false_human"], c["human_flag"])
                assert sum(v for k, v in c.items() if k.startswith("detected_")) == n
                assert c["tie"] >= c["all_equal"] + c["ties_at_end"]
    c = m["native"]["counts"]
    assert (c["all_above"], c["mixed"], c["complete"], c["reversed"]) == (6324, 948, 2167, 4)
    assert panel["archives"]["crosswoz"]["held"]["native"]["counts"]["mixed"] == 261
    for k, value in m["native"]["estimates"].items():
        assert value == pytest.approx(sum(r["all"]["native"]["estimates"][k] for r in primary) / 12)
        assert m["difference"]["estimates"][k] == pytest.approx(
            m["equal"]["estimates"][k] - m["matched"]["estimates"][k]
        )


def test_strict_partition_and_opposite_directions():
    pytest.importorskip("scipy")
    from turingbench.origin import matched

    h, m, u = "human", "model", "uncertain"
    scores = [
        [0.1, 0.8, 0.9],
        [0.8, 0.1, 0.1],
        [0.4, 0.2, 0.7],
        [0.5, 0.5, 0.5],
        [0.2, 0.2, 0.9],
        [0.6, 0.6, 0.2],
    ]
    decisions = [[h, m, m], [m, h, h], [u, h, m], [u, u, u], [h, h, m], [u, u, h]]
    data, ref = matched.measures(scores, decisions)
    assert [data[k].sum() for k in matched.TAGS] == [1, 1, 1, 1, 2]
    assert data["paired"].tolist() == [1, 0, 0.5, 0.5, 0.75, 0.25]
    assert data["minimum"].tolist() == [1, 0, 0, 0.5, 0.5, 0]
    assert data["reversed"].tolist() == [False, True, False, False, False, False]
    assert data["opposite"].sum() == 2
    assert data["complete"].sum() == 1
    with pytest.raises(ValueError):
        matched.measures(scores, [["bogus"] * 3] * 6)


def test_unpaired_reference_by_exhaustive_enumeration():
    pytest.importorskip("scipy")
    from turingbench.origin.matched import reference

    h = [0, 0.4, 0.7]
    a = [[0.4, 0.4, 0.1], [0.2, 0.8, 0.7], [0.8, 0.8, 0.85]]
    r = reference(h, a)
    all_pairs = [(y, z) for y in h for z in a]
    assert r["min_strict_unpaired"] == pytest.approx(sum(y < min(z) for y, z in all_pairs) / len(all_pairs))
    points = [(y, z) for y in h for z in product(*zip(*a, strict=True))]
    assert r["independent"] == pytest.approx(sum(y < min(z) for y, z in points) / len(points))
    assert r["auc"] == pytest.approx(
        sum((y < t) + 0.5 * (y == t) for y, z in all_pairs for t in z) / (len(all_pairs) * 3)
    )
    assert r["minimum_auc"] == pytest.approx(
        sum((y < min(z)) + 0.5 * (y == min(z)) for y, z in all_pairs) / len(all_pairs)
    )


def test_score_cards_rebuild_every_total_and_link_existing_examples():
    from turingbench.origin import gallery
    from turingbench.origin import matched_view as v

    corpus = v.pack("review")
    ids = [a["case"] for panel in corpus.values() for a in panel["items"]]
    assert len(set(ids)) == len(ids) == 9533
    assert len(set(ids) & {r["case"] for r in gallery.build()["rows"]}) == 607
    cn = corpus["crosswoz"]
    example = next(r for r in cn["items"] if r["case"] == "03b32d632545e58881642b1b")
    d = v.evaluate(example["native"], cn["sources"])
    assert d["reversed"] and d["mixed"] and d["opposite"]
    e = v.evaluate(example["equal"], cn["sources"])
    assert e["all_above"] and e["abstained"] and not e["reversed"]


def test_score_cards_reject_non_numeric_extra_text_and_unknown_votes():
    from turingbench.origin.matched_view import evaluate

    source = ["human", "other"]
    for edits in (
        dict(p=[0.2, 1.1]),
        dict(p=[0.2, float("nan")]),
        dict(choices="hz"),
        dict(choices="hmh"),
        dict(extra="body"),
    ):
        with pytest.raises(ValueError):
            evaluate(dict(p=[0.1, 0.7], choices="hm") | edits, source)


def test_count_adapter_uses_only_the_same_archived_questions():
    from turingbench.origin import gallery
    from turingbench.origin import matched_view as v

    groups = v.gallery()
    assert set(groups) == {"counts", "review"}
    book = groups["counts"]
    ids = {a["case"] for panel in book.values() for a in panel["items"]}
    assert len(book) == 12 and len(ids) == 7104
    assert all(not r["external"] and set(r["panels"]) == {"native"} for r in book.values())
    assert len(ids & {r["case"] for r in gallery.build()["rows"]}) == 607
    panel = load_json(RESULTS / "matched/counts.json")
    x = panel["macro"]["all"]["native"]
    c = x["counts"]
    assert x["n"] == 7104 and x["estimates"]["complete"] == pytest.approx(0.04717, abs=0.00001)
    assert (c["all_above"], c["mixed"], c["complete"], c["reversed"]) == (3246, 2342, 296, 31)
    qa = panel["archives"]["held-open-qa"]["all"]["native"]["counts"]
    assert qa["opposite"] == 305 and not qa["complete"]
