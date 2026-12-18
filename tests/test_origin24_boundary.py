"""At-risk comparisons preserve preceding human sentences, option multiplicity and source changes."""

from collections import Counter

import pytest

from turingbench.origin import boundary as b
from turingbench.origin.catalog import load_json, sha256


def numeric():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("threadpoolctl")
    from turingbench.origin import boundary_lengths as lengths
    from turingbench.origin import boundary_study as st

    return np, st, lengths


def test_recover_only_shown_sentences_and_eliminate_free_text():
    tail = "_SEP_".join(str(i) for i in range(2, 20))
    assert b.sentences("0_SEP_1", tail, 1) == tuple(map(str, range(10)))
    assert b.sentences("0_SEP_1", "2", 1) is None
    assert b.sentences("0_SEP_   ", tail, 1) is None
    with pytest.raises(ValueError, match="Prompt length"):
        b.sentences("0_SEP_1", tail, 2)
    m = b.selection("['generic', 'repetition', 'generic', 'free response']")
    assert m == b.OTHER + b.REPEAT + 2 ** b.REASONS.index("generic")
    with pytest.raises(ValueError):
        b.selection("[0, 1]")
    assert b.role("baseline") == "splice"
    assert b.marks("human", 9, 8) == "false"
    assert b.marks("baseline", 4, 4) == "on"
    assert b.marks("gpt2", 4, 9) == "none"
    assert b.marks("gpt2", 4, 1) == "early"
    assert b.marks("gpt2", 4, 7) == "late"


def test_four_word_event_avoids_manufactured_sentence_crossings():
    assert b.repeat4(["a b", "c d", "a b c d", "A, b. c d", "x x x x x"]) == [0, 0, 1, 1]
    assert b.repeat4(["go home now", "go home now"]) == [0]


def test_2021_displays_anonymous_and_reproducible_totals():
    data = list(b.checked())
    sample = load_json(b.INDEX)
    assert len(data) == 6526 and len({r["group"] for r in data}) == 6335
    assert sample["counts"] == dict(
        rows=27614, before=20043, kept=19684, incomplete=228, duplicates=131, reasons_without_stop=10
    )
    assert sample["readers"] == 241 and sample["last"] == "2021-12-07"
    assert sample["incomplete"] == {"human": 84, "baseline": 104, "davinci": 40}
    result = load_json(b.SUMMARY)
    assert result["sample"] == sha256(b.INDEX)
    raw = result["raw"]
    totals = Counter()
    for r in data:
        for _, p, mask, n in r["answers"]:
            if p == 9:
                assert mask == 0
            totals[b.role(r["model"]), b.marks(r["model"], r["last"], p)] += n
    for (k, label), n in totals.items():
        assert raw[k]["counts"][label] == n
    assert raw["machine"]["counts"] == {"early": 4753, "on": 3707, "late": 5149, "none": 3402}
    assert raw["all-human"]["judgments"] == 2582 and raw["splice"]["judgments"] == 91
    assert sum(totals.values()) == 19684
    assert raw["machine"]["stops"]["on"]["reported_and_literal"] == 42


def test_only_show_opportunities_before_the_vote_and_up_to_the_switch():
    _, st, _ = numeric()
    row = dict(last=2, repeat=[0, 1, 0, 1, 1, 1, 1, 1, 1])
    early = list(st.exposures(row, 1, b.REPEAT))
    assert len(early) == 2 and not any(x[1] for x in early)
    idx = st.OUTCOMES.index("repetition")
    assert early[1][-1][idx] == 1 and early[1][-1][-1] == 1
    late = list(st.exposures(row, 4, b.REPEAT))
    assert [x[1] for x in late] == [False, False, True] and sum(x[-1][idx] for x in late) == 0
    exact = list(st.exposures(row, 2, 1 + b.REPEAT))
    assert exact[-1][-1][idx] == exact[-1][-1][0] == exact[-1][-1][1] == 1
    human = list(st.exposures(dict(row, last=9), 9, 0))
    assert len(human) == 9 and not any(x[1] or x[-1][0] for x in human)


def test_standardization_weights_machine_exposures_and_matches_reader_clusters():
    _, st, _ = numeric()
    records = []
    readers = {}
    # Two strata. First-sentence totals are 2 and 4. Human rates 1/4 and 1/2.
    for i, (arm, m, y, n) in enumerate([("A", 1, 1, 2), ("A", 0, 1, 4), ("B", 1, 4, 4), ("B", 0, 1, 2)]):
        key = "example" + str(i)
        votes = {k: (arm, 0 if k < y else 9, 0) for k in range(n)}
        readers[key] = votes
        records.append(
            dict(
                case=key,
                genre=b.GENRES[0],
                group=key,
                last=0 if m else 9,
                model="gpt2" if m else "human",
                repeat=[0] * 9,
                answers=[(*q, r) for q, r in Counter(votes.values()).items()],
            )
        )
    public = st.Risks(records).contrast(minimum=1)
    private = st.Risks(records, readers).contrast(minimum=1, components=True)
    combined = st.with_variance(public, private, adjust=True)
    v = combined["measures"]["stop"]
    assert (combined["strata"], combined["first"], combined["control"], combined["readers"]) == (2, 6, 6, 4)
    assert v["matched_human"] == pytest.approx((2 * 0.25 + 4 * 0.5) / 6)
    assert v["difference"] == pytest.approx(5 / 6 - v["matched_human"])
    assert v["se"] ** 2 == pytest.approx(v["opening_variance"] + v["reader_variance"])
    assert combined["measures"]["grammar"]["holm"] == 1
    with pytest.raises(ValueError, match="No compatible"):
        st.Risks(records).contrast(minimum=4)


def test_length_sensitivity_reuses_only_common_support():
    _, st, l = numeric()
    cases = list(b.checked())
    details = l.checked()
    x = st.Risks(cases, details=details)
    a = l.compare(x, "both")
    c = l.compare(x, "both", coarse=True)
    assert a["first"] == c["first"] == 11286 and a["control"] == c["control"] == 62107
    assert a["strata"] == 522 and c["strata"] == 72
    assert a["measures"]["literal4"]["first_events"] == c["measures"]["literal4"]["first_events"]
    assert a["measures"]["literal4"]["difference"] < 0 < a["measures"]["repetition"]["difference"]
    r = load_json(l.OUTPUT)
    assert r["baseline"] == sha256(b.SUMMARY)
    assert (
        r["results"]["both"]["measures"]["literal4"]["difference"] == a["measures"]["literal4"]["difference"]
    )
    sentences = ["a b c d", "c d e f g", "A b c d e f"] + ["one"] * 7
    assert l.features(sentences)[:3] == [[5, 1, 0, 0, 0], [6, 3, 1, 0, 0], [1, 6, 0, 0, 0]]


def test_story_position_ties_and_matched_chance_baseline():
    np, _, _ = numeric()
    from turingbench.origin import boundary_story as story

    assert story.fractions(100, 50) == pytest.approx([0, 16 / 33, 1])
    assert story.order([1, 1, 3], [0.1, 0.1, 1]) == 1.0
    assert story.order([3, 1, 1], [0, 1, 1]) == 0.0
    assert story.order([0, 0], [0, 1]) == 0.5
    assert story.order([1, 2], [0, 0]) is None
    d, w = story.jumps([1.0] * 10)
    assert np.allclose(w, 1 / 9) and np.all(d == 0)
    rows = [
        dict(group=i, model=k, last=y, weights=np.eye(9)[q])
        for i, (k, y, q) in enumerate([("a", 0, 0), ("a", 0, 0), ("a", 1, 1), ("b", 2, 2), ("b", 2, 0)])
    ]
    r = story.matched_null(rows, 100)
    assert r["hit"]["estimate"] == 0.8
    assert r["matched"]["estimate"] == pytest.approx((5 / 3 + 1) / 5)
    assert r["difference"]["estimate"] == pytest.approx(0.8 - (5 / 3 + 1) / 5)


def test_location_fit_and_calibration_never_read_held_out_features():
    np, _, _ = numeric()
    from turingbench.origin import story_location as positions

    x = np.array([[0, 0, 0, 1, 1, 1, 1, 1, 1, 1], [1, 2, 4, 0, 0, 1, 1, 1, 1, 1]], float)
    features = positions.signal(x)
    assert features[0, 2] == pytest.approx([1.0, np.sqrt(2.1), 1.0])
    assert features[0, 0, 2] == pytest.approx(7 / 9)
    train = np.array([True, False])
    design = positions.design({"s": features}, ["s"], train)
    assert np.all(design[:, 9, 10:] == 0)
    changed = features.copy()
    changed[1] *= 100
    assert np.array_equal(design[0], positions.design({"s": changed}, ["s"], train)[0])
    y = np.array([2, 9])
    theta = positions.fit(design, y)
    _, grad, hessian = positions.objective(design, y, theta)
    assert np.max(np.abs(grad)) < 1e-7
    assert np.linalg.eigvalsh(hessian).min() >= 1 - 1e-8


def test_location_auc_excludes_different_prevalences_in_other_folds():
    np, _, _ = numeric()
    from turingbench.origin import story_location as positions

    folds = np.repeat([0, 1], 3)
    z = folds.astype(float)
    label = np.array([1, 1, 0, 0, 0, 1], bool)
    weights = np.ones((2, len(folds)))
    weights[1, :2] *= 20
    assert positions.weighted_auc(label, z, weights)[0] < 0.5
    assert np.allclose(positions.within_folds(label, z, weights, folds), 0.5)
    assert np.allclose(positions.within_folds(label, label.astype(float), weights, folds), 1)
    with pytest.raises(ValueError):
        positions.within_folds(label, z, weights, label)


def test_location_predictions_recover_held_out_log_loss_and_splits():
    np, _, _ = numeric()
    from turingbench.origin import story_location as positions

    records, _ = positions.observations()
    results = load_json(positions.OUT)
    for name, rows in load_json(positions.PREDICTIONS)["arms"].items():
        summary = results["arms"][name]
        assert len(rows) == summary["n"]
        assert len({x["group"] for x in rows}) == summary["groups"]
        for train, test in positions.partitions(records, name):
            a = {x["group"] for x, draw in zip(records, train, strict=True) if draw}
            b = {x["group"] for x, draw in zip(records, test, strict=True) if draw}
            assert not a & b
            if name != "all":
                assert {x["model"] for x, draw in zip(records, train, strict=True) if draw} == {
                    "human",
                    positions.ARMS[name][0],
                }
                assert {x["model"] for x, draw in zip(records, test, strict=True) if draw} == {
                    "human",
                    positions.ARMS[name][1],
                }
        for key, values in summary["estimates"].items():
            p = np.array([x["probabilities"][key] for x in rows])
            assert np.allclose(p.sum(axis=1), 1) and np.min(p) > 0
            expected = -np.log(p[np.arange(len(p)), [x["last"] for x in rows]]).mean()
            assert values["loss"]["estimate"] == pytest.approx(expected, abs=1e-7)
            if key == "position":
                assert values["within_auc"]["estimate"] == pytest.approx(0.5)
                assert values["balanced_exact"]["estimate"] == pytest.approx(0.1)
