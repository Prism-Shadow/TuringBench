"""Public aggregate invariants and invented sequences, with no user logs in tests."""

from collections import Counter
from importlib.util import find_spec

import pytest

from turingbench.origin.catalog import RESULTS, load_json

with_arrays = pytest.mark.skipif(find_spec("numpy") is None, reason="optional numerical study")


def test_totals_and_sensible_comparisons():
    a = load_json(RESULTS / "save-behavior.json")["audit"]
    main = load_json(RESULTS / "document-returns.json")
    any_doc = load_json(RESULTS / "document-switch.json")
    pref = main["panels"]["all"]
    c = pref["n_actions"]
    gate = any_doc["summary"]
    report = main["audit"]
    assert sum(a[k] for k in ("open", "edit", "save", "close")) == 659460
    assert a["edit"] == report["edits"] == report["unique_times"] == 485621
    assert report["edits"] == sum(report[k] for k in ("last", "same", "next_late", "switched"))
    assert sum(report[f"candidates_{i}"] for i in range(4)) == report["switched"] == 28474
    assert pref["steps"] == report["candidates_3"] == gate["switched"] == 15095
    assert pref["participants"] == gate["users_switched"] == 73
    assert sum(main["panels"][k]["steps"] for k in ("closed", "saved", "no_save_seen")) == pref["steps"]
    assert main["archive"] == any_doc["archive"]
    assert main["features"]["events"] == any_doc["features"] == 70
    assert c["events_top1"] - c["last_top1"] == c["gained"] - c["lost"] == 204
    assert c["events_top1"] - c["skip_closed_top1"] == -5
    assert pref["interval"]["skip_gain"][0] < 0 < pref["interval"]["skip_gain"][1]
    assert pref["limits"]["brier_gain"]["conservative"][1] < 0
    assert pref["limits"]["top1_gain"]["conservative"][0] > 0
    assert sum(c[f"observed_{i}"] for i in range(4)) == pref["steps"]
    assert gate["steps"] == 155678 and gate["participants"] == 74
    assert gate["selected_correct"] == 5892
    assert gate["estimates"]["selected_precision"] == pytest.approx(
        gate["selected_correct"] / gate["selected"]
    )
    assert gate["estimates"]["selected_recall"] == pytest.approx(gate["selected_correct"] / gate["switched"])


@with_arrays
def test_freeze_at_edit_and_keep_all_labels():
    from turingbench.origin import resume_context as m

    history = [(i, 0, i, 1) for i in range(3)]
    # Save candidate 1, close candidate 2. Candidate 0's save coincides with the current edit.
    fixed = history + [(3, 2, 1, 0), (4, 3, 2, 0), (5, 2, 0, 0), (5, 0, 3, 3)]
    outcomes = []
    for tail in [
        [(7, 0, 2, 4)],
        [(6, 1, 2, 0), (7, 2, 3, 0), (10, 0, 1, 10)],
        [(11, 0, 0, 9)],
        [(6, 0, 4, 2)],
        [(6, 0, 3, 1)],
    ]:
        a = Counter()
        ((q, y, gap),) = list(m.opportunities(fixed + tail, a, continuations=True))
        m.verify(a)
        assert q.options == (2, 1, 0)
        assert q.statuses == (2, 1, 0) and q.status == 2
        assert y == len(outcomes) and gap == tail[-1][0] - 5
        assert [len(q.features[k]) for k in m.POLICIES] == [26, 42, 70]
        outcomes.append(q)
    assert all(q == outcomes[0] for q in outcomes)
    assert not list(m.opportunities(fixed + [(6, 0, 3, 2)], Counter()))


@with_arrays
def test_gaps_merged_events_reopening_and_ambiguous_order():
    from turingbench.origin import resume_context as m

    seq = [(i, 0, i, 2) for i in range(3)]
    seq += [(2, 0, 2, 1), (3, 3, 2, 0), (4, 1, 2, 0), (5, 0, 3, 1)]
    a = Counter()
    ((q, y, _),) = list(m.opportunities(seq + [(m.GAP + 5, 0, 2, 8)], a))
    assert q.counts == (1, 1, 1) and q.status == 0 and y == 0 and a["same_document_tie"] == 1
    m.verify(a)
    for tail, kind in [
        ([(m.GAP + 6, 0, 2, 8)], "next_late"),
        ([(7, 0, 2, 1), (7, 0, 1, 1), (8, 0, 1, 1)], "next_ambiguous"),
    ]:
        audit = Counter()
        assert not list(m.opportunities(seq + tail, audit))
        m.verify(audit)
        assert audit[kind] == 1
    with pytest.raises(ValueError):
        list(m.opportunities(list(reversed(seq)), Counter()))


@with_arrays
def test_ties_and_out_of_list_destinations():
    import numpy as np

    from turingbench.origin import resume_context as m
    from turingbench.origin import resume_study as fit

    q = [
        m.Question(3, (2, 1, 0), {}, (2, 2, 2), (1, 0, 1), v[0], v) for v in [(2, 2, 2), (2, 1, 0), (0, 2, 0)]
    ]
    probs = np.asarray([[0.1, 0.3, 0.1, 0.5], [0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.1, 0.7]])
    out = fit.measures(q, np.asarray([0, 1, 3]), dict(events=probs, edits=probs, sequence=probs))
    assert out["skip_closed_top1"].tolist() == [True, True, False]
    assert out["events_top1"].tolist() == [False, False, False]
    assert out["events_top4way"].tolist() == [False, False, True]
    assert out["last_top2"].tolist() == [True, True, False]


@with_arrays
def test_weighted_auc_and_fold_selection():
    import numpy as np

    from turingbench.origin.resume_gate import auc_counts, selected

    y = np.array([0, 1, 1, 0, 1, 0])
    p = np.array([0.4, 0.4, 0.5, 0.6, 0.55, 0.5])
    g = np.array([0, 0, 1, 1, 2, 2])
    w = np.array([2, 0, 3])
    pos = np.repeat(p[y == 1], w[g[y == 1]])
    neg = np.repeat(p[y == 0], w[g[y == 0]])
    assert w @ auc_counts(y, p, g) @ w == sum(float(a > b) + 0.5 * float(a == b) for a in pos for b in neg)
    assert np.flatnonzero(selected(np.ones(100), np.arange(100))).tolist() == list(range(10))
