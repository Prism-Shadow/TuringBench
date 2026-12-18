"""Historical webpage viewing data, site disjointness, and assignment controls."""

from collections import Counter

import pytest

from turingbench.origin.catalog import RESULTS, load_json, sha256
from turingbench.origin.common import RELEASE, read

PATH = RESULTS / "gaze"


def test_screen_sources_have_no_individual_paths():
    raw = [r for r in read(RELEASE / "sources/files.jsonl.gz") if r["study"] == "webpage-gaze"]
    assert len(raw) == 1 and raw[0]["asof"] == "2014"
    baseline = load_json(PATH / "baseline.json")
    assert baseline["sources"]["archive"] == raw[0]["sha256"]
    screens = PATH / "screens.jsonl.gz"
    assert baseline["sources"]["screens"] == sha256(screens)
    rows = list(read(screens))
    assert len(rows) == 149 and sum(q["fixations"] for q in rows) == 29215
    assert Counter(r["panel"] for r in rows) == {"mixed": 49, "text": 50, "pictorial": 50}
    assert len({r["group"] for r in rows}) == len({(r["group"], r["fold"]) for r in rows}) == 89
    for r in rows:
        assert set(r) == {
            "case",
            "rgb",
            "panel",
            "size",
            "measurements",
            "windows",
            "fixations",
            "group",
            "fold",
        }
        assert set(r["windows"]) == {"early", "next"}
        for window in r["windows"].values():
            assert set(window) == {"other_hit", "grid"}
            assert len(window["grid"]) == 15 and sum(window["grid"]) == 33
            assert 0 <= window["other_hit"] <= 1
    summary = baseline["panels"]["all"]["estimates"]
    assert summary["uniform"]["average"]["hit"][0] == pytest.approx(1 / 15)
    assert summary["design"]["average"]["hit"][0] == pytest.approx(0.250966, abs=1e-5)
    assert baseline["panels"]["native"]["pages"] == 87
    assert sum(baseline["panels"]["all"]["observed"]["next"]) == pytest.approx(1)
    assert summary["position"]["average"]["over_position"] == [0, 0, 0]


def require_numeric():
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    pytest.importorskip("scipy")
    return np


def test_ordinal_hit_uses_other_viewers_and_splits_ties():
    np = require_numeric()
    from turingbench.origin import gaze_archive as ga

    assert ga.grid_id([1, 272, 272.1, 680, 1360], [1, 256, 257, 384, 768]).tolist() == [0, 0, 6, 7, 14]
    with pytest.raises(ValueError):
        ga.grid_id([0], [0])
    people = np.zeros((11, 3), dtype=int)
    people[:5] = 1
    r = ga.viewers(people)
    # Leaving a 0 out produces a 5:5 tie. Leaving a 1 out always favors 0.
    assert r["other_hit"] == pytest.approx(3 / 11)
    assert r["grid"][:2] == [18, 15]
    with pytest.raises(ValueError):
        ga.viewers(people[:-1])
    assert ga.family("bbc_sport.png") == ga.family("bbc_home.png")
    assert ga.family("Google-a.png") == ga.family("youtube.png")


def test_shuffled_forecasts_omit_same_site_and_keep_content_panel():
    np = require_numeric()
    from turingbench.origin import gaze_archive as ga
    from turingbench.origin import gaze_study as gs

    rows = ga.checked()
    gs.truth(rows)
    weights = gs.replacement(rows, True)
    assert np.allclose(weights.sum(axis=1), 1)
    for i, j in zip(*np.where(weights > 0), strict=True):
        assert rows[i]["panel"] == rows[j]["panel"]
        assert rows[i]["fold"] == rows[j]["fold"]
        assert rows[i]["group"] != rows[j]["group"]
    with pytest.raises(ValueError):
        gs.replacement(rows[:1])


def test_site_held_out_means_label_changes_cannot_affect_that_folds_predictions():
    np = require_numeric()
    from threadpoolctl import threadpool_limits

    from turingbench.origin import gaze_archive as ga
    from turingbench.origin import gaze_study as gs

    rows = ga.checked()
    y = gs.truth(rows)
    test = np.array([r["fold"] == 1 for r in rows])
    other = y.copy()
    other[test] = np.roll(y[test], shift=1, axis=-1)
    with threadpool_limits(1):
        a = gs.crossfit(rows, y)
        b = gs.crossfit(rows, other)
    for name in ("position", "design"):
        assert np.allclose(a[name][test], b[name][test])
        assert not np.allclose(a[name][~test], b[name][~test])


def test_label_rotations_and_private_prompt_guard():
    np = require_numeric()
    from turingbench.origin import gaze_archive as ga
    from turingbench.origin import gaze_predict as gp

    for i in range(15):
        assert {s[i] for s in gp.ROTATIONS} == set(gp.LETTERS)
    peaks = [gp.cell_order([1] + [0] * 14, s) for s in gp.ROTATIONS]
    assert np.array_equal(np.asarray(peaks).sum(axis=0), np.ones(15))
    assert gp.prompt("early", gp.LETTERS) != gp.prompt("next", gp.LETTERS)
    q = ga.checked()[0]
    v = gp.key(q, "qvl", "early")
    q["windows"] = {}
    assert gp.key(q, "qvl", "early") == v
    record = dict(**v, rotations=[dict(p=p, format=True, mass=0.67) for p in peaks])
    gp.check(record, v)
    record["rotations"][1]["mass"] = float("nan")
    with pytest.raises(ValueError):
        gp.check(record, v)
