"""Unmodified training partition only, matched length and equal system weighting."""

import io
import json

import pytest

from turingbench.origin import genres as g
from turingbench.origin import genres_build as build
from turingbench.origin import genres_cache as src
from turingbench.origin import genres_history as history


def test_window_after_cleanup():
    source = " ".join("Word" + str(i) + " here too" for i in range(40))
    a, n = g.window(source, "books")
    b, m = g.window(source, "recipes")
    assert n == m == 160
    assert a.startswith("Word0") and a.endswith("Word19 here too")
    assert b.startswith("Word20") and b.endswith("Word39 here too")
    assert g.features(a)[g.COLS.index("units")] == 80
    with pytest.raises(ValueError, match="short"):
        g.window("Test " * 79, "news")
    with pytest.raises(ValueError, match="language"):
        g.window("123 " * 80, "news")
    with pytest.raises(ValueError, match="unstable"):
        g.window("Word İ " + "hello " * 79, "news")
    assert history.movie("A<br />&amp;story.") == history.movie("A story")


def test_stream_handles_unicode_across_buffers_and_never_reads_duplicate_json_members():
    large = [dict(k=("标点'\"" * 100000)), dict(q=2), {"w": list(range(25))}]
    assert list(history.records(io.BytesIO(json.dumps(large, ensure_ascii=False).encode()))) == large
    for bad in (b"[{},", b"[{},]", b"[{}{}]", b"[]extra", b"[42]"):
        with pytest.raises(ValueError):
            list(history.records(io.BytesIO(bad)))


def test_shingle_and_exact_copies_cannot_pass_twice():
    seen = build.HumanIndex()
    words = " ".join(f"version{i}" for i in range(40))
    assert seen.accept("First", words) is None
    assert seen.accept("First!", words + "extra") == "same_title"
    assert seen.accept("Next", words.upper()) == "same_text"
    assert seen.accept("Other", words + " plus one more word") == "similar"
    assert seen.accept("Other", "a different set of data for the new text") is None
    cols = [None] * len(g.CONFIGS)
    cols[-1] = 1
    assert build.primary("aa", cols) is None
    cols[4] = 1
    assert build.primary("aa", cols) == 4


def test_identical_precedence_even_at_removal_and_numeric_literals():
    values = [dict(id="x", title="Master", generation="earlier " * 80)]
    db = {"x": [dict(group="g", year=2011, archive="t1"), dict(group="g", year=2014, archive="t2")]}
    retained, report = build.select_human("news", values, db)
    assert retained["x"]["year"] == 2011 and report["kept"] == 1
    db["x"][0]["group"] = "other"
    assert build.select_human("news", values, db)[1] == {"ambiguous_group": 1, "kept": 0}
    assert build.select_human("reviews", values, {})[1] == {"not_linked": 1, "kept": 0}


def test_models_dont_gain_weight_by_having_more_settings():
    np = pytest.importorskip("numpy")
    from turingbench.origin import genres_study as study

    assert len(src.GENRES) == len(g.LABELS) == 6
    assert len(g.CONFIGS) == len(set(g.CONFIGS)) == 34
    v = np.zeros((3, 34, 3))
    h = np.zeros((3, 3))
    for j, (name, method, penalty) in enumerate(g.CONFIGS):
        v[:, j, 0] = 0.1 * (method == "sampling") + 0.25 * (penalty == "yes")
        v[:, j, 1] = name in g.REFERENCE
    c = study.complete_effects(h, v)
    assert c["macro"][0, 1] == pytest.approx(6 / 11)
    assert c["contrasts"][0, 3:] == pytest.approx([0.1, 0.25])
    assert np.allclose(c["interaction"], 0)
    v[0, 2, 1] = np.nan
    with pytest.raises(ValueError):
        study.complete_effects(h, v)
    assert study.estimate(["group"] * 40, [1] * 40, True)["se"] is None
    obs = study.estimate(np.arange(30), np.arange(30), True)
    assert obs["se"] == pytest.approx(np.std(np.arange(30), ddof=1) / np.sqrt(30))


def test_cap_before_system_means_and_unchanged_questions_with_two_modes():
    np = pytest.importorskip("numpy")
    from turingbench.origin import genres_study as st

    h = np.zeros((3, 3))
    h[0, 0] = 0.05
    v = np.zeros((3, 34, 3))
    v[0, g.CONFIGS.index((st.CHAT[0], "sampling", "no")), 0] = 1.0
    v[1, g.CONFIGS.index((st.CHAT[1], "greedy", "no")), 0] = np.nan
    v[2, g.CONFIGS.index(("gpt2", "sampling", "no")), 0] = np.nan
    z = st.probe(np.arange(3), h, v, st.CHAT, True)
    assert z["n"] == 2
    p = z["sampling"]["average"]
    assert p["difference"]["higher"] == 1 and p["capped"]["lower"] == 1
    assert p["capped"]["same"] == 1 and p["capped"]["mean"] == pytest.approx((0.1 / 6 - 0.05) / 2)
    with pytest.raises(ValueError, match="unreadable"):
        st.probe(np.arange(3), h, v, st.CHAT, True, match=np.array([1]))


def test_public_six_genres_are_counted_once():
    from turingbench.origin.catalog import load_json

    result = load_json(g.OUT / "comparisons.json")
    assert result["comparisons"] == 30
    data = [load_json(g.index(d)) for d in g.LABELS]
    assert sum(sum(r["counts"].values()) for r in data) == 7417
    assert sum(sum(r["available"]) for r in data) == 222017
    assert sum(sum(r["complete"].values()) for r in data) == 438
    for m in data:
        z = result["genres"][m["domain"]]
        assert z["n"] == sum(m["counts"].values())
        assert m["counts"] == m["paired"]
        assert z["fixed"]["complete_all"]["n"] == z["fixed"]["complete_chat"]["n"] == z["complete"]["n"]
        for p in z["settings"]:
            j = m["configurations"].index([p["system"], p["method"], p["penalty"]])
            assert p["n"] + sum(m["exclusions"][j].values()) == z["n"]
