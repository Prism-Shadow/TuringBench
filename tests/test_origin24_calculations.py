"""Method arithmetics, positions, absent signals and separation from scoring inputs."""

from __future__ import annotations

import json

import pytest

from turingbench.origin import (
    brief,
    catalog,
    classify,
    event_trace,
    measurement,
    media_trace,
    program_trace,
)


def test_extended_dictionary_is_complete_and_portable():
    index = measurement.dictionary()
    assert len(index) == 12 and len(event_trace.RULES) == 92
    assert set(index) == catalog.ACTIONS | {"speech", "python", "storyboard", "finished-video"}
    assert len(program_trace.METHODS) == 25
    assert len(media_trace.MOTION) == 30 and len(media_trace.SOUND) == 27
    for d, v in index.items():
        assert v["note"] and all(v["methods"][k] for k in catalog.schema(d)["columns"])
    assert len({k for v in index.values() for k in v["methods"]}) == 174


def verify_observation(item):
    d, x, _, _ = item
    assert isinstance(x, measurement.Observed)
    assert set(x) == set(x.terms) == set(catalog.schema(d)["columns"])
    assert all(v["details"] and v["qualification"] for v in x.terms.values())
    ref = classify.Detector("reference")
    decorated = brief.attach(ref.predict(item))
    direct = ref.predict((d, dict(x), [], None))
    for key in ("decision", "probability", "flags", "label_margin"):
        assert decorated[key] == direct[key]
    reasons = [v for row in decorated["evidence"].values() for v in row]
    assert all(v["computation"]["value"] == v["value"] for v in reasons)
    if reasons:
        assert any(e["computation"]["calculation"] in decorated["brief"]["text"] for e in reasons)
    k = next(iter(x))
    r = dict(domain=d, engine="counts", evidence={"model": {"key": k, "value": x[k]}})
    measurement.attach(r, x)
    assert r["evidence"]["model"]["computation"] == x.terms[k]
    with pytest.raises(ValueError, match="domain"):
        measurement.attach(dict(r, domain="other"), x)
    r["evidence"]["model"]["value"] += 5
    with pytest.raises(ValueError, match="value"):
        measurement.attach(r, x)
    return decorated


@pytest.mark.parametrize("d", sorted(catalog.ACTIONS))
def test_events_are_reconstructed_from_examples(d):
    pytest.importorskip("numpy")
    obs = classify.file_observation(catalog.RELEASE / "examples" / (d + ".json"))
    assert obs[0] == d
    verify_observation(obs)


def test_nontrivial_positions_and_denominators():
    pytest.importorskip("numpy")
    from turingbench.origin.actions import features

    for d, obj in [
        ("desktop-workflow", dict(apps=["PrivateApp", 2, 2, "PrivateApp", 4, 7, 8])),
        ("interaction-pace", dict(ms=[0, 0, 0, 5, 50, 1000, 2, 17, 20], kind=[0] * 9)),
        ("interaction-pace", dict(ms=[0] * 8, kind=[1] * 8)),
        (
            "game-cooperation",
            dict(events=[["R", "R", 1, 0, 0], ["R", "R", 1, 1, 1], ["W", "I", 1, 0, 0], ["L", "I", 0, 0, 0]]),
        ),
        ("browser-exploration", dict(initial=3, hops=[[0, 0, 0, 0, 0]])),
        ("game-exploration", dict(points=[[0, 0], [1, 1], [0, 0], [5, 10], [5, 10]])),
        ("proactive-speaking", dict(actions=[1, 0, 1, 1, 0], state=[[1, 0, 0, 2, 2, 6, 1, 20, 1]] * 5)),
        ("error-recovery", dict(ops="x+----x+")),
        ("error-recovery", dict(ops="xxx")),
    ]:
        actual = features(obj, d)
        report = event_trace.capture(actual, d, obj)
        assert all(t["value"] == actual[k] for k, t in report.terms.items())
        assert "PrivateApp" not in json.dumps(report.terms)
        with pytest.raises(ValueError, match="mismatch"):
            event_trace.capture(dict(actual, n_events=1e6), d, obj)
        if "ops" in obj and obj["ops"].endswith("+"):
            assert report["fix_delay"] == 5 and report["backtrack"] == 1
            assert report["wrong_after"] == report["pending"] == 1
        if "events" in obj:
            assert report["repeat_block"] == round(1 / 3, 7)
            assert "第 2 个" in report.terms["repeat_block"]["details"]


@pytest.mark.parametrize("valid", [True, False])
def test_static_tree_never_evaluates_input_or_echoes_names(valid):
    code = 'def Fezzix(x: int):\n    "omit this"\n    if x:\n        return Fezzix(x-1)\n    raise RuntimeError("dont eval")'
    if not valid:
        code += "["
    obs = classify.text_observation(code, "python")
    report = verify_observation(obs)
    assert report["domain"] == "python" and "Fezzix" not in json.dumps(report)
    if valid:
        assert obs[1]["n_recur"] == 1 and obs[1]["n_guard"] == 1
        assert "第 4 行" in obs[1].terms["n_recur"]["details"]
    else:
        assert set(obs[1].values()) == {0} and "未建立" in obs[1].terms["n_call"]["details"]


@pytest.mark.parametrize("board,with_audio", [(True, False), (False, True), (False, False)])
def test_cuts_and_absent_soundtrack(board, with_audio):
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from turingbench.origin import motion

    rng = np.random.default_rng(719)
    segments = []
    for j in range(7):
        s = dict(
            start=4 * j,
            end=4 * j + (4 if j % 3 else 2),
            panel=rng.random(144).tolist(),
            color=(rng.random(64) / 64).tolist(),
            detail=float(rng.random()),
            center=rng.random(2).tolist(),
            head=rng.random(144).tolist(),
            tail=rng.random(144).tolist(),
            motion=float(rng.random()),
            db_in=-15 if with_audio else None,
            db_out=-33 if with_audio else None,
        )
        segments.append(s)
    x = motion.features(segments, board, trace=True)
    assert motion.features(segments, board) == x
    verify_observation((x.domain, x, [], None))
    if not board:
        assert x["loud_jump"] == int(with_audio)
        if not with_audio:
            assert "没有可分析" in x.terms["audio_step"]["details"]


def test_sound_silence_and_frequency_arithmetic():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import speech

    for y in [
        np.r_[np.zeros(4000), 0.3 * np.sin(2 * np.pi * 440 * np.arange(8000) / speech.RATE), np.zeros(5000)],
        np.r_[1, np.zeros(7999)],
    ]:
        y = y.astype("float32")
        x = speech.features(y, trace=True)
        assert speech.features(y) == x
        assert x["silent"] > 0 and x["silent_runs"] > 0
        assert "257" in x.terms["spectral_high"]["details"]
        verify_observation(("speech", x, [], None))


def test_public_dictionary_contains_every_field_once_per_modality():
    from turingbench.origin import glossary, writing

    assert set(glossary.TEXT) == set(writing.TEXT_NAMES)
    expected = glossary.render()
    assert glossary.FILE.read_text(encoding="utf-8") == expected
    assert len([s for s in expected.splitlines() if s.startswith("| `")]) == 289
