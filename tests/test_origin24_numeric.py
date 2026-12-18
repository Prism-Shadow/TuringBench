"""Additional checks with the origin extras. Generated fixtures are never historical samples."""

import io
import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from turingbench.origin import evidence, metrics, segments
from turingbench.origin.catalog import schema, vector
from turingbench.origin.classify import text_observation
from turingbench.origin.direct import verified_reasons
from turingbench.origin.local import observe


@pytest.mark.parametrize("mode", ["valid", "status", "offset", "excess"])
def test_lens_resumed_range_is_checked_before_append(tmp_path, monkeypatch, mode):
    import hashlib
    from unittest.mock import MagicMock

    requests = pytest.importorskip("requests")
    from turingbench.origin import fetch

    payload = b"ABCDEFGHI"
    info = dict(
        name="lens/example.zip",
        size=len(payload),
        url="https://example.org/example.zip",
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    partial = tmp_path / "lens" / "example.zip.part"
    partial.parent.mkdir()
    partial.write_bytes(payload[:2])
    calls = []

    def response(self, url, *, headers, **kwargs):
        assert headers["Accept-Encoding"] == "identity"
        left, right = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        calls.append((left, right))
        obj = MagicMock()
        obj.__enter__.return_value = obj
        obj.status_code = 200 if mode == "status" else 206
        obj.url = url
        obj.headers = {"Content-Range": f"bytes {left + (mode == 'offset')}-{right}/9"}
        data = payload[left : right + 1]
        if mode == "valid" and len(calls) == 1:
            data = data[:-1]
        if mode == "excess":
            data += b"?"
        obj.iter_content.return_value = [data[:1], data[1:]]
        return obj

    monkeypatch.setattr(requests.Session, "get", response)
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    if mode == "valid":
        fetch.acquire_parts(info, partial, block_size=3)
        assert calls == [(2, 4), (2, 4), (5, 7), (8, 8)]
        fetch.acquire(tmp_path, info)
        assert (tmp_path / info["name"]).read_bytes() == payload
        assert not partial.exists()
    else:
        with pytest.raises(ValueError):
            fetch.acquire_parts(info, partial, block_size=3)
        assert partial.read_bytes() == payload[:2]


def test_exact_overlap_skips_boundaries_and_never_learns_from_test_inputs():
    from turingbench.origin import overlap as o

    idx = o.Index()

    def q(t):
        return {"parts": [t]}

    idx.add({"parts": ["One two three, ", "four five six seven."]}, "human")
    idx.add(q("one two three four five six Eight"), "ai")
    a = idx.describe(q("ONE TWO three four five six seven"))
    b = idx.describe(q("Zero one two three four five six eight"))
    c = idx.describe(q("five six seven one two three"))
    assert a == {"units": 7, "exact": 1, "6": [1, 0, 1], "12": [0, 0, 0]}
    assert b["6"] == [0, 1, 1] and b["exact"] == 0 and len(idx.vocabulary) == 8
    assert idx.describe(q("Zero one two three four five six eight")) == b
    assert c["6"] == [0, 0, 0]
    assert o.phrase(a, 6) == -0.5 and o.phrase(b, 6) == 1 / 3
    assert o.measures([a, b, c], 6)["either"] == {"articles": 2, "positions": 4, "share": 4 / 6}
    x = idx.describe(q("甲乙丙丁戊己庚辛壬癸天地"))
    y = idx.describe(q("one two three four five six 7 8 9 10 11 12"))
    assert list(o.strata({"human": x, "ai": x})) == list(o.TAGS)
    assert list(o.strata({"human": x, "ai": y})) == ["common", "long", "new12"]
    assert list(o.strata({"human": x, "ai": a})) == ["common"]
    with pytest.raises(ValueError):
        o.phrase(a, 12)


def test_overlap_bootstrap_counts_whole_prompts():
    from turingbench.origin import overlap as o

    observations = {"human": {"review": (0.12, 0.8, "human")}, "ai": {"review": (0.95, 0.8, "model")}}
    cases = [
        dict(
            group=str(i),
            scores={"native": observations},
            hits={m: {"units": 12, "6": [1, 1, 0], "12": [0, 0, 0]} for m in observations},
        )
        for i in range(21)
    ]
    s = o.assess(cases, "ai", "long", 40)
    assert s["auc"] == 1 and s["coverage"] == 1 and s["issued_fpr"] == 0
    assert s["phrase6"]["auc"] == 0.5 and s["phrase12"]["interval"] == [0.5, 0.5]
    assert "interval" not in o.assess(cases[:15], "ai", "new12", 40)


def test_paired_cluster_auc_and_rates_agree_with_literal_replication():
    from turingbench.origin import generator_shift as shift
    from turingbench.origin import review_metrics

    h = [(0.2, 0.8, "human"), (0.8, 0.8, "uncertain"), (0.2, 0.8, "human"), (0.91, 0.8, "model")]
    m = [(0.8, 0.8, "uncertain"), (0.8, 0.8, "uncertain"), (0.5, 0.8, "human"), (0.93, 0.8, "model")]
    weights = np.asarray([[1, 1, 1, 1], [0, 2, 2, 3], [1, 0, 0, 0], [0, 1, 0, 0], [1, 3, 3, 0]])
    estimates = shift.estimates(h, m, weights)
    for row, w in zip(estimates, weights, strict=True):
        ids = np.repeat(np.arange(4), w)
        side = [q for j in ids for q in (h[j], m[j])]
        p, _, labels = zip(*side, strict=True)
        scores, _ = review_metrics.assess([0, 1] * len(ids), p, np.repeat(ids, 2), 0.8, labels, 0)
        assert np.allclose(row, [scores[k] for k in shift.METRICS])
    with pytest.raises(ValueError):
        shift.estimates(h, m, weights * 0)
    inputs = {
        (e, view, source): estimates.copy()
        for e in shift.METHODS
        for view in shift.VIEWS
        for source in shift.SOURCES
    }
    zero = shift.simultaneous(shift.contrasts(inputs))
    assert zero["valid"] == 0 and all(r["simultaneous"] is None for r in zero["comparisons"])
    inputs["review", "native", "glm9"][2, 0] -= 0.1
    family = shift.simultaneous(shift.contrasts(inputs))
    assert family["tests"] == 22 and family["valid"] == 1


def test_probe_paired_auc_and_forced_tokens():
    from turingbench.origin import cue_probe

    assert cue_probe.perturb("AXCB") == ("AXCB", "XXXX", "CBAX")
    assert cue_probe.perturb("XXXX") == ("XXXX",) * 3
    for invalid in ("RXXX", "X", "AAAAM"):
        with pytest.raises(ValueError):
            cue_probe.perturb(invalid)
    score = np.array([[1, 1], [2, -5], [-3, 1], [-9, 4]])
    w = np.array([[1, 1, 1, 1], [1, 3, 1, 2]])
    expected = []
    for row in w:
        pairs = np.repeat(score, row, axis=0)
        expected.append(metrics.roc(np.tile([0, 1], len(pairs)), pairs.ravel()))
    assert cue_probe.auc_weights(score, w) == pytest.approx(expected)


def test_luma_uses_native_plane():
    from turingbench.origin import tiny_luma

    image = pytest.importorskip("PIL.Image")

    def encode(size=(32, 32), fmt="JPEG"):
        blob = io.BytesIO()
        image.new("RGB", size, (123, 123, 123)).save(blob, fmt)
        return blob.getvalue()

    assert tiny_luma.plane(encode()) == bytes([123]) * 1024
    for bad in (encode((31, 31)), encode(fmt="PNG")):
        with pytest.raises((ValueError, OSError)):
            tiny_luma.plane(bad)


def test_threshold_ties_identical_in_cli_and_research():
    z = np.array([-0.83, 3.8, 2.1, 3.8, -1.0, 1.1] * 10)
    y = np.tile([0, 1], 30)
    c = metrics.calibrate(y, z)
    p = metrics.probability(c, z)
    assert p.tolist() == [evidence.calibrated(float(v), c) for v in z]
    th = metrics.thresholds(y, p)
    assert (p[y == 0] > th["high"]).sum() <= 1
    assert (p[y == 1] < th["low"]).sum() <= 1
    assert metrics.roc([1, 0], [1, 1]) == 0.5
    assert metrics.roc([1, 1], [1, 2]) is None
    assert metrics.calibrate(y, np.zeros_like(y))["slope"] == 0
    assert metrics.calibrate(y, -y)["slope"] == 0
    with pytest.raises(ValueError):
        metrics.calibrate([1, 1], [0.3, 0.5])


def test_shared_group_draws_and_calibration_refits():
    from turingbench.origin.reliability import Scores, event_upper, scaled_tail

    assert event_upper(0, 8) == pytest.approx(1 - 0.05 ** (1 / 8))
    assert event_upper(8, 8) == 1
    p = np.array([[0.3, 0.8], [0.4, 0.8], [0.7, 0.7], [0.6, 0.1]])
    truth = np.tile([0, 1], len(p))
    groups = ["x", "y", "y", "z"]
    item = Scores(
        ["a", "b", "b", "c"],
        np.array([0.9, 0.7, 0.3, 0.1]),
        groups,
        p,
        p > 0.7,
        (p > 0.7) | (p < 0.2),
        0.7,
        {},
    )
    assert item.weighted(np.ones((1, 4)))[0, 0] == pytest.approx(metrics.roc(truth, p.flatten()))
    w = np.array([[1.0, 4.0, 2.0]])
    direct = item.bootstrap(w, {"x": 0, "y": 1, "z": 2})
    assert direct[0, 0] == pytest.approx(
        metrics.roc(
            np.repeat(truth, [1, 1, 4, 4, 4, 4, 2, 2]), np.repeat(p.flatten(), [1, 1, 4, 4, 4, 4, 2, 2])
        )
    )
    assert direct[0, 5] == pytest.approx(5 / 11)
    res = scaled_tail(np.ones(3) * 0.7, p, groups, ["a", "b", "b"], 20, 1)
    assert res["0.01"]["interval"]["threshold"] == [0.7, 0.7]
    assert res["0.05"]["tpr"] == 0.5 and res["0.05"]["fpr"] == 0
    with pytest.raises(ValueError):
        scaled_tail(np.ones(3) * 0.7, p, groups, ["x", "b", "b"], 20, 1)


def test_bootstrap_equals_explicit_group_resampling():
    from turingbench.origin.common import uid

    labels = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    p = np.array([0.5, 0.5, 0.8, 0.4, 0.4, 0.5, 0.9, 0.7])
    groups = ["A", "A", "B", "B", "B", "B", "C", "C"]
    cutoff = {"high": 0.6}
    overall, distribution = metrics.grouped_metrics(labels, p, groups, cutoff, draws=37)
    names, index = np.unique(groups, return_inverse=True)
    assert overall["groups"] == 3
    draws = np.concatenate(list(metrics.weights(3, 37, uid(names.tolist()))))
    for i, w in enumerate(draws):
        actual = metrics.performance(np.repeat(labels, w[index]), np.repeat(p, w[index]), cutoff)
        for k, d in distribution.items():
            assert d[i] == pytest.approx(actual[k])


def test_visual_indices_are_permuted_back_and_geometry_is_bounded():
    from PIL import Image

    from turingbench.origin.vision_study import design_grid, order_scores
    from turingbench.origin.vision_tasks import arrange

    assert arrange("storyboard", "CBED", [1, 0, 3, 2]) == list(range(6))
    with pytest.raises(ValueError):
        arrange("storyboard", "CCED", [1, 0, 3, 2])
    assert order_scores([0, 4, 3, 2, 1, 5])["pair_order"] == 0
    code = arrange("poster", "4800", [1, 0])
    layers = [(Image.new("RGB", (40, 20)), (0, 0))] * 2
    assert design_grid(((100, 100), layers, [0, 1]), code) == [[0, 0], [30, 80]]


def test_real_contributions_are_compared_within_a_document():
    from turingbench.origin.coauthor_eval import bin_label, study

    rows = [
        dict(case=i, group=i, index=j, share=s, p=s**2)
        for i in range(4)
        for j, s in enumerate((0.05, 0.50, 0.125))
    ]
    # One writer has no high or low window, yet contributes to a fixed-effect slope.
    rows += [dict(case=5, group=5, index=j, share=s, p=s) for j, s in enumerate((0.1, 0.3))]
    result = study(rows, dict(high=0.90), "window", "trial")
    assert result["ordering"]["groups"] == 4
    assert result["within_slope"]["groups"] == 5
    assert result["delta"]["value"] == pytest.approx(0.2475)
    assert len({bin_label(x) for x in (0, 0.05, 0.249, 0.25, 0.5, 0.75, 1)}) == 7


def test_generator_transfer_reports_missing_unmatched_and_equal_separately(monkeypatch):
    from turingbench.origin import challenge_eval as study
    from turingbench.origin.challenge_pack import MODELS, SIDES, equal
    from turingbench.origin.writing import TOKEN

    task = dict(
        domain="fiction",
        human="An old story, just once.",
        ai="An even older tale.",
        variants=dict.fromkeys(MODELS, "This house changed hands, too."),
    )
    assert {len(TOKEN.findall(t)) for t in equal(task).values()} == {4}
    del task["variants"][MODELS[0]]
    assert not equal(task)
    rows = [
        dict(
            group=i,
            case=i,
            lang="en",
            split="test",
            audit={m: {"clipped": i == 3} for m in MODELS},
            x=dict.fromkeys(SIDES),
            equal=dict.fromkeys(SIDES),
        )
        for i in range(4)
    ]
    del rows[0]["x"][MODELS[0]]
    del rows[0]["equal"]
    lookup = {key: float(key[2] != "human") for key, _ in study.inputs(rows)}
    monkeypatch.setattr(study, "probabilities", lambda *args: ({"high": 0.75}, lookup))
    results = {(r["model"], r["kind"]): r for r in study.study("fiction", rows, "reference", 25)}
    assert results[MODELS[0], "x"]["pairs"] == 3
    assert results[MODELS[0], "uncapped"]["pairs"] == 2
    assert results[MODELS[1], "x"]["pairs"] == 4
    assert results[MODELS[1], "equal"]["pairs"] == 3
    assert results[MODELS[1], "common"]["delta_auc_hi"] == 0


def test_paired_units_and_family_adjustment():
    r = metrics.paired(["a", "a", "b"], [0, 1, 1], [1, 2, 0], "toy")
    assert r["diff"] == pytest.approx(1 / 3)
    assert r["group_mean"] == 0
    assert metrics.sign_pvalue(np.ones(5), 1) == 1 / 16
    assert metrics.sign_pvalue([0, 0], 1) == 1
    items = [{"p": 0.05}, {"p": 0.01}, {}, {"p": 0.02}, {"p": 0.02}]
    metrics.adjust_bh(items)
    assert items[0]["q"] == 0.05 and "q" not in items[2]
    assert [items[i]["q"] for i in [1, 3, 4]] == pytest.approx([0.08 / 3] * 3)


def test_direct_segments_are_true_counterfactual_checks():
    text = "他走出西门，遇到推车的小贩。两人望了望河水，谁都没有说话。" * 3
    parts = segments.partition(text)
    assert len(parts) == 6 and "".join(parts) == text
    problem = {"parts": parts, "clipped": False}
    assert segments.drop(problem, 3)["parts"][3] is None
    assert "D" not in segments.available(segments.drop(problem, 3), "")
    assert segments.available(problem, "X") == "X"
    assert segments.available(problem, "AX") == "BCDEFX"
    assert segments.available(problem, "AXXX") == "RM"
    assert segments.target([0.8, 0.75, 0.25, -0.3, -0.2, -0.01]) == "ABDE"
    cal = {"slope": 1, "offset": 0}
    reasons, items, audit = verified_reasons(problem, "ABDE", 1.0, [1.8, 0.5, 0, 0.5, 1.4, 0.98], cal, 0.5)
    assert audit["proposed"] == 4 and audit["confirmed"] == 2
    assert audit["selected_strongest"] == 2
    assert [r["fragment"] for r in reasons["for_model"]] == ["B", "C"]
    assert [r["fragment"] for r in reasons["against_model"]] == ["E", "A"]
    assert all(abs(v["effect"]) >= segments.MIN_CHANGE for v in sum(reasons.values(), []))
    assert not items[0]["confirmed"] and items[0]["probability_change"] < 0
    assert segments.support_flags(segments.checks("XXXX", 0.9, []), 0.99) == ["no_fragment"]
    assert segments.support_flags(segments.checks("XXXX", 0.9, [1.5, 0.9]), 0.95) == ["no_effect"]


def test_explicit_text_and_structured_events():
    for content, expected in [
        ("He walked toward the canal. The gates were locked.", "fiction"),
        ("def add(x, y):\n    return x+y\n", "python"),
        (json.dumps({"points": [[0, 1], [1, 1], [2, 1], [1, 1]]}), "game-exploration"),
        (
            json.dumps({"events": [["W", "R", 1, 0, 0], ["R", "R", 1, 0, 0], ["R", "D", 0, 0, 0]]}),
            "game-cooperation",
        ),
    ]:
        d, record, _, _ = text_observation(content, expected if expected == "fiction" else None)
        assert d == expected and vector(schema(d)["columns"], record)
    with pytest.raises(ValueError):
        text_observation(json.dumps({"points": [[1, 1]] * 4 + [[0, 15]]}))
    with pytest.raises(ValueError):
        text_observation(json.dumps({"events": [["x", "R", 0, 0, 0]] * 8}))
    from turingbench.origin.programs import features

    assert features("def f(a):\n    return a") == features("def f(a):\n    'doc'\n    return a # comment")
    assert features("invalid (")["syntax_ok"] == 0


def test_review_releases_inactive_merged_weights_when_switching_modalities():
    from turingbench.origin.application import Review

    review = Review("cpu", None)
    review.text.model = review.text.codec = loaded = object()
    review._select("text")
    assert review.text.model is loaded
    review._select("cross")
    assert review.text.model is None and review.text.codec is None
    review.cross.model = review.cross.codec = loaded
    review._select("photo")
    assert review.cross.model is review.cross.codec is None
    review.photo = loaded
    review._select("cross")
    assert review.photo is None
    review.cross.device = "cuda"
    review.photo = review.cross.model = review.cross.codec = loaded
    review._select("cross")
    assert review.photo is review.cross.model is loaded
    review._select("text")
    assert review.photo is review.cross.model is review.cross.codec is None


def test_downloaded_trajectory_examples_route_without_hidden_metadata():
    from turingbench.origin.catalog import RELEASE
    from turingbench.origin.classify import ACTIONS, Detector, file_observation

    files = {p.stem: p for p in (RELEASE / "examples").glob("*.json")}
    assert set(files) == set(ACTIONS) and len(files) == 8
    engine = Detector("reference")
    for domain, path in files.items():
        observation = file_observation(path)
        assert observation[0] == domain and observation[2:] == ([], None)
        assert file_observation(path, domain) == observation
        report = engine.predict(observation)
        assert report["domain"] == domain and 0 <= report["probability"] <= 1
        assert "for_model" in report["evidence"] and "against_model" in report["evidence"]
        wrong = "restraint" if domain != "restraint" else "error-recovery"
        with pytest.raises(ValueError, match="领域与事件格式不一致"):
            file_observation(path, wrong)
    events = json.loads(files["game-exploration"].read_text(encoding="utf8"))
    with pytest.raises(ValueError, match="唯一"):
        text_observation(json.dumps(dict(events, events=[])))
    with pytest.raises(ValueError, match="9 个值"):
        text_observation(json.dumps(dict(state=[[0] * 8], actions=[0])))


def test_image_and_panels_from_bytes():
    pytest.importorskip("cv2")
    pil = pytest.importorskip("PIL.Image")
    images = []
    for j in range(6):
        f = io.BytesIO()
        pil.fromarray(np.random.default_rng(j).integers(0, 255, (136, 192, 3), dtype=np.uint8)).save(f, "PNG")
        images.append(f.getvalue())
    for payload, kind, d in [
        (images[0], ".png", "poster"),
        (b"".join(len(v).to_bytes(4, "big") + v for v in images), "panels", "storyboard"),
    ]:
        actual, x, _, _ = observe(payload, kind, d)
        assert actual == d and vector(schema(actual)["columns"], x)
    with pytest.raises(ValueError):
        observe(images[0], ".png", "photo-32")


def test_audio_input_and_silent_rejection():
    sf = pytest.importorskip("soundfile")
    t = np.arange(32000) / 16000
    for stream in [
        0.2 * np.sin(2 * np.pi * 400 * t) + 0.005 * np.random.default_rng(7).normal(size=len(t)),
        np.zeros_like(t),
    ]:
        f = io.BytesIO()
        sf.write(f, stream, 16000, format="WAV")
        if stream.any():
            d, v, _, _ = observe(f.getvalue(), ".wav", None)
            assert d == "speech" and vector(schema(d)["columns"], v)
        else:
            with pytest.raises(ValueError):
                observe(f.getvalue(), ".wav", None)
