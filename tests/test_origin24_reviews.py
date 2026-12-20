"""Tests for the supplementary decisions. All constructed fixtures stay out of the study."""

from __future__ import annotations

from copy import deepcopy

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("PIL")
pytest.importorskip("cv2")

from turingbench.origin import (
    application,
    conference_design,
    conference_eval,
    numeric_cards,
    photo_guard,
    photo_guard_eval,
    review_metrics,
    short_study,
    short_text,
    text_transfer,
)
from turingbench.origin import photo_views as views
from turingbench.origin.evidence import calibrated


def test_supplementary_versions_respect_token_boundaries():
    text = "一个故事。 " + " ".join(f"piece {i}" for i in range(110))
    assert tuple(short_text.versions(text)) == short_text.VIEWS
    assert short_text.describe(short_text.versions(text)["first12"])[0] == 12
    assert short_text.describe(short_text.middle(text))[0] == 48
    assert short_text.describe("雨落在窗外。") == [5, 0, 0]
    assert short_text.describe("five plain words sit here") == [5, 1, 1]
    assert short_text.middle("同一句话。") == "同一句话。"
    assert short_text.positions([6, 1, 0]) == [1, 0, 0, 1, 0]
    assert short_text.positions([48, 0, 0]) == [0, 1, 0, 0, 0]
    assert short_text.positions([2048, 0, 0]) == [0, 0, 1, 0, 0]


def test_length_mapping_group_isolation_and_monotonicity():
    cases = [dict(case=str(i), group=str(i // 2), split="cal") for i in range(180)]
    scores = {
        (r["case"], j): {
            key: dict(margin=(-1 if j == 0 else 1) + i / 10.0, desc=[12 + 18 * i, i % 2, 0])
            for i, key in enumerate(short_text.VIEWS)
        }
        for r in cases
        for j in (0, 1)
    }
    profile = short_study.build("fiction", cases, scores)
    assert profile["samples"]["curve"] == profile["samples"]["tail"] == dict(groups=45, pairs=90)
    assert profile["split"] == short_text.division([r["group"] for r in reversed(cases)])
    for length in (10, 30, 48, 93, 192, 540):
        cal = short_text.mapping(profile, [length, 1, 0])
        assert calibrated(-1, cal) < calibrated(0, cal) < calibrated(1, cal)
    for r in cases:
        if profile["split"][r["group"]] == "tail":
            scores[r["case"], 0]["middle48"]["margin"] = 9.0
    changed = short_study.build("fiction", cases, scores)
    assert changed["curve"] == profile["curve"]
    assert changed["high"] > profile["high"]
    with pytest.raises(ValueError):
        short_study.build("fiction", [*cases, dict(case="0", group="0", split="test")], scores)


def test_clustered_abstention_rates_and_multiple_opportunities():
    groups = ["a", "a", "b", "b", "b", "b"]
    y = [0, 1, 0, 1, 0, 1]
    first = ["human", "human", "model", "uncertain", "human", "model"]
    second = ["model", "uncertain", "human", "model", "human", "model"]
    stats, dist = review_metrics.decisions(y, first, groups, 64)
    assert stats["issued_fpr"] == stats["issued_tpr"] == 1 / 3
    assert stats["selective_error"] == 2 / 5 and stats["coverage"] == 5 / 6
    assert len(dist["issued_fpr"]) == 64
    multi, _ = review_metrics.multiple(y, groups, [first, second], 64)
    assert multi["ever_fpr"] == multi["ever_tpr"] == 2 / 3
    assert multi["opposite"] == 2 / 6
    delta, _ = review_metrics.compare(y, second, first, groups, 64)
    assert delta["issued_fpr"] == 0 and delta["issued_tpr"] == 1 / 3
    single, _ = review_metrics.decisions([1, 1], ["model", "uncertain"], ["a", "b"], 24)
    assert single["issued_fpr"] is None and single["issued_interval"]["issued_fpr"] is None


def test_photograph_review_requires_strict_consensus_and_respects_prior():
    config = dict(slope=1, offset=0, high=0.85, low=0.05)
    cals = {k: config for k in photo_guard.METHODS}
    assert photo_guard.outcomes(0.85, 0.85, config) == "uncertain"
    assert photo_guard.outcomes(0.13, 0.13, config) == "uncertain"
    probs = photo_guard.ratios(dict(dino=np.array([5.0, 4.0, 5.0]), clip=np.array([5.0, 4.0, 5.0])))
    assert photo_guard.result(cals, probs)["decision"] == "model"
    assert photo_guard.result(cals, probs, prior=0.001)["decision"] == "uncertain"
    probs["ensemble"][1] = -5
    assert photo_guard.result(cals, probs)["decision"] == "uncertain"
    assert photo_guard.unanimous(["model", "human"]) == "uncertain"
    with pytest.raises(ValueError):
        photo_guard.linear(dict(weights=[0.0], intercept=0.0), np.array([[np.nan]]))


def test_photo_online_transforms_agree_with_archive():
    rgb = np.random.default_rng(21).integers(256, size=(112, 160, 3), dtype=np.uint8)
    expanded = views.held(rgb, True)
    assert set(views.CHANGES) <= set(expanded)
    for source in views.STRESS:
        local = views.current(expanded[source])
        for k, j in zip(photo_guard_eval.online_keys(source), photo_guard.ONLINE, strict=True):
            assert np.array_equal(expanded[k], local[j])
    with pytest.raises(ValueError):
        photo_guard_eval.online_keys("arbitrary")
    original = dict(flags=[], limits=[], decision="model", probability=0.996, test={})
    metrics = dict(coverage=0.2, issued_fpr=0.01, issued_tpr=0.1)
    for result in ("human", "model", "uncertain"):
        history_views = [dict(transform=k, balanced_probability=0.90) for k in photo_guard.ONLINE]
        out = application.combine(original, dict(decision=result, note="test", views=history_views), metrics)
        extra = out["archive_check"]
        assert extra["score"] == 0.90 and extra["decision"] == "uncertain"
        assert len(extra["by_source"]) == 3 and extra["note"] in out["limits"]
        assert out["decision"] == ("model" if result == "model" else "uncertain")
        assert out["probability"] == original["probability"]
        history = out["photo_history"]
        checks = history["external"]
        assert sum(d["n"] for d in checks) == 10352
        assert [(d["twice"], d["stricter"]) for d in checks] == [(57, 1), (390, 52), (216, 1)]
        assert checks[1]["uncertain"] == 823
        assert all(x in history["note"] for x in ["44.52%", "1,941", "634"])
        assert history["source"] == "DIV2K" and history["note"] in out["limits"]
        assert [m["errors"] for m in history["measurements"]] == [21, 154, 183]
        assert all(m["errors"] / m["n"] == pytest.approx(m["issued_fpr"]) for m in history["measurements"])
    missing = application.combine(original, None)
    assert missing["decision"] == "uncertain"
    assert not original["flags"] and not original["test"] and not original["limits"]


def test_archive_rank_counts_ties_preserves_ambiguous_and_keeps_an_image_together():
    from turingbench.origin.photo_ranks import conservative, rates, tails

    assert tails({"a": [0.1, 0.2, 0.2, 0.3]}, 0.2) == {"a": 0.8}
    assert tails({"a": [0.1, 0.2, 0.2, 0.3]}, 0.31) == {"a": 0.2}
    assert conservative("uncertain", 0.01, 0.05) == "uncertain"
    assert conservative("human", 0.45, 0.05) == "human"
    assert conservative("model", 0.05, 0.05) == "model"
    assert conservative("model", 0.05001, 0.05) == "uncertain"
    groups = ["a", "b", "a"]
    rows = [
        dict(group=k, history={"native": ("human", 0.5), "half": ("model", rank), "twice": ("model", 0.5)})
        for k, rank in zip(groups, [0.1, 0.01, 0.1], strict=True)
    ]
    stats = rates(rows, 40)
    assert stats["n"] == 3 and stats["groups"] == 2
    after = stats["by_rule"]["rank5"]["any"]
    assert after["model"]["total"] == 1 and after["model_delta"]["total"] == -2
    assert after["model"]["group_equal"] == 0.5
    assert stats["by_rule"]["rank5"]["native"]["uncertain"]["total"] == 0


def test_no_paired_metrics_for_unpaired_collections():
    rows = []
    for i in range(5):
        record = dict(case=str(i), group=str(i), role="human", split="div2k", system="real")
        record["scores"] = {
            k: {m: (0.1, 0.85, "human") for m in ("lora", "ensemble", "review", "joint")}
            for k in views.STRESS
        }
        rows.append(record)
    groups = list(photo_guard_eval.populations("historical", rows))
    assert len(groups) == 1
    result = photo_guard_eval.audit_population(groups[0][1], 16)
    assert all("auc" not in item and item["issued_tpr"] is None for item in result["by_history"])
    with pytest.raises(ValueError):
        list(photo_guard_eval.populations("synthbuster", rows))


def test_numeric_card_measure_treats_missing_and_conflicting_answers_separately():
    assert text_transfer.includes("评分为４.５０分。", 4.5, "评分")
    assert not text_transfer.includes("门票价格为150元。", 50, "门票")
    assert text_transfer.includes("这里是免费开放的", 0, "门票")
    assert not text_transfer.includes("含免费早餐", 0, "评分")

    def response(old, new):
        return dict(old=old, new=new, number_count=int(old) + int(new), present=True)

    dual = dict(native=response(True, False), changed=response(True, True), absent=response(False, False))
    extra = numeric_cards.outcomes(dual)
    assert extra["followed_both"] and not extra["followed_only"]
    assert not extra["old_if_absent"]
    assert text_transfer.variant("x", "changed") != text_transfer.variant("x", "absent")
    base = dict(领域="餐馆", 名称="A", 评分=4.5, 电话="private", 地址="address")
    masked = text_transfer.card(base, "评分", None)
    assert not any(v in masked for v in ("private", "address", "4.5"))


def test_conference_diagrams_never_reveal_free_positions():
    specimen = dict(
        case="q",
        domain="poster",
        aspect=1.4,
        font=[0.08, 0.06, 0.03],
        moving=[[0, 0, 0.2, 0.1], [0.5, 0.5, 0.3, 0.1], [0.7, 0.8, 0.2, 0.1]],
        fixed=[[0.1, 0.2, 0.3, 0.1], [0.5, 0.4, 0.3, 0.1]],
        figures=[],
    )
    moved = deepcopy(specimen)
    for v in moved["moving"]:
        v[:2] = [0.3, 0.3]
    for mode in (0, 1):
        a, prompt_a = conference_design.sheet(specimen, mode)
        b, prompt_b = conference_design.sheet(moved, mode)
        assert a.tobytes() == b.tobytes() and prompt_a == prompt_b
    a = np.asarray(specimen["moving"])
    b = np.asarray(specimen["fixed"])
    result = conference_eval.evaluate(a, b, np.zeros((0, 4)), a[None, :, :2])
    assert result["text_overlap"][0] == pytest.approx(0)
    assert result["position_mae"][0] == 0
    overlap = conference_eval.evaluate(a, b, np.zeros((0, 4)), np.zeros((1, 3, 2)))
    assert overlap["text_overlap"][0] > 0 and overlap["figure_overlap"][0] == 0
    assert np.all(conference_eval.greedy(a[:, 2:], b) <= conference_design.GRID)


def test_visual_grammar_ties_follow_the_emitted_token_id():
    torch = pytest.importorskip("torch")
    from turingbench.origin.vision_generate import Grammar

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            ids = {"B": 33, "C": 34, "D": 35, "E": 36, " B": 425, " C": 356, " D": 422, " E": 468, "\n": 79}
            return [ids[text]]

    g = Grammar(Tokenizer(), "storyboard", 4)
    tokens = []
    for j in range(g.steps):
        scores = torch.zeros((2, 640), dtype=torch.bfloat16)
        if j == 0:
            scores[0, 36] = 2
            scores[1, 33] = 2
        next_token = g(None, scores).argmax(dim=-1)
        tokens.append(next_token)
    tail = torch.stack(tokens, dim=1)
    records = list(g.result(tail))
    assert [r["code"] for r in records] == ["ECDB", "BCDE"]
    assert all(sorted(item["code"]) == list("BCDE") for item in records)


def test_group_resampling_skips_sparse_score_bands():
    from turingbench.origin import bands

    rows = [(i, int(i >= 10), 0.91, i in (1, 2)) for i in range(20)]
    statistic = bands.summarize(rows, ("fixture", 9), draws=200)
    assert statistic == bands.summarize(rows[::-1], ("fixture", 9), draws=200)
    assert statistic["interval"][0] < statistic["rate"] < statistic["interval"][1]
    assert bands.summarize(rows[:-1], ("fixture", 9), draws=200)["interval"] is None
    assert bands.summarize(rows + rows[:1] * 100, ("fixture", 9), draws=200)["interval"] is None
    with pytest.raises(ValueError):
        bands.summarize(rows, ("fixture", 8), draws=50)


def test_refit_gap_accepts_only_insignificant_roundoff():
    example = {
        "curve": {"coefficient": [0.2] * 8, "location": 14.0, "scale": 4.0},
        "low": 0.05,
        "high": 0.95,
        "version": "v",
    }
    shifted = deepcopy(example)
    shifted["curve"]["coefficient"][3] += 0.5e-10
    assert short_study.refit_gap(example, shifted)["max_curve"] < 1e-10
    for edit in ({"high": 0.951}, {"low": float("nan")}, {"version": "other"}):
        with pytest.raises(ValueError):
            short_study.refit_gap(example, {**shifted, **edit})


def test_uncompressed_signal_comparison_and_common_history():
    from turingbench.origin import voice_inputs as vi

    rng = np.random.default_rng(194)
    x = rng.uniform(-0.14, 0.8, 12_000).astype(np.float32)
    a = vi.standardized(x, len(x) - 100)
    b = vi.standardized(x * 2, len(x) - 100)
    assert np.array_equal(a, b) and np.max(abs(a)) < 0.96
    assert np.equal(a * 32768, np.rint(a * 32768)).all()
    with pytest.raises(ValueError):
        vi.standardized(np.zeros(9900), 9900)
    with pytest.raises(ValueError):
        vi.standardized(x, 30_000)
    env = rng.normal(size=128)
    bands = rng.normal(size=(128, 16))
    first = (env, bands)
    shifted = (np.roll(env, 10), np.roll(bands, 10, axis=0))
    assert vi.aligned(first, first) == [0, 1, 0]
    assert vi.aligned(first, shifted) == [-10, 1, 0]
    assert vi.aligned(shifted, first) == [10, 1, 0]


def test_unmatched_or_corrupt_audio_is_rejected():
    from io import BytesIO
    from zipfile import ZIP_DEFLATED, ZipFile

    from turingbench.origin import voice_archive as ar
    from turingbench.origin import voice_inputs

    f = BytesIO()
    with ZipFile(f, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("gt/part.wav", b"fixture audio")
    with ZipFile(f) as z:
        meta = z.infolist()[0]
    assert ar.fetch(f, 0, meta) == b"fixture audio"
    meta.CRC ^= 1
    with pytest.raises(ValueError):
        ar.fetch(f, 0, meta)
    with pytest.raises(ValueError):
        voice_inputs.measure({"gt": np.zeros(1000)})


def test_held_voice_scoring_preserves_matched_reference():
    from turingbench.origin import voice_archive as archive
    from turingbench.origin import voice_inputs as vi
    from turingbench.origin import voice_study
    from turingbench.origin.catalog import matrix

    # Small in-memory fixtures for checking dimensions. Not saved as observations.
    rows = matrix("speech", ["test"])[:4]
    fixture = [
        dict(
            case=r["case"],
            group=str(k),
            x={v: {s: r["x"][int(s != "gt")] for s in archive.SYSTEMS} for v in vi.HISTORIES},
        )
        for k, r in enumerate(rows)
    ]
    score, change = voice_study.score(fixture, "reference", 40)
    assert len(score) == len(archive.MODELS) * len(vi.HISTORIES)
    assert {r["n"] for r in score} == {8}
    assert {r["changed"] for r in change} == {0}


def test_template_tracking_compares_geometry_regardless_of_layer_order():
    from io import BytesIO

    from turingbench.origin import template_history as templates

    rects = np.array([[0.8, 0.3, 0.12, 0.11], [0.13, 0.1, 0.09, 0.3]])
    tmpl = dict(case="sample", domain="poster", shape=(10, 10), new_count=2, boxes=rects)
    assert templates.align(tmpl, None, None)["status"] == "missing_id"
    assert templates.align(tmpl, (20, 10), rects)["status"] == "different_canvas"
    assert templates.align(tmpl, (10, 10), rects[:1])["status"] == "different_count"
    result = templates.align(tmpl, (10, 10), rects[::-1] + 0.02)
    assert result["worst"] == pytest.approx(0.02)
    with pytest.raises(ValueError):
        list(templates.record_bytes(BytesIO(b"bad header")))
    with pytest.raises(ValueError):
        list(templates.record_bytes(BytesIO(b"\xff" * 12)))
