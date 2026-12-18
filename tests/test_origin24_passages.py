"""Properties of evidence-only aggregation, independent of the numerical model."""

import math

import pytest

from turingbench.origin import passages as p
from turingbench.origin.evidence import sigmoid
from turingbench.origin.passage_train import crops


def test_normalized_tokens_preserve_offsets_and_ignore_style():
    raw = "这BRAND是 A, Test. 45% <UNK>Can't ★brand?"
    tokens = p.units(raw)
    assert [raw[start:end] for start, end, _ in tokens] == ["这", "是", "A", "Test", "45", "Can't", "brand"]
    assert p.normalized(tokens) == "这是 a test 0 cant brand"
    assert p.normalized(p.units("这是a TEST 30 cant brand")) == p.normalized(tokens)
    assert p.units("🙂!?") == []
    assert p.normalized(p.units("z" * 300)) == "z" * 24
    with pytest.raises(ValueError):
        p.normalized([])


def test_coverage_of_long_and_boundary_cases():
    for n in [1, 48, 49, 95, 96, 97, 288, 767, 768, 769, 2037, 40000]:
        r = p.ranges(n)
        assert r[0][0] == 0 and r[-1][1] == n and len(r) <= 16
        assert all(1 <= b - a <= 48 for a, b in r)
        assert all(a[1] <= b[0] for a, b in zip(r, r[1:]))
        if n <= 768:
            assert sum(b - a for a, b in r) == n
        else:
            assert len(r) == 16
    assert p.windows([]) == []


def test_crops_treat_both_origins_symmetrically():
    a, b = p.units("原文" * 100), p.units("译文" * 32)
    normal = list(crops("key", [a, b], True))
    swapped = list(crops("key", [b, a], True))
    assert len(normal) == 2 and normal[0]["width"] == p.WIDTH
    for r, t in zip(normal, swapped, strict=True):
        assert r["texts"] == t["texts"][::-1] and r["starts"] == t["starts"][::-1]
        assert all(len(text) == r["width"] for text in r["texts"])
    assert list(crops("key", [a, b], False)) == normal[:1]
    assert not list(crops("key", [a, b[:4]], True))


def test_ledger_is_additive_with_a_nonuniform_prior_and_clipping():
    parts = [(28, 1.1), (28, -17.0), (29, 4.5)]
    cfg = dict(offset=0.3, slope=1.5)
    for prior in [0.01, 0.5, 0.95]:
        r = p.ledger(parts, cfg, prior)
        effects = [v["effect"] for v in r["items"]]
        assert r["intercept"] == pytest.approx(0.3 + math.log(prior / (1 - prior)))
        assert sum(v["weight"] for v in r["items"]) == pytest.approx(1.0)
        assert effects[1] == pytest.approx(-8 * 1.5 * 28 / 85)
        assert r["probability"] == pytest.approx(sigmoid(r["intercept"] + sum(effects)))
        for j, item in enumerate(r["items"]):
            changed = parts[:j] + [(parts[j][0], 0)] + parts[j + 1 :]
            neutral = p.ledger(changed, cfg, prior)["probability"]
            assert neutral == pytest.approx(item["neutral"])
            assert r["probability"] - neutral == pytest.approx(item["probability_change"])
    assert p.ledger([], cfg, 0.345)["probability"] == pytest.approx(0.345)
    for bad in [[(0, 2)], [(49, 0)], [(2, float("nan"))], [(2, 3)] * 17]:
        with pytest.raises(ValueError):
            p.score(bad)


def test_cluster_gate_ties_resolution_empty_and_short():
    cfg = dict(offset=0, slope=1, languages=["zh"], blockers=[], ranks=dict(human=[0] * 19, model=[0] * 19))
    assert p.vote([(22, 3.0)], cfg)["decision"] == "model"
    assert p.vote([(12, -4.0)], cfg)["decision"] == "human"
    assert p.vote([(12, 0.0)], cfg)["decision"] == "uncertain"
    assert p.vote([(12, 3.0)], cfg, prior=0.01)["decision"] == "uncertain"
    assert p.vote([(12, 3.0)], cfg, script="unknown")["decision"] == "uncertain"
    assert p.vote([(11, 3.0)], cfg)["decision"] == "uncertain"
    assert p.vote([], cfg, prior=0.2)["probability"] == 0.2
    cfg["ranks"] = dict(human=[0] * 18, model=[0] * 18)
    assert p.vote([(22, 8.0)], cfg)["decision"] == "uncertain"


def test_document_ledger_contains_no_normalized_text_or_indices():
    from turingbench.origin.passage_inputs import Index, gather

    idx = Index()
    a = idx.record("fiction", "Past 234.")
    b = idx.record("fiction", "past, 5")
    assert a["queries"] == b["queries"] and len(idx.keys) == 1
    result = next(gather([{"views": {"native": {"human": a, "ai": b}}}], [3.5]))
    assert "queries" not in str(result) and "past" not in str(result)
    for rec in result["views"]["native"].values():
        assert rec["parts"] == [[2, 3.5]]


def test_edit_alignment_handles_numbers_and_global_offsets():
    from turingbench.origin.passage_inputs import marked

    text = " ".join(["abc"] * 24 + ["104.5"] + ["def"] * 24)
    start = text.index("1")
    raw = dict(
        text=text, ai_spans_char=f"[[{start}, {len(text)}]]", ai_char_ratio=(len(text) - start) / len(text)
    )
    assert marked(text, raw) == [[72, 0], [76, 76]]
    assert marked(text[1:], raw) is None


def test_experiment_pairing_replacement_and_rank_controls():
    pytest.importorskip("scipy")
    from turingbench.origin.passage_external import position
    from turingbench.origin.passage_study import evaluate, evidence_audit, swaps

    def example(a, b):
        return dict(parts=[[32, a], [33, b]], units=65, script="en", seen=0)

    cfg = dict(
        offset=0, slope=1, languages=["en"], blockers=[], high=0.8, ranks=dict(human=[0] * 19, model=[0] * 19)
    )
    values = {"human": example(-3, -4), "ai": example(3, 4)}
    steps, metrics = swaps(values, cfg)
    assert steps[0]["human"] and steps[-1]["model"]
    assert metrics["ranking"] == 1 and metrics["strictly_increasing"] == 1
    rows = [dict(group=f"g{i}", views=dict(native=values)) for i in range(5)]
    report, _ = evaluate(rows, "native", "ai", cfg, 50)
    assert report["groups"] == 5 and report["n"] == 10 and report["issued_tpr"] == 1
    assert report["group_fpr"] == 0 and report["issued_fpr"] == 0
    assert evidence_audit(rows, cfg)["checked"] == 20
    assert position(dict(example(4, 1), positions=[[4, 4], [4, 0]]))["margin_match"] == 1
    assert position(dict(example(1, 4), positions=[[4, 4], [4, 0]]))["margin_match"] == 0
    assert position(dict(example(5, 5), positions=[[4, 4], [4, 0]]))["margin_match"] == 0.5
    assert position(dict(example(5, 5), positions=[[4, 1], [4, 1]])) is None


def test_ledger_reports_match_all_segment_weights_and_three_block_deletions(monkeypatch):
    from turingbench.origin import classify

    cfg = dict(offset=0, slope=1, languages=["en"], blockers=[], ranks=dict(human=[0] * 19, model=[0] * 19))
    known = dict(
        real=22,
        synthetic=22,
        groups=22,
        auc=0.8,
        brier=0.2,
        ece=0.01,
        fpr=0.01,
        tpr=0.4,
        coverage=0.15,
        issued_fpr=0.01,
        issued_tpr=0.2,
        group_fpr=0.01,
        groups_affected=1,
    )
    monkeypatch.setattr(p, "configuration", lambda d: (cfg, known))
    monkeypatch.setattr(p, "score_texts", lambda m, c, d, t, device, batch: [3.0, -1.0, *([1.1] * 6)])
    detector = classify.Detector("passages")
    detector.model, detector.codec = True, True
    obs = classify.text_observation("This is an example. " * 20, "fiction")
    r = detector.predict(obs)
    assert len(r["ledger"]["items"]) == 2 and r["ledger"]["retained"] == 80
    for t in r["ledger"]["items"]:
        assert len(t["perturbations"]) == 3
        assert all(obs[3][slice(*x["interval"])] == x["excerpt"] for x in t["perturbations"])
    assert r["ledger"]["probability"] == pytest.approx(r["probability"])
    assert r["evidence"]["for_model"][0]["index"] == 1
    assert r["evidence"]["against_model"][0]["index"] == 2


def test_fixed_prefix_control_retains_the_label_objective_and_order():
    from turingbench.origin.supervision import mask

    class Codec:
        weights = (0.35, 0.35, 0.35, 0.35, 3, 0.25)

        @staticmethod
        def answer(x):
            return [ord(c) for c in x]

    codec = Codec()
    rows = [([3, 8], [1, 2, 3, 4, 5]), ([1], [3, 4, 5, 6, 7])]
    fixed = mask(codec, rows)
    assert codec.normalizer == Codec.weights
    assert codec.weights == (0, 0, 0, 0, 3, 0.25)
    assert fixed == [([3, 8], [88, 88, 88, 88, 5]), ([1], [88, 88, 88, 88, 7])]
    assert rows[0][1] == [1, 2, 3, 4, 5]


def test_contrast_pairs_and_clusters_are_reweighted_together():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin.supervision_study import bootstrap, estimate

    group = np.vstack(list(bootstrap(["a", "a", "b"], 125)))
    other = np.vstack(list(bootstrap(["x", "a"], 125)))
    np.testing.assert_equal(group[:, 0], group[:, 1])
    np.testing.assert_equal(group[:, 0], other[:, 1])
    result = estimate(np.array([[-2, 2], [-1, 1], [-1, 1]]), {"slope": 1.0, "offset": 0.0}, group)
    np.testing.assert_allclose(result[:, 0], 1.0)
    assert 0 < result[0, 1] < result[0, 2] < 1


def test_published_ledger_example_and_population_totals():
    from turingbench.origin.catalog import RELEASE, load_json
    from turingbench.origin.common import read
    from turingbench.origin.writing import TEXT_DOMAINS

    case = "d1a9c3e22934cfe0444457b0"

    def example(path):
        return next(r for r in read(path) if r["case"] == case)

    source = example(RELEASE / "data" / "readable" / "fiction.jsonl.gz")
    item = example(p.OUTPUT / "scores" / "fiction.jsonl.gz")
    assert source["split"] == item["split"] == "test"
    v = item["views"]["native"]["ai"]
    cfg = load_json(p.CAL / "fiction.json")
    parts = v["parts"]
    assert [u["units"] for u in p.windows(p.units(source["ai"]))] == [u for u, _ in parts]
    assert parts == [[29, 9.625], [29, -0.875]]
    z = p.ledger(parts, cfg, 0.5)
    assert z["probability"] == pytest.approx(0.875117589)
    assert [t["neutral"] for t in z["items"]] == pytest.approx([0.28690, 0.90547], abs=5e-6)
    vote = p.vote(parts, cfg, script=v["script"])
    assert vote["decision"] == "uncertain" and vote["group_check"]["human_tail"] == pytest.approx(5 / 52)
    rows = [load_json(p.OUTPUT / (d + ".json")) for d in sorted(TEXT_DOMAINS)]
    checks = [u["checks"]["test"]["evidence"] for u in rows]
    assert all(u["total"] == u["checked"] and u["max_error"] < 1e-10 for u in checks)
    assert [sum(v[k] for v in checks) for k in ("n", "total", "multi", "both_signs")] == [
        14670,
        26566,
        6165,
        812,
    ]
    scores = [
        r
        for u in rows
        for r in u["scores"]
        if r["split"] == "test" and r["view"] == "native" and r["source"] == "ai"
    ]
    assert len(scores) == len(rows) == 12
    assert sum(r["errors"] for r in scores) == 124
    assert sum(r["accepted"] for r in scores) == 8090
    assert sum(round(r["real"] * r["issued_fpr"]) for r in scores) == 46
    assert sum(r["groups_affected"] for r in scores) == 43


def test_revealed_samples_have_matching_public_text_offsets_and_frozen_votes():
    from turingbench.origin import gallery

    data = gallery.build()
    items = pieces = opposed = 0
    flips = agrees = disagreements = fragments = 0
    for row in data["rows"]:
        for record in row["items"]:
            if "image" in record:
                assert "ledger" not in record
                continue
            items += 1
            proof = record["comparison"]
            from turingbench.origin import segments as segmentation

            assert [len(x) for x in segmentation.partition(record["text"])] == proof["lengths"]
            fragments += len(proof["lengths"])
            a, b = proof["direct"], proof["archive"]
            assert record["result"]["probability"] == a["p"]
            assert proof["flipped"] == [
                j
                for j, (x, y) in enumerate(zip(a["delta"], b["delta"], strict=True))
                if x * y < 0 and min(abs(x), abs(y)) >= 0.08
            ]
            for reading in (a, b):
                assert len(reading["delta"]) == len(reading["without"]) == len(proof["lengths"])
                assert all(0 <= v <= 1 for v in reading["without"])
                assert all(
                    (reading["p"] - p0) * e >= 0
                    for p0, e in zip(reading["without"], reading["delta"], strict=True)
                )
            flips += bool(proof["flipped"])
            agrees += proof["first"] is not None
            disagreements += proof["first"] is False
            ledger = record["ledger"]
            segments = ledger["parts"]
            raw = record["text"]
            assert len(p.units(raw)) == sum(t["n"] for t in segments)
            last = 0
            effects = []
            for t in segments:
                assert last <= t["start"] < t["end"] <= len(raw)
                assert len(p.units(raw[t["start"] : t["end"]])) == t["n"]
                effects.append(t["effect"])
                last = t["end"]
            assert ledger["probability"] == pytest.approx(sigmoid(ledger["bias"] + sum(effects)))
            pieces += len(segments)
            opposed += min(effects) < 0 < max(effects)
    assert (fragments, flips, agrees, disagreements) == (5133, 490, 1152, 460)
    assert (items, pieces, opposed) == (1214, 1789, 26)
    with pytest.raises(ValueError):
        gallery.passage_result(
            "fiction", "ab cd", {"domain": "fiction", "script": "en", "units": 17, "parts": [[17, 0.0]]}, {}
        )
