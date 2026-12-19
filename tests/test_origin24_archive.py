"""The historical re-fit must never reuse old targets, calibration or reader metadata."""

from types import SimpleNamespace

import pytest

from turingbench.origin import archive_fit as fit
from turingbench.origin import archive_reader as reader
from turingbench.origin import archive_set as arc
from turingbench.origin import archive_supervision as teaching
from turingbench.origin import classify, direct, segments
from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import read


def test_keys_are_shared_but_partition_cannot_change():
    rows = [dict(case=str(i), group="g", split="dev", lang="en") for i in range(2)]
    seen, groups = set(), {}
    result = arc.describe(rows, seen, groups)
    assert result["groups"] == {"dev": 1} and result["pairs"] == 2
    with pytest.raises(ValueError, match="cross-partition"):
        arc.describe([dict(case="other", group="g", split="train", lang="en")], seen, groups)
    with pytest.raises(ValueError, match="Duplicate"):
        arc.describe(rows, seen, groups)
    assert fit.signature("  英文 １-２，End.") == fit.signature("英文12end")
    assert fit.signature("？！") is None
    assert fit.signature("xxx") != fit.signature("x")


def test_version_policy_and_pair_counts():
    record = load_json(arc.SELECTION)
    assert set(record["domains"]) == set(arc.DOMAINS)
    assert sum(record["counts"].values()) == record["pairs"] == 44236
    assert record["counts"]["test"] == 7104
    assert record["groups"]["test"] == 3986
    keep = {r["case"]: r for r in read(arc.ADS) if arc.keep_ad(r["flags"])}
    assert len(keep) == 3569
    assert record["removed_products"] == 29
    selected = arc.selected("copywriting")
    for r in selected:
        assert r["x"][0] == keep.pop(r["case"])["x"]["original"]
    assert not keep
    assert not arc.keep_ad(dict(candidate_count=2, attributes_same=True))
    assert not arc.keep_ad(dict(candidate_count=1, attributes_same=False))
    with pytest.raises(ValueError):
        arc.path(arc.OUTPUT, "photo")


def test_evidence_can_shift_even_when_the_source_is_unchanged():
    assert teaching.changes("ABCDM", "BACDM") == "order"
    assert teaching.changes("ABCDR", "CBADR") == "opposite"
    assert teaching.changes("AXCXR", "AXDXR") == "other"
    assert teaching.changes("XXXXM", "AXXXM") == "new"
    assert teaching.changes("ABCDM", "XXXXM") == "none"
    with pytest.raises(ValueError):
        teaching.changes("ABCDM", "ABCDR")
    row = dict(case="a", group="g", split="dev")
    item = dict(
        case="a",
        split="dev",
        fold=None,
        targets=["AXBXR", "XXXXM"],
        clipped=[False, False],
        lengths=[[3, 4], [3]],
        effects=[[1, -1], []],
    )
    teaching.check(item, row)
    for v in [dict(split="test"), dict(targets=["BXAXR", "XXXXM"]), dict(fold=0), dict(text="unsafe")]:
        with pytest.raises(ValueError):
            teaching.check({**item, **v}, row)


def test_shareable_sft_and_private_overlap_flags():
    spec = load_json(teaching.INDEX)
    assert spec["selection"] == sha256(arc.SELECTION)
    assert spec["sha256"] == sha256(teaching.PUBLIC)
    assert spec["rows"] == 4672 < spec["training_rows"] == 41546
    spec_pairs = set()
    for r in read(teaching.PUBLIC):
        assert r["domain"] in teaching.export_sft.SHARED
        assert r["case"] not in r["prompt"] and r["group"] not in r["prompt"]
        assert r["source"]["url"].startswith("https://")
        assert r["split"] == "train"
        spec_pairs.add((r["case"], r["completion"][-11]))
    assert len(spec_pairs) == spec["rows"]
    summary = list(read(arc.REPEATS))
    assert all(set(r) == {"case", "whole", "prefix"} for r in summary)
    assert len(summary) == len({r["case"] for r in summary}) == 7335
    assert sum(any(r["whole"] + r["prefix"]) for r in summary) == 69


def test_explicit_domain_and_report_independent_of_legacy(monkeypatch):
    det = classify.Detector("archive")
    obs = classify.text_observation(
        "下雨了，玻璃上起了雾。阿伦翻过书包，找了半天，昨天借来的月票还是留在厨房桌上。", "fiction"
    )
    d, x, _, t = obs
    with pytest.raises(ValueError, match="明确指定"):
        det.predict((d, x, [dict(probability=1.0)], t))

    def forbid(*a, **kw):
        raise AssertionError("legacy resources should not be read")

    monkeypatch.setattr(classify, "artifacts", forbid)
    monkeypatch.setattr(direct, "artifacts", forbid)
    monkeypatch.setattr(det, "prepare", lambda: None)
    det.codec = SimpleNamespace(tok=SimpleNamespace(backend_tokenizer=None))

    def fake_data(domain):
        test = {k: 0.1 for k in ("auc", "brier", "ece", "fpr", "tpr", "coverage", "issued_fpr", "issued_tpr")}
        test.update(real=10, synthetic=10, groups=5)
        return (*reader.reference(domain), dict(slope=1.0, offset=0.0, low=0.2, high=0.8), test)

    monkeypatch.setattr(reader, "resources", fake_data)
    monkeypatch.setattr(reader, "language_note", lambda *a: "historical")
    monkeypatch.setattr(segments, "segment", lambda t, k: dict(parts=[t[:10], t[10:]], clipped=False))
    monkeypatch.setattr(direct, "predict", lambda *a: [dict(codes="AXBX", margin=z) for z in (2, 1, 3)])
    out = det.predict(obs)
    assert out["engine"] == "archive" and out["score_band"] is None and out["group_check"] is None
    assert out["limits"][0] == "historical" and out["test"]["real"] == 10
    assert out["evidence"]["for_model"][0]["confirmed"]
    assert out["evidence"]["against_model"][0]["confirmed"]
    assert out["surface_reference"] and "unadjusted_length_probability" not in out


def test_linked_uncertainty_and_absent_answers():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import archive_study as a

    def views(p):
        return {e: (p, 0.8, "human" if p < 0.2 else "model" if p > 0.8 else "uncertain") for e in a.ENGINES}

    rows = [
        dict(group="g1", scores=dict(human=views(0.1), ai=views(0.95), qwen9=views(0.8))),
        dict(group="g1", scores=dict(human=views(0.9), ai=views(0.8), qwen9=views(0.01))),
        dict(group="g2", scores=dict(human=views(0.3), ai=views(0.99))),
    ]
    args = (rows, {"g1": 0, "g2": 1}, np.random.default_rng(123).standard_exponential((50, 2)))
    ref, samples = a.compare(*args)
    assert ref["archive"]["issued_fpr"] == pytest.approx(1 / 3)
    assert ref["archive"]["group_alerts"]["groups_flagged"] == 1
    assert ref["archive"]["counts"]["model"]["uncertain"] == 1
    assert abs(samples["difference"]).max() == 0
    other, samples = a.compare(*args, model="qwen9")
    assert other["missing"] == 1 and other["archive"]["real"] == 2 and not samples
    assert "interval" not in other["archive"]


def test_published_fit_and_matched_recalibration_do_not_reuse_adapters():
    meta = load_json(arc.MODEL / "training.json")
    assert meta["best"] == "epoch-2" and meta["complete"]
    adapter = arc.ADAPTER / "adapter_model.safetensors"
    assert sha256(adapter) == meta["adapter_sha256"] != sha256(segments.ADAPTER / "adapter_model.safetensors")
    assert sum(v["train_pairs"] for v in meta["data"].values()) == 20773
    assert meta["epochs"]["epoch-2"]["dev"]["macro"]["auc"] == pytest.approx(0.96980048)
    actual = reader.scores()["domains"]
    assert set(actual) == set(arc.DOMAINS)
    assert sum(v["test"]["archive"]["real"] for v in actual.values()) == 7104
    assert sum(v["unseen"]["archive"]["real"] for v in actual.values()) == 7035
    for d, v in actual.items():
        _, _, _, cfg, x = reader.resources(d)
        assert cfg["slope"] >= 0
        assert v["test"]["direct"]["real"] == x["real"]
        for label in ("human", "model"):
            assert sum(x["counts"][label].values()) == x["real"]
        assert x["issued_fpr"] == pytest.approx(x["counts"]["human"]["model"] / x["real"])
        assert x["issued_tpr"] == pytest.approx(x["counts"]["model"]["model"] / x["real"])
        assert x["groups"] == v["test"]["direct"]["groups"]
    for panel in reader.scores()["macro"].values():
        for measure in ("auc", "coverage", "issued_fpr", "issued_tpr", "brier"):
            assert panel["difference"][measure] == pytest.approx(
                panel["archive"][measure] - panel["direct"][measure]
            )


def test_shared_seed_and_domain_averages_are_the_basis_of_the_simultaneous_bounds():
    from turingbench.origin.catalog import RESULTS

    stats = load_json(RESULTS / "supervision/summary.json")
    family = stats["simultaneous"]
    assert family["comparisons"] == len(family["results"]) == 10
    assert family["draws"] == stats["draws"] == 2000
    for k, result in family["results"].items():
        a = stats["macro"][k]["average"]
        expected = a["evidence"]["auc"]["estimate"] - a["constant"]["auc"]["estimate"]
        h = result["standard_error"] * family["critical"]
        assert result["estimate"] == pytest.approx(expected)
        assert result["ci"] == pytest.approx((expected - h, expected + h))
    assert family["results"]["direct/text/ai"]["ci"][1] < 0
    a, b = family["results"]["table/core/ai"]["ci"]
    assert a < 0 < b
    assert family["results"]["table/text/ministral14"]["ci"][0] > 0


def test_posthoc_field_influence_complete_and_paired():
    sensitivity = load_json(arc.SUMMARY.with_name("field-sensitivity.json"))
    assert sensitivity["comparisons"] == 200 and sensitivity["estimable"] == 197
    p = sensitivity["intervals"]
    for label in ["test", "qwen9", "glm9", "ministral14"]:
        for metric in ("auc", "brier"):
            key = label + "/" + metric + "/"
            full = p[key + "all"]["estimate"]
            assert full == pytest.approx(reader.scores()["macro"][label]["difference"][metric])
            for d in arc.DOMAINS:
                assert 12 * full == pytest.approx(
                    11 * p[key + "without/" + d]["estimate"] + p[key + "only/" + d]["estimate"]
                )
    assert p["test/auc/only/localization"]["ci"][0] > 0
    a, b = p["test/auc/without/localization"]["ci"]
    assert a < 0 < b
    assert all(v["standard_error"] < 1e-12 for v in p.values() if v["ci"] is None)


def test_refit_conclusion_counts_exclude_abstentions_from_agreement():
    from turingbench.origin.catalog import RESULTS

    x = load_json(RESULTS / "stability.json")["panels"]["refit"]["pooled"]
    assert x["items"] == 14208 and x["groups"] == 3986
    v = x["metrics"]
    assert (
        sum(
            v[f"{a}_to_{b}"]["total"]
            for a in ("human", "uncertain", "model")
            for b in ("human", "uncertain", "model")
        )
        == 14208
    )
    assert v["first_given_agreement"]["eligible"] == v["same_decisive"]["total"] == 9835
    assert v["first_given_agreement"]["total"] == 6470
    assert v["changed_fragment_sign"]["total"] == 4699
    assert v["opposite_conclusion"]["total"] == 0
