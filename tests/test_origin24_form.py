"""Score, compare and reconstruct transparent format-only references."""

import math

import pytest

from turingbench.origin import form_score as f
from turingbench.origin.catalog import DATA, load_json
from turingbench.origin.common import read
from turingbench.origin.evidence import calibrated, sigmoid
from turingbench.origin.segments import normalize
from turingbench.origin.writing import TEXT_DOMAINS


def test_change_all_words_keep_shapes_and_priors():
    a = "They can find me, 编号 84。"
    b = "Dogs eat food at, 此处 67。"
    assert f.project(a, "shape") == f.project(b, "shape")
    assert f.counts(a, "characters") != f.counts(b, "characters")
    for d in sorted(TEXT_DOMAINS):
        a1 = f.inspect(d, dict(parts=[a], clipped=False), 0.2)
        assert a1 == f.inspect(d, dict(parts=[b], clipped=False), 0.2)
        assert "They" not in a1["preview"] and "编号" not in a1["preview"] and "84" not in a1["preview"]
        p = sigmoid(a1["intercept"] + a1["remainder"] + sum(x["contribution"] for x in a1["terms"]))
        assert p == pytest.approx(a1["probability"])
        assert a1["warning"] if d == "context-recall" else not a1["warning"]
        assert len(a1["terms"]) <= 6


def test_public_unclipped_materials_reconstruct_saved_reference():
    total = 0
    index = {}
    for d in ("architecture", "fiction", "technical-blog"):
        index[d] = {
            r["case"]: r["views"]["native"]
            for r in read(f.OUT / d / "scores.jsonl.gz")
            if r["panel"].startswith("held-")
        }
    for source in ("fiction", "technical"):
        for row in read(DATA / "readable" / (source + ".jsonl.gz")):
            if row["split"] != "test":
                continue
            d = row.get("domain", source)
            params = f.parameters(d)[2]["calibration"]
            for side in ("human", "ai"):
                value = f.inspect(d, dict(parts=[normalize(row[side])], clipped=False), 0.37)
                target = index[d][row["case"]][side][0]
                assert value["probability"] == pytest.approx(calibrated(target, params, 0.37), abs=1e-10)
                total += 1
    assert total == 1214


def test_same_cases_as_text_adapter_in_both_length_conditions():
    r = load_json(f.OUT / "report.json")
    assert r["draws"] == 2000
    assert {k: v["n"] for k, v in r["average"].items()} == dict(native=7335, matched=7183, equal=7183)
    fits = [load_json(f.OUT / d / "fit.json") for d in TEXT_DOMAINS]
    assert sum(n["training"]["train_pairs"] for n in fits) == 21326
    main = r["average"]["native"]["models"]["ai"]
    assert main["direct-characters"]["auc"]["interval"][0] > 0
    assert main["review"]["auc"]["estimate"] == pytest.approx(0.9662159154877247)
    for panel, data in r["cohorts"].items():
        for m, row in data["native"]["models"].items():
            if panel == "service":
                history = load_json(f.RESULTS / "text-transfer/service/summary.json")["studies"]["all"]
                expected = history["versus_human"][m]["scores"]["native"]
            else:
                old = load_json(f.RESULTS / "text-transfer/assessment" / (panel + ".json"))
                (expected,) = [
                    v
                    for v in old["test" if panel.startswith("held-") else "external"]
                    if v.get("model") == m and v["engine"] == "review" and v["view"] == "native"
                ]
            assert expected["auc"] == pytest.approx(row["review"]["auc"]["estimate"], abs=1e-10)
            assert expected["brier"] == pytest.approx(row["review"]["brier"]["estimate"], abs=1e-10)


def test_group_counts_and_rank_ties():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import form_fit as fit
    from turingbench.origin import form_study as s

    data = [("same", "A" * 8)] * 6 + [(str(i), "多字") for i in range(5)]
    assert "AA" not in fit.vocabulary(data, "characters")
    assert fit.vocabulary(data, "characters")["多字"] == pytest.approx(1 + math.log(12 / 6))
    h = np.array([0.2, 0.4, 0.8, 0.3])
    m = np.array([0.2, 0.1, 0.8, 0.9])
    ids = np.array([0, 0, 1, 2])
    weights = np.array([[1, 1, 1], [0, 2, 1], [3, 2, 0], [1, 0, 0]])
    estimates = s.weighted(h, m, ids, weights)
    for w, (auc, brier, tied) in zip(weights, estimates, strict=True):
        a, b = np.repeat(h, w[ids]), np.repeat(m, w[ids])
        assert auc == pytest.approx(np.mean((b[:, None] > a) + 0.5 * (b[:, None] == a)))
        assert brier == pytest.approx(np.mean((a * a + (1 - b) ** 2) / 2))
        assert tied == pytest.approx(np.mean((b > a) + 0.5 * (b == a)))
