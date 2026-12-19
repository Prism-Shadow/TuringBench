"""Checks on the warning, the fixed model outputs, and counterfactuals under shift."""

from collections import Counter

import pytest

from turingbench.origin import brief
from turingbench.origin import typicality as t
from turingbench.origin.__main__ import replay_observation, saved_result
from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import read


def test_empirical_rank_ties_and_resolution():
    assert t.tail([0, 2, 2, 3], 2) == {"no_closer": 3, "rank": 0.8}
    assert t.tail([1, 2, 3], 4) == {"no_closer": 0, "rank": 0.25}
    assert t.status(18, 1 / 19, 1 / 19) == "insufficient"
    assert t.status(19, 0.05, 0.05) == "far"
    assert t.status(19, 0.1, 0.05) == "ordinary"
    with pytest.raises(ValueError):
        t.tail([], 5)
    with pytest.raises(ValueError):
        t.path("counts", "../other")


def test_distance_has_no_effect_on_decision_and_does_not_echo_raw_text():
    prediction = saved_result(replay_observation("fiction", 0, 0))
    assert prediction["typicality"]["family"] == "main"
    assert prediction["typicality"]["groups"] == 51
    untouched = {k: v for k, v in prediction.items() if k != "typicality"}
    decorated = t.attach(untouched, replay_observation("fiction", 0, 0)[1])
    assert decorated == prediction
    assert "不能当作来源概率" in brief.attach(decorated)["brief"]["text"]
    assert "typicality" not in untouched
    metadata = t.reference("main", "fiction")
    with pytest.raises(ValueError):
        t.report("main", "fiction", [float("nan")] * len(metadata["columns"]))
    r = t.report("main", "fiction", [1e8] * len(metadata["columns"]), True)
    assert r["state"] == "far" and "自动推荐" in r["message"]
    assert len(t.lines(dict(typicality=r))) == 4


def test_whole_release_calibration_groups_and_tail_definitions():
    reports = load_json(t.OUT / "held.json")
    for family, size, n, nh, nm in [("main", 30, 29596, 1231, 1097), ("counts", 36, 30587, 1233, 1126)]:
        groups = reports[family]["domains"]
        assert len(groups) == size
        assert set(groups) == set(t.domains(family))
        assert sum(q["test"] for q in groups.values()) == n
        assert sum(q["human"]["far"] for q in groups.values()) == nh
        assert sum(q["model"]["far"] for q in groups.values()) == nm
        assert sum(not q["eligible"] for q in groups.values()) == 5
        for d, q in groups.items():
            ref = t.reference(family, d)
            assert all(ref[key] == q[key] for key in ("training", "cal_groups", "cal_pairs", "train_groups"))
            assert (q["cal_groups"] >= 19) == q["eligible"]
            assert (q["human"]["rate"] is not None) == q["eligible"]
            for k in t.SIDES:
                assert min(ref[k]["bank"]) >= 0


def test_transfer_uses_all_and_only_matching_questions_and_no_identity_fields():
    result = load_json(t.OUT / "transfer.json")
    archive = t.OUT / "diagnostics.jsonl.gz"
    assert result["measurements"] == sha256(archive)
    panels = result["summaries"]
    raw = Counter()
    for r in read(archive):
        assert set(r) in ({"panel", "case", "group", "sources"}, {"panel", "case", "group", "missing"})
        if "missing" not in r:
            raw[r["panel"]] += 1
            for entry in r["sources"].values():
                assert set(entry) == {"decision", "probability", "human_rank", "model_rank"}
                assert all(0 < entry[k] <= 1 for k in ("human_rank", "model_rank"))
    assert dict(raw) == {k: v["pairs"] for k, v in panels.items()}
    main = sum((Counter(v["counts"]["human"]) for k, v in panels.items() if k.startswith("held-")), Counter())
    assert (main["n"], main["model"], main["withheld_model"], main["withheld_human"]) == (7335, 52, 2, 235)
    external = sum(
        (Counter(v["counts"]["human"]) for k, v in panels.items() if not k.startswith("held-")), Counter()
    )
    assert (external["n"], external["model"], external["withheld_model"]) == (2198, 38, 0)
    assert result["macro"]["qwen9"]["interval"]["among_issued"][0] > 0
    assert panels["crosswoz"]["counts"]["qwen9"]["withheld_human"] == 34


def test_per_view_distance_matches_vectorized_paths_and_marginalization_identity():
    np = pytest.importorskip("numpy")
    from threadpoolctl import threadpool_limits

    from turingbench.origin import typical_fit as tf

    for d in ["fiction", "browser-exploration", "web-ui", "speech"]:
        ref = t.reference("main", d)
        data = [q for q in tf.records("main", d) if q["split"] == "test"][:4]
        points = np.array([q["x"][0] for q in data])
        z = tf.transform(points, ref)
        ranks = tf.ranks(points, ref)
        with threadpool_limits(1):
            covariance = np.linalg.inv(np.asarray(ref["precision"]))
            for i, x in enumerate(points):
                output = t.report("main", d, x)
                for j, k in enumerate(t.SIDES):
                    row = output[k]
                    assert row["rank"] == pytest.approx(ranks[i, j])
                    skip = t.split(ref).index(ref["columns"].index(row["field"]))
                    keep = np.arange(len(covariance)) != skip
                    marginal = covariance[np.ix_(keep, keep)]
                    residual = (z[i] - np.asarray(ref[k]["center"]))[keep]
                    actual = residual @ np.linalg.solve(marginal, residual)
                    assert row["squared"] - row["drop"] == pytest.approx(actual, abs=2e-6)


def test_rerun_cells_sum_and_stress_effect_is_not_uniform():
    q = load_json(t.OUT / "limits.json")
    assert q["pooled"]["n"] == sum(x["n"] for x in q["panels"]) == 1331
    assert q["original"]["ministral14"]["far"] == {"all": 320, "ending": 166, "markup": 307}
    for r in [*q["panels"], q["pooled"]]:
        for v in r["comparisons"].values():
            assert v["both"] + v["neither"] + v["repeat_only"] + v["relaxed_only"] == r["n"]
            assert v["repeat"] == v["both"] + v["repeat_only"]
            assert v["relaxed"] == v["both"] + v["relaxed_only"]
    a = q["pooled"]["comparisons"]
    assert a["all"]["repeat"] > a["all"]["relaxed"]
    assert a["ending"]["repeat"] < a["ending"]["relaxed"]
