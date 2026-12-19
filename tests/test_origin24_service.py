"""Artificial conditions to check the construction and comparison of new service prompts."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")


def test_length_intervention_changes_one_instruction_without_reference():
    from turingbench.origin import service_inputs as s

    row = dict(case="caseA", human="not for prompt", context="顾客问门票价格。", cards={"native": "示例卡片"})
    orig = s.request(row, s.REGULAR)
    small = s.request(row, s.SHORT)
    repeat = s.request(row, s.REPEAT)
    assert orig["instruction"].replace("尽量在80字以内", "尽量在15字以内") == small["instruction"]
    assert orig["instruction"] == repeat["instruction"]
    assert orig["sample_seed"] == small["sample_seed"] != repeat["sample_seed"]
    assert all(
        "human" not in entry and row["human"] not in entry["instruction"] for entry in (orig, small, repeat)
    )
    assert {item["max_tokens"] for item in (orig, small, repeat)} == {128}
    assert len({item["case"] for item in (orig, small, repeat)}) == 3
    tasks = [dict(case=str(i), page=str(i % 13)) for i in range(215)]
    count, selection = s.select(tasks)
    assert count == len(selection) == len({r["page"] for r in selection}) == 13
    assert s.select(list(reversed(tasks))) == (count, selection)


def test_joint_change_has_the_same_denominators_and_paired_uncertainty():
    from turingbench.origin import service_study as s

    def observation(p, flag):
        return dict(scores={"native": (p, 0.8, flag)}, present=True, characters=14, units=12, hit=True)

    rows = []
    for i in range(42):
        sides = dict(
            human=observation(0.55, "uncertain"),
            first=observation(0.09, "human"),
            last=observation(0.95, "model"),
        )
        rows.append(dict(group=str(i // 2), sides=sides))
    a = s.compare(rows, "first", "last", "native", 50)
    assert (a["pairs"], a["groups"]) == (42, 21)
    assert a["transitions"] == dict(human_to_model=42)
    assert a["changes"]["auc"] == dict(difference=1, interval=[1, 1])
    assert a["changes"]["issued_fpr"]["difference"] == 0
    assert a["changes"]["model_as_human"]["difference"] == -1
    rows[0]["sides"]["last"] = dict(present=False, characters=0, units=0, hit=False)
    assert s.compare(rows, "first", "last", "native", 10)["pairs"] == 41
    assert s.measured(rows, "first", "last", 10)["hit"]["diff"] == pytest.approx(-1 / 42)


def test_trace_uses_six_orders_ties_and_both_calibration_fragments():
    from turingbench.origin import service_trace as t

    curve = dict(coefficient=[2, 0.2, -0.5, 0.14, 0.17, 1, 0.8, 0.5], scale=1, location=0)
    a = dict(margin=0, desc=[12, 1, 1])
    b = dict(margin=0.2, desc=[192, 0, 0])
    assert len(set(t.ORDERS)) == 6
    forward, backward = t.decompose(a, b, curve), t.decompose(b, a, curve)
    for k in (*t.NAMES, "gap"):
        assert forward[k] == pytest.approx(-backward[k])
    assert forward["reader"] > 0 and forward["length"] < 0 and forward["punctuation"] < 0
    assert sum(forward[k] for k in t.NAMES) == pytest.approx(forward["gap"])
    assert forward["reversed"] == forward["raw_win"] == 1 and forward["win"] == 0
    assert t.decompose(a, a, curve)["win"] == 0.5
    raw = t.decompose(a, dict(b, desc=a["desc"]), curve)
    assert raw["length"] == raw["punctuation"] == 0
    assert raw["reader"] == raw["gap"]


def test_staff_equal_estimate_differs_from_dialogue_mean():
    from turingbench.origin import service_trace as t

    rows = [("first", dict(sample=1))] * 20 + [(str(i), dict(sample=0)) for i in range(19)]
    comparison = t.contrasts(rows, 80)
    assert comparison["n"] == 39 and comparison["groups"] == 20
    assert comparison["staff"]["mean"]["sample"] == pytest.approx(1 / 20)
    assert comparison["case"]["mean"]["sample"] == pytest.approx(20 / 39)
    assert comparison["staff"]["interval"]["sample"][0] == 0
    assert "interval" not in t.contrasts(rows[:-1], 80)["staff"]
    assert t.contrasts([], 80) == {"groups": 0, "n": 0}


def test_public_followup_reconstructs_scores_and_order_for_both_samples():
    from turingbench.origin import service_inputs as src
    from turingbench.origin import service_study, service_trace
    from turingbench.origin.catalog import load_json

    trace = load_json(service_trace.RESULT)["studies"]
    report = load_json(src.RESULT / "summary.json")["studies"]
    assert report["all"]["groups"] == 73 and report["all"]["new_staff"] == 85
    assert (report["all"]["n"], report["strict"]["n"]) == (1200, 889)
    for part, info in report.items():
        assert set(trace[part]) == set(info["versus_human"]) and len(trace[part]) == 7
        for k, r in info["versus_human"].items():
            tr = trace[part][k]
            assert set(r["scores"]) == set(service_study.VIEWS)
            native = r["scores"]["native"]
            assert native["real"] + info["responses"][k]["missing"] == info["n"]
            assert sum(native["by_model"].values()) == sum(native["by_human"].values()) == native["real"]
            t = tr["readable"]
            assert t["n"] == native["real"] == sum(t["order"].values())
            assert t["groups"] == native["groups"]
            means = t["case"]["mean"]
            assert means["score_h"] == pytest.approx(native["mean_human"])
            assert means["score_m"] == pytest.approx(native["mean_model"])
            assert means["gap"] == pytest.approx(sum(means[name] for name in service_trace.NAMES))
            assert t["n"] * means["win"] == pytest.approx(t["order"]["machine"] + t["order"]["tie"] / 2)
            assert t["n"] >= tr["numbers"]["n"] and t["n"] >= t["reversals"]
        for change in info["paired"]:
            x = trace[part][change["condition"]]["paired"]
            native = change["decision"]["native"]
            assert native["pairs"] == x["changes"]["n"] == sum(native["transitions"].values())
            for key in service_trace.NAMES:
                before = x["before"]["case"]["mean"][key]
                after = x["after"]["case"]["mean"][key]
                assert x["changes"]["case"]["mean"][key] == pytest.approx(after - before)
