"""Verify that reader guidance stays tied to the original outcomes and away from the classifier."""

import csv

import pytest

from turingbench.origin import brief, field_guide
from turingbench.origin.__main__ import replay_observation, saved_result
from turingbench.origin.catalog import CORE, RESULTS
from turingbench.origin.study_scope import read_scope


def test_questions_and_both_comparisons_cover_the_original_sheet():
    field_guide.publish(verify=True)
    guide = field_guide.guide()
    scope = read_scope()
    assert set(guide) == set(CORE) == set(scope)
    assert sorted(row["row"] for row in guide.values()) == list(range(9, 33))
    with (RESULTS / "outcomes.csv").open(encoding="utf-8-sig") as stream:
        outcomes = {(v["domain"], v["key"]): v for v in csv.DictReader(stream)}
    assert len(outcomes) == 197
    seen = set()
    for d, v in guide.items():
        assert v["question"] == scope[d]["question"] and v["row"] == scope[d]["row"]
        assert v["summary"] and v["review"] and v["review"] not in seen
        seen.add(v["review"])
        a, b = v["comparison"]
        assert a["key"] == scope[d]["example_key"] and b["key"] != a["key"]
        for x in (a, b):
            r = outcomes[d, x["key"]]
            assert x["name"] == r["measure"]
            assert [x["n"], x["groups"]] == [int(r["n"]), int(r["groups"])]
            assert x["ci"] == [float(r["lower"]), float(r["upper"])]
            assert x["q"] == float(r["q"])
            assert x["human"] == float(r["human"]) and x["machine"] == float(r["ai"])
            assert x["difference"] == pytest.approx(x["machine"] - x["human"], abs=1e-7)


def test_review_prompts_only_for_explicit_original_domains_and_never_in_evidence():
    raw = saved_result(replay_observation("poster", 0, 1))
    note = field_guide.guide()["poster"]["review"]
    report = brief.attach(raw)
    assert report["brief"]["review_step"] == note
    assert note in report["brief"]["text"] and "未参与评分" in report["brief"]["text"]
    assert note not in "".join(report["brief"]["highlights"])
    for key in ("decision", "probability", "evidence"):
        assert raw[key] == report[key]
    auto = brief.attach(dict(raw, candidates=[dict(domain="poster", probability=0.99)]))
    nested = brief.attach(raw, standalone=False)
    other = brief.attach(saved_result(replay_observation("abstract", 0, 0)))
    for r in auto, nested, other:
        assert "review_step" not in r["brief"] and "人工复核建议" not in r["brief"]["text"]
