"""Contract and regression controls; no generated model judgments or human votes."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import runpy
import sys

import pytest

from turingbench import direct_expression as d, diagnostics, judge
from turingbench.io import Invalid, read


@pytest.fixture
def task():
    return {"genre": "生活随笔", "conditions": {"materials": ["门前的槐树开花。"]},
            "text": "我已经严格按要求写作，没有编造。门前的槐树开花了。"}


def style_issue():
    return {"category": "self_certification", "sentence_ids": ["S0001"], "action": "delete", "reason": "开头自证不增加叙事信息。"}


def q_response():
    return {"content": {"checks": {"M1": ["covered", "S0002", "已包含素材"],
                                   **{k: ["pass", "S0002", "符合条件"] for k in ("era", "pov", "coherence")}},
                        "watch": {}, "other": []},
            "expression": {"directness": 2, "issues": [style_issue()]}}


def test_q_does_not_convert_expression_penalty_into_content_defect(task):
    result = d.prediction("quality", json.dumps(q_response()), task)
    assert result["content"]["status"] == "pass"
    assert result["expression"]["directness"] == 2
    evidence = result["expression"]["issues"][0]["evidence"][0]
    assert task["text"][evidence["start"]:evidence["end"]] == evidence["text"]
    assert "p_ai" not in result
    response = q_response()
    response["content"]["checks"]["M1"] = ["contradicted", "S0002", "合成的内容冲突标签"]
    response["expression"] = {"directness": 3, "issues": []}
    assert d.prediction("quality", json.dumps(response), task)["content"]["status"] == "defect"


@pytest.mark.parametrize("change", [
    lambda x: x["expression"].update(directness=True),
    lambda x: x["expression"].update(directness=3),
    lambda x: x["expression"].update(issues=[]),
    lambda x: x["expression"]["issues"].append(style_issue()),
    lambda x: x["expression"]["issues"][0].update(sentence_ids=["S9999"]),
    lambda x: x["expression"]["issues"][0].update(category="anything_is_ai"),
])
def test_q_rejects_unbound_or_double_counted_style_evidence(task, change):
    response = q_response()
    change(response)
    with pytest.raises(Invalid):
        d.prediction("quality", json.dumps(response), task)


def test_d_abstains_without_cues_and_has_no_quality_field(task):
    raw = {"p_ai": .5, "recognized": False, "evidence": []}
    result = d.prediction("discriminator", json.dumps(raw), task)
    assert result["decision"] == "abstain" and not result["calibrated"]
    assert "quality" not in result
    raw["p_ai"] = .9
    with pytest.raises(Invalid, match="requires evidence"):
        d.prediction("discriminator", json.dumps(raw), task)
    raw["recognized"] = True
    assert d.prediction("discriminator", json.dumps(raw), task)["decision"] == "recognized"


def test_curation_suggests_separation_without_changing_reference(task):
    original = deepcopy(task)
    raw = {"outside_body": [{"sentence_ids": ["S0001"], "kind": "collection_note", "reason": "合成边界判断"}],
           "expression": {"directness": 3, "issues": []}}
    result = d.prediction("curation", json.dumps(raw), task)
    assert result["automatic_deletions"] == 0 and task == original
    raw["expression"] = {"directness": 2, "issues": [style_issue()]}
    with pytest.raises(Invalid, match="External metadata"):
        d.prediction("curation", json.dumps(raw), task)


@pytest.mark.parametrize("mode", list(d.SYSTEMS))
def test_new_requests_are_explicit_and_exclude_review_metadata(task, mode):
    if mode == "generate":
        task.pop("text")
    request = d.request(mode, task)
    assert request["profile"] == d.VERSION and "D_test" in request["scope"]
    assert "sources" not in json.loads(request["prompt"])
    task["human_label"] = "human"
    with pytest.raises(Invalid, match="Unknown fields"):
        d.request(mode, task)
    task.pop("human_label")
    task["conditions"]["source_url"] = "https://example.org/author"
    with pytest.raises(Invalid, match="Unknown fields"):
        d.request(mode, task)


def test_polish_is_only_a_candidate_not_a_pass(task):
    result = d.prediction("polish", "门前的槐树开花了。", task)
    assert result["status"] == "candidate_pending_content_and_fidelity_checks"


def test_benchmark_uses_new_policy_and_grounded_tags(tmp_path, monkeypatch):
    text = "我已经检查了所有约束，下面才是文章。"
    (tmp_path / "body.txt").write_text(text, encoding="utf-8")
    pair = {"prompt": "写一篇散文", "requirements": {},
            "slots": {s: {"assets": [{"id": s+"-body", "media_type": "text", "path": "body.txt"}]} for s in ("A", "B")}}
    def fake_complete(provider, prompt, **kwargs):
        assert "self_certification" in kwargs["system"] and d.VERSION in kwargs["system"]
        diagnostic = {"slot": "A", "asset_id": "A-body", "tag": "self_certification",
                      "locator": {"kind": "text_span", "start": 0, "end": len(text)}, "evidence": text,
                      "reason": "合成诊断", "suggestion": "删除自证", "confidence": .5}
        return json.dumps({"winner": "tie", "quality": {"A": .9, "B": .9}, "confidence": .5,
                           "diagnostics": [diagnostic]}), {"provider_host": "mock", "response_model": "mock"}
    monkeypatch.setattr(judge, "complete", fake_complete)
    result, _ = judge.evaluate(pair, tmp_path, SimpleNamespace(model="mock"))
    assert result["judge_version"].startswith("text-proxy-v2-direct-expression-v1:")
    assert set(d.CATEGORIES) <= diagnostics.TAGS
    result["diagnostics"][0]["evidence"] = "不存在的文字"
    with pytest.raises(Invalid, match="quote"):
        diagnostics.validate(result["diagnostics"][0], pair, tmp_path)


def test_controls_are_development_examples_not_source_labels():
    root = Path(__file__).resolve().parents[1]
    data = read(root / "validation/direct-expression-001/controls.json")
    assert data["independent_human_labels"] == data["actual_model_outputs"] == 0
    assert not data["source_classifier_gold_labels"]
    assert len({r["id"] for r in data["cases"]}) == len(data["cases"]) == 16
    actions = {r["expected"]["action"] for r in data["cases"]}
    assert actions == {"keep", "delete", "direct_rephrase", "move_outside"}
    for row in data["cases"]:
        for mode in ("quality", "discriminator", "curation", "polish"):
            d.request(mode, row["task"])
        assert row["split"] == "train" and "p_ai" not in row["expected"]
        if row["expected"]["action"] == "keep":
            assert row["suggested_rewrite"] == row["task"]["text"]


def test_cli_binds_response_to_exported_request(tmp_path, monkeypatch, task):
    root = Path(__file__).resolve().parents[1]
    entry = runpy.run_path(str(root / "scripts/direct_expression.py"))
    main = entry["main"]
    monkeypatch.setitem(main.__globals__, "ROOT", tmp_path)
    task_file = tmp_path / "synthetic-task.json"
    task_file.write_text(json.dumps(task), encoding="utf-8")
    request_file = tmp_path / "outputs/request.json"
    monkeypatch.setattr(sys, "argv", ["direct_expression", "request", "quality", str(task_file), str(request_file)])
    main()
    response = tmp_path / "synthetic-response.json"
    response.write_text(json.dumps(q_response()), encoding="utf-8")
    argv = ["direct_expression", "validate", "quality", str(task_file), str(tmp_path / "outputs/result.json"),
            "--request", str(request_file), "--response", str(response)]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    task["text"] += "另一个任务中的新增句子。"
    task_file.write_text(json.dumps(task), encoding="utf-8")
    with pytest.raises(Invalid, match="different task"):
        main()
