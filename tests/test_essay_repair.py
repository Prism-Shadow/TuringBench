"""Synthetic boundary tests; these are not additional human reviews."""
from copy import deepcopy
import json

import pytest

from turingbench import essay_repair as r
from turingbench.io import Invalid, digest


def raw(edits):
    return json.dumps({"edits": edits}, ensure_ascii=False)


@pytest.fixture
def job():
    text = "开头。换错了主语。明年修桥。生硬说明。末尾。"
    originals = [("换错了主语。", False), ("生硬说明。", True)]
    targets = []
    for i, (quote, allow) in enumerate(originals, 1):
        start = text.index(quote)
        targets.append({"id": f"E{i}", "issue_id": f"issue-{i}", "start": start, "end": start+len(quote),
                        "original": quote, "allow_empty": allow, "decision": "awkward" if allow else "deviation",
                        "human_note": "合成测试", "issue_description": "合成测试问题", "material_indices": [0]})
    return {"id": "R01", "draft_id": "PRIVATE-DRAFT-ID", "source_id": "PRIVATE-SOURCE-ID", "family": "deepseek",
            "conditions": {"length": {"minimum": 1, "maximum": 100}, "materials": ["合成测试素材。"]},
            "before": text, "before_sha256": digest(text), "targets": targets,
            "protected": [{"start": text.index("明年修桥。"), "end": text.index("明年修桥。")+5, "text": "明年修桥。"}]}


def test_local_patch_preserves_other_text_and_accepted_detail(job):
    result = r.apply_edits(job, raw([{"id": "E2", "replacement": ""}, {"id": "E1", "replacement": "主语已经恢复。"}]))
    assert result["text"] == "开头。主语已经恢复。明年修桥。末尾。"
    assert result["outside_targets_unchanged"] and result["accepted_details_unchanged"]
    assert result["human_after_review"] == "not_requested_or_received"
    for change in result["changes"]:
        assert result["text"][change["after_start"]:change["after_end"]] == change["after"]
        assert job["before"][change["before_start"]:change["before_end"]] == change["before"]


@pytest.mark.parametrize("edits", [
    [{"id": "E1", "replacement": ""}, {"id": "E2", "replacement": "新表达。"}],
    [{"id": "E1", "replacement": "换错了主语。"}, {"id": "E2", "replacement": "新表达。"}],
    [{"id": "E1", "replacement": "新表达。"}],
    [{"id": "E1", "replacement": "新表达。"}, {"id": "E1", "replacement": "另一个。"}],
    [{"id": "E1", "replacement": "新表达。"}, {"id": "E3", "replacement": "多余。"}],
    [{"id": "E1", "replacement": "长"*601}, {"id": "E2", "replacement": "新表达。"}],
])
def test_reject_incomplete_or_unbounded_repair(job, edits):
    with pytest.raises(Invalid):
        r.apply_edits(job, raw(edits))


def test_prompts_exclude_private_identifiers_and_no_reference_text(job):
    prompt = r.repair_prompt(job)
    assert "PRIVATE-" not in prompt
    assert set(json.loads(prompt)) == {"conditions", "text", "targets", "accepted_details_to_preserve"}


def test_semantic_protocol_keeps_failure_and_uncertainty(job):
    edits = [{"id": "E1", "resolved": "pass", "fidelity": "pass", "reason": "合成理由"},
             {"id": "E2", "resolved": "pass", "fidelity": "uncertain", "reason": "含义有歧义"}]
    assert r.parse_check(job, raw(edits))["all_pass"] is False
    edits[1]["fidelity"] = "pass"
    assert r.parse_check(job, raw(edits))["all_pass"] is True
    with pytest.raises(Invalid):
        r.parse_check(job, raw(edits[:1]))
    edits[1]["id"] = "E1"
    with pytest.raises(Invalid):
        r.parse_check(job, raw(edits))


def test_derivation_uses_actual_votes_and_protects_accepted_detail(job):
    draft = {"id": job["draft_id"], "source_id": job["source_id"], "family": job["family"],
             "conditions": job["conditions"], "conditions_sha256": digest(job["conditions"]),
             "text": job["before"], "text_sha256": job["before_sha256"], "issues": []}
    items = {}
    for target in job["targets"]:
        draft["issues"].append({"id": target["issue_id"], "kind": "expression" if target["allow_empty"] else "material",
                                "quote": target["original"], "start": target["start"], "end": target["end"],
                                "reason": target["issue_description"], "material_indices": [0]})
        items[target["issue_id"]] = {"decision": target["decision"], "note": "合成测试"}
    guard = job["protected"][0]
    draft["issues"].append({"id": "accepted", "kind": "material", "quote": guard["text"],
                            "start": guard["start"], "end": guard["end"], "reason": "合成测试", "material_indices": [0]})
    items["accepted"] = {"decision": "detail", "note": ""}
    bundle = {"drafts": [draft]}
    votes = {"schema": "essay-regeneration-check/1", "bundle_sha256": digest(bundle), "kind": "final",
             "reviewer": "AUTOMATED_TEST_NOT_HUMAN", "items": items, "draft_notes": {draft["id"]: ""}}
    jobs = r.derive_jobs(bundle, votes)
    assert len(jobs) == 1 and len(jobs[0]["targets"]) == 2
    assert jobs[0]["protected"] == job["protected"]
    overlap = deepcopy(bundle)
    overlap["drafts"][0]["issues"][-1].update({k: draft["issues"][0][k] for k in ("start", "end", "quote")})
    votes["bundle_sha256"] = digest(overlap)
    with pytest.raises(Invalid, match="overlaps"):
        r.derive_jobs(overlap, votes)
