"""Synthetic receipts below exercise intake, never supply project human votes."""
from copy import deepcopy
import json

import pytest

from turingbench import audit_calibration as c, audit_controls, audit_batch, audit_api, essay_audit as q
from turingbench.essay_discriminator import frozen
from turingbench.io import Invalid, digest, write


def dataset():
    return {"schema": "essay-audit-dataset/1", "purpose": "calibration_pilot", "cases": [
        {"id": "anonymous-case", "source_group": "hidden-author", "split": "train", "expectation": None,
         "task": {"mode": "quality", "conditions": {"materials": ["我不知道来客的目的。"]}, "text": "我不知道他为何而来。"}}]}


@pytest.fixture
def package(tmp_path):
    folder = tmp_path / "private/calibration"
    c.prepare(dataset(), folder, {"author": "hidden-author", "true_label": "generated"}, root=tmp_path)
    return folder


def vote(folder, slot="reviewer-a", reviewer="person-a", outcome="pass"):
    packet = frozen(folder / (slot + ".packet.json"))
    answer = {"axes": {k: "pass" for k in c.AXES}, "severity": "none", "findings": []}
    if outcome != "pass":
        answer["axes"]["factuality"] = "uncertain" if outcome == "uncertain" else "fail"
        answer["severity"] = "uncertain" if outcome == "uncertain" else "major"
        answer["findings"] = [{"axis": "factuality", "source_ids": ["M1"], "target_ids": ["S0001"], "note": "synthetic test opinion"}]
    return {"schema": "essay-audit-human-review/1", "packet_sha256": digest(packet), "slot": slot,
            "reviewer_id": reviewer, "status": "final", "independent": True, "unassisted": True,
            "seen_model_verdicts": False, "answers": {packet["items"][0]["id"]: answer}}


def submit(package, review, name="vote.json", **kwargs):
    source = package.parent / name
    write(source, review)
    return c.receive(package, source, root=package.parents[1], **kwargs)


def test_packets_do_not_expose_expected_source_or_other_judge(package):
    a, b = (frozen(package / (slot + ".packet.json")) for slot in ("reviewer-a", "reviewer-b"))
    assert a["items"][0]["id"] != b["items"][0]["id"]
    raw = json.dumps(a)
    for hidden in ("hidden-author", "anonymous-case", "true_label", "expectation", "prediction"):
        assert hidden not in raw
    assert c.report(package)["resolved_human_labels"] == 0
    assert not c.report(package)["automatic_release_enabled"]


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(status="draft"),
    lambda r: r.update(packet_sha256="0"*64),
    lambda r: r.update(independent=None),
    lambda r: r.update(answers={}),
    lambda r: r["answers"].update({"unplanned-item": next(iter(r["answers"].values()))}),
    lambda r: next(iter(r["answers"].values()))["axes"].update(coverage=""),
    lambda r: next(iter(r["answers"].values())).update(severity="major"),
])
def test_invalid_or_blank_votes_cannot_become_gold(package, mutate):
    review = vote(package)
    mutate(review)
    with pytest.raises(Invalid):
        submit(package, review)
    assert not list((package / "intake").glob("*/receipt.json"))


def test_duplicate_and_correction_do_not_add_people(package):
    first = vote(package)
    rec = submit(package, first)
    assert submit(package, first)["duplicate"]
    revised = vote(package, outcome="uncertain")
    with pytest.raises(Invalid, match="correction"):
        submit(package, revised, "new.json")
    result = submit(package, revised, "new.json", supersedes=rec["receipt_sha256"])
    assert result["new_reviewers"] == 0
    assert c.report(package)["human_review"]["current_reviewers"] == 1
    assert c.report(package)["human_review"]["submissions_including_corrections"] == 2


def test_same_person_cannot_fill_both_independent_slots(package):
    submit(package, vote(package, reviewer=" Person-A "))
    with pytest.raises(Invalid):
        submit(package, vote(package, "reviewer-b", "person-a"), "b.json")


def test_model_exposed_vote_is_preserved_but_not_gold(package):
    a = vote(package)
    a["seen_model_verdicts"] = True
    assert not submit(package, a)["eligible"]
    submit(package, vote(package, "reviewer-b", "b"), "b.json")
    report = c.report(package)
    assert report["human_review"]["current_reviewers"] == 2
    assert report["human_review"]["eligible_reviewers"] == 1
    assert report["resolved_human_labels"] == 0


def test_pair_disagreement_waits_for_distinct_third_human(package):
    submit(package, vote(package))
    submit(package, vote(package, "reviewer-b", "b", "defect"), "b.json")
    assert c.report(package)["resolved_human_labels"] == 0
    c.make_packet(package, "adjudicator", root=package.parents[1])
    submit(package, vote(package, "adjudicator", "third", "uncertain"), "c.json")
    assert c.report(package)["resolved_human_labels"] == 0
    rec = next(r for r in c.submissions(package)[1] if r["validated"]["slot"] == "adjudicator")
    submit(package, vote(package, "adjudicator", "third", "defect"), "c2.json", supersedes=rec["original_sha256"])
    assert c.report(package)["resolved_human_labels"] == 1
    assert not c.report(package)["automatic_release_enabled"]


def test_unknown_evidence_and_original_tampering_fail(package):
    r = vote(package, outcome="defect")
    next(iter(r["answers"].values()))["findings"][0]["target_ids"] = ["S9999"]
    with pytest.raises(Invalid):
        submit(package, r)
    rec = submit(package, vote(package))
    raw = package / "intake" / rec["receipt_sha256"] / "original.json"
    raw.write_text(raw.read_text(encoding="utf-8")+" ", encoding="utf-8")
    with pytest.raises(Invalid, match="changed"):
        c.report(package)


def test_dispute_is_scoped_to_the_exact_third_receipt(package):
    first = submit(package, vote(package))
    submit(package, vote(package, "reviewer-b", "b", "defect"), "b.json")
    root = package.parents[1]
    c.make_packet(package, "adjudicator", root=root)
    third = submit(package, vote(package, "adjudicator", "third"), "third.json")
    assert c.report(package)["gold_statuses"] == {"pass": 1}
    with pytest.raises(Invalid, match="adjudicator"):
        c.flag_adjudication(package, first["receipt_sha256"], "wrong slot", root=root)
    receipt = third["receipt_sha256"]
    result = c.flag_adjudication(package, receipt, "reported error", root=root)
    assert result == c.flag_adjudication(package, receipt, "reported error", root=root)
    assert c.report(package)["resolved_human_labels"] == 0
    assert c.report(package)["human_review"]["held_adjudications"] == 1
    assert len(c.submissions(package)[0]) == 3
    submit(package, vote(package, "adjudicator", "third", "defect"), "updated.json", supersedes=receipt)
    assert c.report(package)["gold_statuses"] == {"defect": 1}
    assert c.report(package)["human_review"]["held_adjudications"] == 0


def test_omission_evidence_may_only_anchor_required_material(package):
    r = vote(package, outcome="defect")
    answer = next(iter(r["answers"].values()))
    answer["axes"] = {"coverage": "fail", "factuality": "pass", "expression": "pass"}
    answer["findings"][0].update(axis="coverage", target_ids=[])
    submit(package, r)


def test_binomial_bounds_are_exact_and_zero_denominator_is_unknown():
    assert c.binomial_upper(0, 0) is None
    assert c.binomial_upper(0, 100) == pytest.approx(.0295130496)
    assert c.binomial_upper(0, 299) < .01 < c.binomial_upper(0, 298)
    assert c.binomial_upper(1, 10) == pytest.approx(.3941633024)
    assert c.binomial_upper(10, 10) == 1
    with pytest.raises(Invalid):
        c.binomial_upper(True, 10)


def test_single_factor_dataset_preserves_other_inputs():
    data, manifest = audit_controls.build()
    audit_batch.validate_dataset(data)
    assert len(data["cases"]) == 40 and len({c["source_group"] for c in data["cases"]}) == 10
    cases = {v["id"]: v for v in data["cases"]}
    for row in manifest["cases"]:
        if row["before"] is None:
            continue
        base = deepcopy(cases[row["base_case"]]["task"])
        field = "text" if base["mode"] == "quality" else "rewrite"
        assert base[field].count(row["before"]) == 1
        base[field] = base[field].replace(row["before"], row["after"], 1)
        assert cases[row["case_id"]]["task"] == base
    assert manifest["independent_human_labels"] == 0


def quality_result():
    return {"materials": [{"id": "M1", "status": "missing", "evidence": [], "reason": "未使用背景"}],
            "dimensions": {k: {"status": "pass", "evidence": [], "reason": "符合"} for k in ("era", "pov", "coherence")}, "issues": []}


def test_optional_background_omission_is_separate_from_contradiction():
    task = {"mode": "quality", "conditions": {"materials": ["桥有三个孔。"],
            "material_rules": [{"id": "M1", "role": "background", "required": False}]}, "text": "我看着桥上的灯。"}
    r = quality_result()
    assert q.prediction(json.dumps(r), task)["status"] == "pass"
    assert q.prediction(json.dumps(r), task)["coverage"]["optional_not_fully_used"] == 1
    r["materials"][0].update(status="contradicted", evidence=["S0001"])
    assert q.prediction(json.dumps(r), task)["status"] == "defect"
    r = quality_result()
    r["issues"] = [{"kind": "omission", "severity": "major", "source_ids": ["M1"], "target_ids": [], "reason": "无关背景"}]
    with pytest.raises(Invalid, match="optional"):
        q.prediction(json.dumps(r), task)
    with pytest.raises(Invalid, match="Historical"):
        q.request(task, "q3")


@pytest.mark.parametrize("rules", [None, [], [{"id": "M2", "role": "fact", "required": True}],
                                     [{"id": "M1", "role": "fact", "required": "yes"}],
                                     [{"id": "M1", "role": "fact", "required": True, "true_label": "human"}]])
def test_material_rules_are_strict(rules):
    task = dataset()["cases"][0]["task"]
    task["conditions"]["material_rules"] = rules
    with pytest.raises(Invalid):
        q.request(task)


def test_planned_judge_failure_routes_to_human_and_stays_in_denominator(package, monkeypatch):
    submit(package, vote(package))
    submit(package, vote(package, "reviewer-b", "b"), "b.json")
    p = {"id": "fixture-one", "family": "synthetic", "protocol": "responses", "base_url": "https://example.invalid/v1",
         "key_env": "TURINGBENCH_CALIBRATION_TEST", "model": "fixture-model", "strict_json": True, "effort": "high"}
    profiles = [p, {**p, "id": "fixture-two"}]
    run = package.parents[1] / "outputs/run"
    audit_batch.prepare(dataset(), run, profiles, root=package.parents[1])
    monkeypatch.setenv(p["key_env"], "synthetic-only")
    def complete(profile, request, max_tokens):
        if profile["id"] == "fixture-two":
            raise Invalid("Synthetic transport failure")
        raw = quality_result()
        raw["materials"][0].update(status="covered", evidence=["S0001"])
        _, body = audit_api.body_for(profile, request, max_tokens)
        return json.dumps(raw), {"stop_reason": "completed", "requested_model": profile["model"],
            "response_model": "fixture", "max_tokens": max_tokens, "provider_host": "example.invalid",
            "protocol": "responses", "body_sha256": digest(body),
            "prompt_sha256": digest({k: request[k] for k in ("system", "prompt")}), "usage": {}}
    monkeypatch.setattr(audit_api, "complete", complete)
    audit_batch.run(run)
    result = c.report(package, run)
    assert result["metrics"]["automation_coverage"] == 0
    assert result["metrics"]["failed_or_missing_cases"] == 1
    assert result["metrics"]["serious_errors_among_auto_candidates"]["one_sided_95_upper"] is None
    assert result["gate_checks"]["automation_coverage"]["status"] == "not_met"
    assert not result["case_comparisons_complete"]
    assert not result["metrics_complete"]
    assert not result["automatic_release_enabled"]


def test_correlated_variants_cannot_produce_binomial_safety_bound(tmp_path, monkeypatch):
    data = dataset()
    another = deepcopy(data["cases"][0]);another["id"] = "same-work-variant"
    data["cases"].append(another)
    folder = tmp_path / "private/correlated"
    c.prepare(data, folder, root=tmp_path)
    labels = {row["id"]: {"status": "pass", "severity": "none"} for row in data["cases"]}
    monkeypatch.setattr(c, "gold", lambda folder: (labels, {}))
    monkeypatch.setattr(c, "routes_from_run", lambda folder, run: (
        {i: {"auto_candidate": True, "defect_flag": False, "failed_or_missing": False} for i in labels}, "fixture"))
    result = c.report(folder, "synthetic-run")
    assert result["metrics"]["serious_errors_among_auto_candidates"]["rate"] == 0
    assert result["metrics"]["serious_errors_among_auto_candidates"]["one_sided_95_upper"] is None
    assert result["gate_checks"]["approved_serious_error_bound"]["status"] == "pending"
    assert result["case_comparisons_complete"] and not result["metrics_complete"]
    assert result["metrics"]["serious_defect_escape"]["rate"] is None
    assert not any("unresolved cases" in task for task in result["remaining"])
