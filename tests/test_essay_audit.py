"""Audit failure boundaries; all responses in these tests are synthetic fixtures."""
import copy
import json
from pathlib import Path

import pytest

from turingbench import audit_api as api, audit_batch as batch, essay_audit as audit, essay_fact_check
from turingbench.essay_discriminator import frozen
from turingbench.io import Invalid, digest, read, write


def task():
    return {"mode": "quality", "conditions": {"materials": ["故事中开门的原因尚不清楚。"]},
            "text": "他推开了门，没人知道缘故。"}


def quality():
    return {"materials": [{"id": "M1", "status": "covered", "evidence": ["S0001"], "reason": "保留未知状态"}],
            "dimensions": {k: {"status": "pass", "evidence": [], "reason": "合成测试"}
                           for k in ("era", "pov", "coherence")}, "issues": []}


def issue(kind="certainty", severity="major"):
    return {"kind": kind, "severity": severity, "source_ids": ["M1"],
            "target_ids": ["S0001"], "reason": "把未知动机写成确定原因"}


def parse(raw, source=None):
    return audit.prediction(json.dumps(raw, ensure_ascii=False), source or task())


def profile():
    return {"id": "fixture", "family": "synthetic", "protocol": "responses", "base_url": "https://example.invalid/v1",
            "key_env": "TURINGBENCH_TEST_KEY", "model": "fixture-model", "strict_json": True, "effort": "high"}


def dataset(n=1):
    return {"schema": "essay-audit-dataset/1", "purpose": "development", "cases": [
        {"id": f"case-{i}", "source_group": f"group-{i}", "split": "train", "task": task(),
         "expectation": {"origin": "engineering_control", "status": "pass"}} for i in range(n)]}


def prepare(tmp_path, data=None, **kwargs):
    folder = tmp_path / "outputs/run"
    batch.prepare(data or dataset(), folder, [profile()], root=tmp_path, **kwargs)
    return folder


def fake_complete(profile, request, max_tokens):
    _, body = api.body_for(profile, request, max_tokens)
    return json.dumps(quality()), {"stop_reason": "completed", "requested_model": profile["model"],
        "response_model": "synthetic-fixture", "max_tokens": max_tokens,
        "provider_host": "example.invalid", "protocol": "responses", "body_sha256": digest(body),
        "prompt_sha256": digest({k: request[k] for k in ("system", "prompt")}), "usage": {}}


def test_evidence_is_extracted_from_actual_text_and_allowed_detail_is_not_defect():
    raw = quality()
    raw["issues"] = [{**issue("allowed_detail", "none"), "source_ids": [], "reason": "相容的动作细节"}]
    result = parse(raw)
    assert result["status"] == "pass"
    quote = result["issues"][0]["target_quotes"][0]
    assert task()["text"][quote["start"]:quote["end"]] == quote["text"]
    assert "score" not in result


@pytest.mark.parametrize("mutation", [
    lambda r: r["materials"].clear(),
    lambda r: r["materials"].append(copy.deepcopy(r["materials"][0])),
    lambda r: r["materials"][0].update(evidence=["S9999"]),
    lambda r: r["materials"][0].update(status="missing"),
    lambda r: r["materials"][0].update(evidence=["S0001", "S0001"]),
    lambda r: r["dimensions"]["era"].update(status="fail", evidence=[]),
    lambda r: r.update(overall="pass"),
    lambda r: r.update(issues=[issue("allowed_detail", "major")]),
    lambda r: r.update(issues=[issue("brief_gap", "major")]),
])
def test_protocol_errors_cannot_become_pass(mutation):
    raw = quality()
    mutation(raw)
    with pytest.raises(Invalid):
        parse(raw)


def test_missing_material_and_brief_gap_have_distinct_routes():
    raw = quality()
    raw["materials"][0].update(status="missing", evidence=[])
    assert parse(raw)["status"] == "defect"
    raw = quality()
    raw["issues"] = [issue("brief_gap", "uncertain")]
    result = parse(raw)
    assert result["status"] == "uncertain" and result["needs_review"]


def test_malformed_and_duplicate_json_are_not_repaired():
    for text in ('{"materials":[],"materials":[]}', '```json\n{}\n```', '{oops', 'null'):
        with pytest.raises(Invalid):
            audit.prediction(text, task())


def test_original_q3_prompt_is_unchanged_and_metadata_is_rejected():
    q = task()
    req = audit.request(q, "q3")
    assert req["system"] == essay_fact_check.SYSTEM
    assert req["prompt"] == essay_fact_check.prompt(q["conditions"], q["text"])
    assert req["schema"] is None
    for change in ({"label": "human"}, {"author": "某作者"}, {"reference_text": "隐藏参考"}):
        with pytest.raises(Invalid):
            audit.request({**q, **change})


def test_fidelity_checks_omission_and_never_scores_unknown_as_perfect():
    source = {"mode": "fidelity", "source": "只在十二例先导实验中有效。", "rewrite": "有效。"}
    missing = {**issue("omission", "major"), "source_ids": ["S0001"], "target_ids": []}
    result = parse({"coverage": "incomplete", "issues": [missing]}, source)
    assert result["status"] == "defect" and result["score"] == 2
    with pytest.raises(Invalid):
        parse({"coverage": "complete", "issues": [missing]}, source)
    result = parse({"coverage": "uncertain", "issues": [
        {**missing, "kind": "scope", "severity": "uncertain"}]}, source)
    assert result["score"] is None and result["status"] == "uncertain"
    with pytest.raises(Invalid):
        parse({"coverage": "incomplete", "issues": []}, source)
    with pytest.raises(Invalid):
        parse({"coverage": "complete", "issues": [{**missing, "kind": "allowed_detail", "severity": "none"}]}, source)


def test_brief_checks_use_reference_sentences_and_material_targets_separately():
    source = {"mode": "brief", "source": "没人知道他为什么出门。", "materials": ["他为了交易出门。"]}
    raw = {"materials": [{"id": "M1", "status": "contradicted", "evidence": ["S0001"], "reason": "动机被确定化"}],
           "issues": [{**issue(), "source_ids": ["S0001"], "target_ids": ["M1"]}]}
    assert parse(raw, source)["status"] == "defect"


def test_readability_uncertainty_and_nonzero_scores_require_evidence():
    source = {"mode": "readability", "text_A": "他开门。", "text_B": "门他开。"}
    raw = {"differences": [], "scores": {"R": 0, "O": 0, "G": 1}, "uncertainty": ""}
    with pytest.raises(Invalid):
        parse(raw, source)
    raw["differences"] = [{"dimension": "G", "better": "A", "severity": "minor", "evidence_A": ["S0001"],
                          "evidence_B": ["S0001"], "reason": "语序更自然"}]
    assert parse(raw, source)["status"] == "compared"
    raw["scores"]["R"] = None
    with pytest.raises(Invalid):
        parse(raw, source)
    raw["uncertainty"] = "节选上下文不足"
    assert parse(raw, source)["status"] == "uncertain"


def test_d_abstention_and_recognition_are_not_successful_source_decisions():
    source = {**task(), "mode": "discriminator"}
    assert parse({"p_ai": .5, "recognized": False, "evidence": []}, source)["status"] == "abstain"
    result = parse({"p_ai": .2, "recognized": True, "evidence": []}, source)
    assert result["status"] == "recognized" and not result["calibrated"]
    for probability in (True, -1, 1.1):
        with pytest.raises(Invalid):
            parse({"p_ai": probability, "recognized": False, "evidence": []}, source)
    with pytest.raises(Invalid):
        parse({"p_ai": .9, "recognized": False, "evidence": []}, source)


def test_native_request_contract_omits_incompatible_sampling_and_storage():
    p, req = profile(), audit.request(task())
    url, body = api.body_for(p, req, 4096)
    assert url == "https://example.invalid/v1/responses"
    assert body["store"] is False and "temperature" not in body and "max_tokens" not in body
    assert body["text"]["format"]["strict"]
    assert body["reasoning"] == {"effort": "high"}
    p["protocol"] = "messages"
    url, body = api.body_for(p, req, 4096)
    assert url == "https://example.invalid/v1/messages"
    assert body["output_config"]["format"]["schema"] == req["schema"]
    assert body["thinking"] == {"type": "adaptive"}


@pytest.mark.parametrize("base", ["http://example.invalid", "https://key@example.invalid", "https://example.invalid/?key=x"])
def test_provider_urls_cannot_contain_credentials(base):
    with pytest.raises(Invalid):
        api.validate_profile({**profile(), "base_url": base})


def test_freeze_rejects_test_leakage_group_overlap_and_insufficient_budget(tmp_path):
    data = dataset(2)
    data["cases"][0]["split"] = "test"
    with pytest.raises(Invalid):
        prepare(tmp_path, data)
    data = dataset(2)
    data["cases"][1].update(source_group="group-0", split="validation")
    with pytest.raises(Invalid):
        prepare(tmp_path, data)
    with pytest.raises(Invalid):
        prepare(tmp_path, dataset(2), max_calls=1)
    with pytest.raises(Invalid):
        batch.prepare(dataset(), tmp_path / "public", [profile()], root=tmp_path)
    with pytest.raises(Invalid):
        prepare(tmp_path, variants=["q3", "adapted"], strict_json=True)


def test_no_call_without_credentials_and_no_overwrite(tmp_path, monkeypatch):
    folder = prepare(tmp_path)
    monkeypatch.delenv("TURINGBENCH_TEST_KEY", raising=False)
    with pytest.raises(Invalid, match="Missing configured credentials"):
        batch.run(folder)
    assert not (folder / "started.json").exists()
    with pytest.raises(Invalid, match="already exists"):
        prepare(tmp_path)


def test_successful_run_can_be_replayed_and_tampered_results_rejected(tmp_path, monkeypatch):
    folder = prepare(tmp_path)
    monkeypatch.setenv("TURINGBENCH_TEST_KEY", "synthetic-test-only")
    calls = []
    def complete(p, req, tokens):
        assert not p["strict_json"]  # Held off for the prompt/model comparison.
        assert "engineering_control" not in req["prompt"] and "group-0" not in req["prompt"]
        calls.append(1)
        return fake_complete(p, req, tokens)
    monkeypatch.setattr(api, "complete", complete)
    report = batch.run(folder)
    assert report["valid_calls"] == report["attempted_calls"] == 1
    assert report == batch.report(folder) and len(calls) == 1
    assert not report["human_calibrated"] and not report["automatic_release_enabled"]
    with pytest.raises(Invalid, match="already started"):
        batch.run(folder)
    path = folder / "results/job-00001.json"
    envelope = read(path)
    envelope["data"]["prediction"]["status"] = "defect"
    envelope["sha256"] = digest(envelope["data"])
    write(path, envelope)
    with pytest.raises(Invalid, match="replayed"):
        batch.report(folder)


def test_consecutive_failures_stop_without_retry_and_keep_planned_denominator(tmp_path, monkeypatch):
    folder = prepare(tmp_path, dataset(5))
    monkeypatch.setenv("TURINGBENCH_TEST_KEY", "synthetic-test-only")
    calls = []
    def fail(*args):
        calls.append(1)
        raise Invalid("Synthetic transport failure")
    monkeypatch.setattr(api, "complete", fail)
    report = batch.run(folder)
    assert len(calls) == 3 and report["planned_calls"] == 5 and report["valid_calls"] == 0
    bucket = report["by_configuration"]["fixture/adapted/quality"]
    assert bucket["statuses"] == {"transport_failure": 3, "not_run": 2}
    assert bucket["engineering_expected"] == 5 and bucket["engineering_matched"] == 0


def test_readability_swaps_both_orders_without_doubling_independent_cases(tmp_path, monkeypatch):
    data = dataset()
    data["cases"][0].update(task={"mode": "readability", "text_A": "甲很顺。", "text_B": "乙费解。"}, expectation=None)
    folder = prepare(tmp_path, data)
    jobs = frozen(folder / "jobs.json")
    assert len(jobs) == 2 and jobs[0]["task"]["text_A"] == jobs[1]["task"]["text_B"]
    monkeypatch.setenv("TURINGBENCH_TEST_KEY", "synthetic-test-only")
    def complete(p, req, tokens):
        first = json.loads(req["prompt"])["text_A"]["S0001"] == "甲很顺。"
        raw = {"differences": [{"dimension": "R", "better": "A" if first else "B", "severity": "major",
            "evidence_A": ["S0001"], "evidence_B": ["S0001"], "reason": "测试用比较"}],
            "scores": {"R": 1 if first else -1, "O": 0, "G": 0}, "uncertainty": ""}
        _, receipt = fake_complete(p, req, tokens)
        return json.dumps(raw), receipt
    monkeypatch.setattr(api, "complete", complete)
    report = batch.run(folder)
    assert report["readability_order_check"] == {"planned_pairs": 1, "both_valid": 1, "exactly_consistent": 1}
    assert report["by_configuration"]["fixture/adapted/readability"]["cases"] == 1


def test_request_body_digest_changes_with_schema_and_keeps_prompt_fixed():
    req = audit.request(task())
    p = profile()
    _, strict = api.body_for(p, req, 4096)
    _, plain = api.body_for({**p, "strict_json": False}, req, 4096)
    assert strict["input"] == plain["input"] and digest(strict) != digest(plain)


@pytest.mark.parametrize("status,content", [
    ("completed", [{"type": "output_text", "text": "{}"}]),
    ("incomplete", [{"type": "output_text", "text": "{"}]),
    ("completed", [{"type": "refusal", "refusal": "fixture"}]),
])
def test_native_responses_retain_incomplete_and_refusal_receipts(monkeypatch, status, content):
    import io
    monkeypatch.setenv("TURINGBENCH_TEST_KEY", "synthetic-test-key-no-real-credential")
    result = {"model": "synthetic-fixture", "status": status, "output": [{"type": "message", "content": content}]}
    class Opener:
        def open(self, req, timeout):
            assert req.full_url == "https://example.invalid/v1/responses"
            assert timeout <= 60
            return io.BytesIO(json.dumps(result).encode())
    monkeypatch.setattr(api.urllib.request, "build_opener", lambda *args: Opener())
    _, receipt = api.complete(profile(), audit.request(task()), 4096)
    assert receipt["stop_reason"] == ("refusal" if content[0]["type"] == "refusal" else status)


def test_reflected_credentials_are_not_saved_or_reported(monkeypatch):
    import io
    secret = "synthetic-reflection-test-secret"
    monkeypatch.setenv("TURINGBENCH_TEST_KEY", secret)
    class Opener:
        def open(self, req, timeout):
            return io.BytesIO(json.dumps({"error": secret}).encode())
    monkeypatch.setattr(api.urllib.request, "build_opener", lambda *args: Opener())
    with pytest.raises(Invalid) as exc:
        api.complete(profile(), audit.request(task()), 4096)
    assert secret not in str(exc.value)


def test_credential_file_requires_explicit_matching_label(tmp_path, monkeypatch, capsys):
    import runpy
    load = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/essay_audit.py"))["load_credential"]
    folder = prepare(tmp_path)
    token_file = tmp_path / "credentials.txt"
    token_file.write_text("claude：sk-fixture-other-model\ncodex：sk-fixture-selected-model\n", encoding="utf-8")
    monkeypatch.delenv("TURINGBENCH_TEST_KEY", raising=False)
    load(token_file, "codex", "fixture", folder)
    import os
    assert os.environ["TURINGBENCH_TEST_KEY"] == "sk-fixture-selected-model"
    assert capsys.readouterr().out == ""
    token_file.write_text("claude：sk-fixture-other-model\n", encoding="utf-8")
    with pytest.raises(Invalid, match="exactly one"):
        load(token_file, "codex", "fixture", folder)


def test_length_metadata_cannot_smuggle_source_labels_into_prompt():
    q = task()
    q["conditions"]["length"] = {"minimum": 1, "maximum": 100, "true_label": "human"}
    with pytest.raises(Invalid):
        audit.request(q)
