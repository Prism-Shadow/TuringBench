from copy import deepcopy
from pathlib import Path
import shutil

import pytest

from turingbench import expansion_followup as f, essay_revision as r
from turingbench.essay_discriminator import immutable
from turingbench.io import Invalid, digest, read, sha256, write


@pytest.fixture
def case(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    for path in (f.REVISION, f.PUBLIC / "human-review-001.json"):
        write(tmp_path / path, read(repo / path))
    template = tmp_path / "scripts/expansion-revision.template.html"
    template.parent.mkdir()
    shutil.copyfile(repo / "scripts/expansion-revision.template.html", template)
    parent = read(tmp_path / f.PUBLIC / "human-review-001.json")
    immutable(tmp_path / "outputs/essay-paired-004/human-reviews" / parent["private_original_sha256"] / "receipt.json",
              {"reviewer": "SYNTHETIC_TEST_REVIEWER"})
    proposal = read(tmp_path / f.REVISION)
    review = {"schema": "essay-expansion-revision-review/1", "proposal_sha256": digest(proposal),
              "kind": "final", "reviewer": "SYNTHETIC_TEST_REVIEWER", "items": {
                  "essay-004-city-memory": {"decision": "revise", "note": "Synthetic feedback: keep emotions in materials."},
                  "essay-004-nanxiong-day": {"decision": "approve", "note": ""}}}
    path = tmp_path / "synthetic-review.json"
    write(path, review)
    monkeypatch.setattr(f, "FEEDBACK_SHA256", sha256(path))
    return tmp_path, path, proposal


def test_receive_exact_revision_once_and_preserve_choices(case):
    root, path, _ = case
    receipt = f.receive(root, path)
    assert f.receive(root, path) == receipt
    assert (root / f.RECEIPTS / sha256(path) / "original.json").read_bytes() == path.read_bytes()
    result = f.summary(root, receipt)
    assert result["approved_conditions"] == result["pending_conditions"] == 1
    assert result["rows"][0]["submitted_decision"] == "revise"
    assert result["new_reviewers_added_to_collection"] == result["blind_source_trials"] == result["formal_accepted"] == 0
    assert "SYNTHETIC_TEST_REVIEWER" not in str(result)


def test_version_change_and_same_reviewer_correction_cannot_slip_through(case):
    root, path, _ = case
    f.receive(root, path)
    data = read(path)
    data["items"]["essay-004-city-memory"]["decision"] = "approve"
    write(path, data)
    with pytest.raises(Invalid, match="Same reviewer"):
        f.receive(root, path)
    data["proposal_sha256"] = "wrong"
    write(path, data)
    with pytest.raises(Invalid, match="exact proposal"):
        f.receive(root, path)
    assert len(list((root / f.RECEIPTS).glob("*/receipt.json"))) == 1


def test_next_conditions_only_restore_emotions_and_keep_scope_unresolved(case):
    root, path, parent = case
    before = sha256(root / f.REVISION)
    result = f.build(root, f.receive(root, path))
    proposal = read(root / f.NEXT)
    assert len(proposal["records"]) == 1
    row = proposal["records"][0]
    assert "忧伤，也珍惜相守" in row["conditions"]["materials"][0]
    assert "既厌倦又感到安定" in row["conditions"]["materials"][1]
    assert row["conditions"]["materials"][2:] == parent["records"][0]["conditions"]["materials"][2:]
    assert row["scope_needs_reconfirmation"] and not row["human_approved"]
    assert row["conditions"]["length"] == parent["records"][0]["conditions"]["length"]
    assert proposal["already_approved_sources"] == ["essay-004-nanxiong-day"]
    assert sha256(root / f.REVISION) == before
    assert result == f.build(root, f.receive(root, path))


def test_approval_is_exact_and_notes_block_automatic_release(case):
    _, path, proposal = case
    review = read(path)
    rows = r.approved_records(proposal, review)
    assert [row["source_id"] for row in rows] == ["essay-004-nanxiong-day"]
    review["items"]["essay-004-nanxiong-day"]["note"] = "Synthetic request to change a material."
    with pytest.raises(Invalid, match="No unqualified approvals"):
        r.approved_records(proposal, review)
    review["proposal_sha256"] = "wrong"
    with pytest.raises(Invalid, match="exact proposal"):
        r.approved_records(proposal, review)


def test_generator_never_sees_author_or_reference_and_stops_after_two_edits(case):
    _, _, proposal = case
    record = deepcopy(proposal["records"][1])
    calls = []
    def fake(ident, system, prompt, edit):
        calls.append((ident, system, prompt))
        assert record["author"] not in prompt and record["source_url"] not in prompt
        assert record["reference_sha256"] not in prompt
        return {"status": "returned", "text": "河边风吹过。", "receipt": {"stop_reason": "end_turn"}}
    result = r.generation_result(record, "deepseek", {"generation": {"max_length_edits": 2}}, fake)
    assert len(calls) == 3
    assert len(result["revisions"]) == 2
    assert not result["objective"]["passed"]


def test_failed_generation_does_not_retry(case):
    _, _, proposal = case
    calls = []
    def fake(*args):
        calls.append(args)
        return {"status": "error", "text": None, "receipt": None}
    result = r.generation_result(proposal["records"][1], "deepseek", {"generation": {"max_length_edits": 2}}, fake)
    assert len(calls) == 1 and result["status"] == "invalid" and not result["revisions"]


def test_partial_draft_is_not_a_complete_work(case):
    _, _, proposal = case
    def fake(*args):
        return {"status": "returned", "text": "没写完。", "receipt": {"stop_reason": "max_tokens"}}
    result = r.generation_result(proposal["records"][1], "deepseek", {"generation": {"max_length_edits": 2}}, fake)
    assert result["status"] == "invalid" and not result["objective"]["passed"]


def next_approval(case):
    root, path, _ = case
    f.build(root, f.receive(root, path))
    proposal = read(root / f.NEXT)
    next_path = root / "synthetic-next.json"
    write(next_path, {"schema": "essay-expansion-revision-review/1", "proposal_sha256": digest(proposal),
                     "kind": "final", "reviewer": "SYNTHETIC_TEST_REVIEWER",
                     "items": {"essay-004-city-memory": {"decision": "approve", "note": ""}}})
    return root, next_path, proposal


def test_confirm_last_work_preserves_proposal_and_reader_count(case):
    root, path, proposal = next_approval(case)
    old = sha256(root / f.NEXT)
    result = f.confirm_next(root, path)
    assert result["approved_conditions"] == 1 and result["pending_conditions"] == result["new_reviewers"] == 0
    assert f.confirm_next(root, path) == result
    report = read(root / f.PUBLIC / "human-review-003.json")
    assert report["review_id"] == "expansion-004-revision-002"
    assert report["rows"][0]["conditions_and_scope_approved"]
    assert sha256(root / f.NEXT) == old and not proposal["records"][0]["human_approved"]


def test_generalized_regeneration_binds_actual_vote_and_conditions(case):
    from turingbench import approved_regeneration as a
    root, path, _ = next_approval(case)
    f.confirm_next(root, path)
    report_path = root / f.PUBLIC / "human-review-003.json"
    _, report, records = a.approved_input(root, root / f.NEXT, report_path)
    assert [row["source_id"] for row in records] == ["essay-004-city-memory"]
    report["rows"][0]["conditions_sha256"] = "changed"
    write(report_path, report)
    with pytest.raises(Invalid, match="content hash"):
        a.approved_input(root, root / f.NEXT, report_path)


def test_comment_on_approval_is_received_without_automatic_generation(case):
    from turingbench import approved_regeneration as a
    root, path, _ = next_approval(case)
    vote = read(path)
    vote["items"]["essay-004-city-memory"]["note"] = "Synthetic: change the final material first."
    write(path, vote)
    result = f.confirm_next(root, path)
    assert result["pending_conditions"] == 1
    with pytest.raises(Invalid, match="No unqualified approvals"):
        a.approved_input(root, root / f.NEXT, root / f.PUBLIC / "human-review-003.json")


def test_explicit_budget_must_match_released_set(case, monkeypatch):
    from turingbench import approved_regeneration as a
    root, path, _ = next_approval(case)
    f.confirm_next(root, path)
    monkeypatch.setattr(a.e, "opened", lambda root: (None, {}, None))
    output = root / "outputs/synthetic-run"
    with pytest.raises(Invalid, match="ceiling must be 8"):
        a.prepare(root, output, root / f.NEXT, root / f.PUBLIC / "human-review-003.json", root / "unused-executable", 9)
    assert not output.exists()
