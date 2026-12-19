from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from turingbench import expansion_intake as intake
from turingbench.io import Invalid, digest, read, sha256, write


@pytest.fixture
def case(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    catalog = read(repo / intake.COLLECTION / "catalog.json")
    write(tmp_path / intake.COLLECTION / "catalog.json", catalog)
    template = tmp_path / "scripts/expansion-revision.template.html"
    template.parent.mkdir()
    shutil.copyfile(repo / "scripts/expansion-revision.template.html", template)
    review = {"schema": "essay-expansion-review/1", "catalog_sha256": digest(catalog),
        "kind": "final", "exported_at": "2026-12-13T00:00:00Z", "reviewer": "SYNTHETIC_TEST_REVIEWER",
        "items": {r["id"]: {"quality": "good", "familiarity": "unseen", "fairness": "fair",
                             "scope": "complete", "note": ""} for r in catalog["records"]}}
    review["items"]["essay-004-city-memory"].update(fairness="revise", scope="issue", note="Synthetic fixture about metaphor and emotional intent.")
    review["items"]["essay-004-nanxiong-day"]["note"] = "Synthetic fixture separating instructions and facts."
    path = tmp_path / "synthetic-review.json"
    write(path, review)
    monkeypatch.setattr(intake, "PROPOSAL_REVIEW_SHA256", sha256(path))
    return tmp_path, path, catalog


def test_exact_intake_and_repeat_is_not_second_reader(case):
    root, path, _ = case
    receipt = intake.receive(root, path)
    assert intake.receive(root, path) == receipt
    assert (root / intake.RECEIPTS / sha256(path) / "original.json").read_bytes() == path.read_bytes()
    assert len(list((root / intake.RECEIPTS).glob("*/receipt.json"))) == 1
    report = intake.summary(root, receipt)
    assert report["reviewers"] == 1
    assert report["blind_source_trials"] == report["formal_accepted"] == 0
    assert "SYNTHETIC_TEST_REVIEWER" not in json.dumps(report)


def test_positive_choices_and_critical_note_both_survive(case):
    root, path, _ = case
    report = intake.summary(root, intake.receive(root, path))
    travel = next(r for r in report["rows"] if r["source_id"] == "essay-004-nanxiong-day")
    assert travel["submitted"]["fairness"] == "fair"
    assert travel["submitted"]["scope"] == "complete"
    assert travel["has_note"]
    assert travel["curator_action"] == "followup_needed"
    assert report["curator_counts"] == {"keep_current_conditions": 3, "followup_needed": 2}


def test_changed_answer_requires_explicit_correction(case):
    root, path, _ = case
    intake.receive(root, path)
    revised = read(path)
    revised["items"]["essay-004-waiting-dog"]["quality"] = "issue"
    write(path, revised)
    with pytest.raises(Invalid, match="Same reviewer"):
        intake.receive(root, path)
    assert len(list((root / intake.RECEIPTS).glob("*/receipt.json"))) == 1


def test_wrong_version_is_not_archived(case):
    root, path, _ = case
    review = read(path)
    review["catalog_sha256"] = "wrong"
    write(path, review)
    with pytest.raises(Invalid):
        intake.receive(root, path)
    assert not (root / intake.RECEIPTS).exists()


def test_conditions_are_new_version_and_scope_is_unresolved(case):
    root, path, catalog = case
    prior = sha256(root / intake.COLLECTION / "catalog.json")
    result = intake.build(root, intake.receive(root, path))
    proposal = read(root / intake.REVISION)
    assert result["proposed_revisions"] == 2
    assert sha256(root / intake.COLLECTION / "catalog.json") == prior
    assert len(proposal["unchanged_sources"]) == 3
    assert all(not r["human_approved"] and not r["length_change"] for r in proposal["records"])
    city, travel = proposal["records"]
    assert city["scope_needs_reconfirmation"]
    assert city["reference_scope"] == catalog["records"][1]["recipe"]
    assert "情绪与情感：" in city["conditions"]["material_scope"]
    assert "少年时" in city["conditions"]["materials"][7]
    assert "废墟" not in city["conditions"]["materials"][7]
    assert "不要求扩写成" not in travel["conditions"]["materials"][2]
    assert "不要混写" not in travel["conditions"]["materials"][4]
    assert "背景资料" in travel["conditions"]["material_scope"]
    assert proposal["required_new_generations_after_confirmation"] == 4
    assert result == intake.build(root, intake.receive(root, path))


def test_proposal_cannot_be_applied_to_unrelated_review(case, monkeypatch):
    root, path, _ = case
    report = intake.summary(root, intake.receive(root, path))
    monkeypatch.setattr(intake, "PROPOSAL_REVIEW_SHA256", "another-review")
    with pytest.raises(Invalid, match="bound"):
        intake.propose(root, report)


def test_revision_votes_are_bound_and_scope_change_needs_location(case):
    root, path, _ = case
    intake.build(root, intake.receive(root, path))
    proposal = read(root / intake.REVISION)
    vote = {"schema": "essay-expansion-revision-review/1", "proposal_sha256": digest(proposal),
            "kind": "final", "reviewer": "SYNTHETIC_TEST_REVIEWER", "items": {
                r["source_id"]: {"decision": "approve", "note": ""} for r in proposal["records"]}}
    target = root / "synthetic-revision.json"
    write(target, vote)
    assert len(intake.validate_revision(root, target)["items"]) == 2
    wrong = deepcopy(vote)
    wrong["proposal_sha256"] = "old"
    write(target, wrong)
    with pytest.raises(Invalid):
        intake.validate_revision(root, target)
    vote["items"]["essay-004-city-memory"]["decision"] = "scope_change"
    write(target, vote)
    with pytest.raises(Invalid, match="paragraph"):
        intake.validate_revision(root, target)
    vote["items"]["essay-004-city-memory"]["note"] = "Synthetic: stop before the last paragraph."
    write(target, vote)
    assert intake.validate_revision(root, target)["items"]["essay-004-city-memory"]["decision"] == "scope_change"
