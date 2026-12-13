from copy import deepcopy

import pytest

from turingbench import regeneration_review as r
from turingbench.io import Invalid, digest, read, write


@pytest.fixture
def case(tmp_path):
    bundle = {"schema": "essay-regenerated-reading/1", "method": "unblinded_generated_content_checks", "drafts": [
        {"id": "synthetic-draft", "issues": [{"id": "fact-1", "kind": "material"}, {"id": "style-1", "kind": "expression"}]}]}
    data = {"schema": "essay-regeneration-check/1", "bundle_sha256": digest(bundle), "kind": "partial",
            "reviewer": "AUTOMATED_TEST_NOT_HUMAN", "items": {"fact-1": {"decision": "detail", "note": ""},
                                                              "style-1": {"decision": "", "note": ""}},
            "draft_notes": {"synthetic-draft": ""}}
    path = tmp_path / "synthetic.json"
    write(tmp_path / r.BUNDLE, bundle)
    write(path, data)
    return tmp_path, path, bundle, data


def test_version_guard_and_partial_are_not_complete_approval(case):
    _, _, bundle, data = case
    assert r.validate(bundle, data) == {"answered_issues": 1, "total_issues": 2}
    wrong = deepcopy(data)
    wrong["bundle_sha256"] = "old"
    with pytest.raises(Invalid, match="different draft"):
        r.validate(bundle, wrong)
    data["kind"] = "final"
    with pytest.raises(Invalid, match="all listed issues"):
        r.validate(bundle, data)
    data["items"]["style-1"]["decision"] = "deviation"
    with pytest.raises(Invalid, match="Invalid content"):
        r.validate(bundle, data)


def test_draft_and_empty_forms_are_not_human_submissions(case):
    root, path, bundle, data = case
    data["kind"] = "draft"
    write(path, data)
    with pytest.raises(Invalid, match="actual partial/final"):
        r.receive(root, path)
    data["kind"] = "partial"
    data["items"]["fact-1"]["decision"] = ""
    with pytest.raises(Invalid, match="Empty work"):
        r.validate(bundle, data)
    assert not (root / r.RECEIPTS).exists()


def test_partial_then_final_is_one_reviewer_with_preserved_originals(case):
    root, path, _, data = case
    first = r.receive(root, path)
    assert r.receive(root, path)["duplicate"]
    data["kind"] = "final"
    data["items"]["style-1"]["decision"] = "awkward"
    write(path, data)
    second = r.receive(root, path)
    assert second["answered_issues"] == 2 and second["source_blind_trials"] == 0
    assert not second["whole_draft_acceptance_inferred"]
    from turingbench.essay_discriminator import frozen
    receipt = frozen(root / r.RECEIPTS / second["original_sha256"] / "receipt.json")
    assert receipt["supersedes"] == first["original_sha256"]
    assert len(list((root / r.RECEIPTS).glob("*/original.json"))) == 2


def test_changed_answer_requires_explicit_versioned_correction(case):
    root, path, _, data = case
    first = r.receive(root, path)
    data["items"]["fact-1"]["decision"] = "deviation"
    write(path, data)
    with pytest.raises(Invalid, match="explicit correction"):
        r.receive(root, path)
    r.receive(root, path, supersedes=first["original_sha256"])
    assert len(list((root / r.RECEIPTS).glob("*/original.json"))) == 2


def test_issue_evidence_binds_to_exact_occurrence():
    draft = {"id": "synthetic", "text": "一句话。另一句话。一句话。", "conditions": {"materials": ["测试素材。"]}, "issues": []}
    with pytest.raises(Invalid, match="exact occurrence"):
        r.add_issue(draft, "material", "一句话。", "合成测试", [0], "assistant_curator", "x")
    r.add_issue(draft, "material", "一句话。", "合成测试", [0], "assistant_curator", "x", 9)
    issue = draft["issues"][0]
    assert draft["text"][issue["start"]:issue["end"]] == issue["quote"]
    with pytest.raises(Invalid, match="offset"):
        r.add_issue(draft, "material", "一句话。", "合成测试", [0], "assistant_curator", "y", 1)
