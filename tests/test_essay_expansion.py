import json
from pathlib import Path

import pytest

from turingbench import essay_expansion as e
from turingbench.io import Invalid, digest, write


def test_counterbalance_per_source_and_model():
    ids = [f"source-{i}" for i in range(5)]
    packs = e.balanced_assignment(ids)
    assert len(packs) == 4
    for pack in packs:
        assert [p["source_id"] for p in pack["pairs"]] == ids
    for source in ids:
        pairs = [p for pack in packs for p in pack["pairs"] if p["source_id"] == source]
        assert {(p["family"], p["human_side"]) for p in pairs} == {
            (family, side) for family in ("deepseek", "claude") for side in ("A", "B")}


@pytest.mark.parametrize("sources,families", [(["a", "a"], ("deepseek", "claude")), (["a"], ("deepseek", "deepseek"))])
def test_counterbalance_rejects_duplicate_unit(sources, families):
    with pytest.raises(Invalid):
        e.balanced_assignment(sources, families)


def test_private_boundary(tmp_path):
    with pytest.raises(Invalid):
        e.private_path(tmp_path, tmp_path / "public/results.json")
    with pytest.raises(Invalid):
        e.private_path(tmp_path, tmp_path / "private/../../outside.json")
    assert e.private_path(tmp_path, tmp_path / "private/form.html").parent.name == "private"


def test_credentials_only_take_labeled_requested_entry(tmp_path, monkeypatch):
    monkeypatch.delenv("TURINGBENCH_SECOND_KEY", raising=False)
    p = tmp_path / "creds.txt"
    p.write_text("gemini： sk-gemini_fake\nclaude： sk-claude_fake\ndeepseek： sk-deepseek_fake\n", encoding="utf-8")
    e.load_credential(p)
    assert e.os.environ["TURINGBENCH_SECOND_KEY"] == "sk-claude_fake"
    p.write_text("claude: sk-one\nclaude: sk-two", encoding="utf-8")
    with pytest.raises(Invalid):
        e.load_credential(p)


@pytest.fixture
def review_fixture(tmp_path):
    catalog = {"records": [{"id": f"a-{i}"} for i in range(5)]}
    write(tmp_path / e.COLLECTION / "catalog.json", catalog)
    value = {"schema": "essay-expansion-review/1", "catalog_sha256": digest(catalog),
             "kind": "final", "reviewer": "test-reader", "items": {r["id"]: {
                 "quality": "good", "familiarity": "unseen", "fairness": "fair", "scope": "complete", "note": ""}
                 for r in catalog["records"]}}
    return tmp_path, value


def test_review_requires_current_version_and_explicit_votes(review_fixture):
    root, value = review_fixture
    p = root / "vote.json"
    write(p, value)
    assert len(e.validate_review(root, p)["items"]) == 5
    value["items"]["a-0"]["quality"] = ""
    write(p, value)
    with pytest.raises(Invalid):
        e.validate_review(root, p)


@pytest.mark.parametrize("change", ["version", "draft", "extra", "missing", "bad_type"])
def test_review_rejects_invalid_exports(review_fixture, change):
    root, value = review_fixture
    if change == "version": value["catalog_sha256"] = "old"
    if change == "draft": value["kind"] = "draft"
    if change == "extra": value["items"]["wrong-source"] = value["items"]["a-0"]
    if change == "missing": del value["items"]["a-0"]
    if change == "bad_type": value["items"]["a-0"]["quality"] = {}
    p = root / "bad.json"
    write(p, value)
    with pytest.raises(Invalid):
        e.validate_review(root, p)


def test_transport_failure_keeps_request_and_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "complete", lambda *args, **kwargs: (_ for _ in ()).throw(Invalid("transport failed")))
    p = e.Provider("anthropic", "https://api.deepseek.com", "NO_SUCH_KEY", "fake-model")
    result = e.call(tmp_path, "once", p, "system", "prompt", max_tokens=10, temperature=0)
    assert result["status"] == "error"
    assert (tmp_path / "once.request.json").exists()
    assert (tmp_path / "once.response.json").exists()
    with pytest.raises(FileExistsError):
        e.call(tmp_path, "once", p, "system", "prompt", max_tokens=10, temperature=0)


def test_malformed_q_is_not_repaired_or_scored_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "call", lambda *args, **kwargs: {
        "status": "returned", "text": '{"checks": {', "receipt": {"stop_reason": "end_turn"}})
    result = e.checked(tmp_path, "bad", None, {"quality_system": "x", "quality": {}},
                       {"materials": ["有人来过。"]}, "有人来过。")
    assert result["status"] == "invalid"
    assert "prediction" not in result


def test_controls_are_balanced_and_not_claimed_human_gold():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / e.COLLECTION / "controls.json").read_text(encoding="utf-8"))
    assert len(data["items"]) == 12
    assert sum(r["expected"] == "pass" for r in data["items"]) == 6
    assert all(r["label_origin"] == "assistant_authored_development_control" for r in data["items"])
