import copy
from pathlib import Path
import pytest
from turingbench import blind, diagnostics, protocol, quality, scoring
from turingbench.io import Invalid, digest, loads, local_file, read, write
from conftest import make_artifact


def pair_at(tmp_path, brief, slot="A"):
    c = make_artifact(tmp_path / "candidate", brief)
    r = make_artifact(tmp_path / "reference", brief, content="Mara put down the radio. Outside, the rain had stopped.")
    pair = blind.build(brief, c, r, tmp_path / "public", tmp_path / "secret.json", candidate_slot=slot, fixture=True)
    return pair, read(tmp_path / "secret.json"), tmp_path / "public"


def votes_for(pair, slot="A", q=.9):
    return [{"pair_sha256": digest(pair), "rater_id": f"rater-{i}", "kind": "human",
             "judge_version": "fixture-panel", "winner": slot, "quality": {"A": q, "B": q},
             "confidence": .8, "diagnostics": []} for i in range(3)]


def test_blinding_and_position_invariance(tmp_path, brief):
    scores = []
    for slot in ("A", "B"):
        pair, private, root = pair_at(tmp_path / slot, brief, slot)
        public_text = (root / "pair.json").read_text() + (root / "index.html").read_text()
        assert "candidate_slot" not in public_text
        assert "test-fixture" not in public_text
        result = scoring.score(pair, private, votes_for(pair, slot), root, {"passed": True}, panel="human")
        scores.append(result["reward"])
    assert scores == [1, 1]


def test_fixtures_cannot_be_official_references(tmp_path, brief):
    c = make_artifact(tmp_path / "candidate", brief, "model")
    r = make_artifact(tmp_path / "reference", brief)
    with pytest.raises(Invalid, match="human artifact"):
        blind.build(brief, c, r, tmp_path / "public", tmp_path / "private.json")


def test_no_private_mapping_in_bundle(tmp_path, brief):
    c = make_artifact(tmp_path / "candidate", brief)
    with pytest.raises(Invalid, match="inside the public"):
        blind.build(brief, c, c, tmp_path / "public", tmp_path / "public" / "key.json", fixture=True)


def test_changed_evidence_and_duplicate_raters_rejected(tmp_path, brief):
    pair, private, root = pair_at(tmp_path, brief)
    votes = votes_for(pair)
    with pytest.raises(Invalid, match="Duplicate rater"):
        scoring.score(pair, private, votes + [votes[0]], root, {"passed": True}, panel="human")
    (root / pair["slots"]["A"]["assets"][0]["path"]).write_text("tampered", encoding="utf-8")
    with pytest.raises(Invalid, match="checksum"):
        scoring.score(pair, private, votes, root, {"passed": True}, panel="human")


def test_quality_gate_does_not_reward_wrong_but_human_sounding(tmp_path, brief):
    pair, private, root = pair_at(tmp_path, brief)
    lowq = scoring.score(pair, private, votes_for(pair, q=.3), root, {"passed": True}, panel="human")
    failed = scoring.score(pair, private, votes_for(pair), root, {"passed": False}, panel="human")
    assert lowq["human_likeness"] == 1 and lowq["reward"] == 0
    assert failed["reward"] == 0


def test_proxy_panel_is_never_human_turing_rate(tmp_path, brief):
    pair, private, root = pair_at(tmp_path, brief)
    votes = votes_for(pair)
    for v in votes:
        v["kind"] = "model"
    report = scoring.score(pair, private, votes, root, {"passed": True}, panel="model")
    assert report["human_turing_rate"] is None
    with pytest.raises(Invalid, match="Insufficient"):
        scoring.score(pair, private, votes, root, {"passed": True}, panel="human")


def test_diagnostic_must_quote_exact_span(tmp_path, brief):
    pair, _, root = pair_at(tmp_path, brief)
    d = {"slot": "A", "asset_id": "A-000", "tag": "voice_mismatch",
         "locator": {"kind": "text_span", "start": 0, "end": 9}, "evidence": "The radio",
         "reason": "A test explanation", "suggestion": "A test suggestion", "confidence": .5}
    diagnostics.validate(d, pair, root)
    d["evidence"] = "imaginary"
    with pytest.raises(Invalid, match="quote"):
        diagnostics.validate(d, pair, root)


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', '{"v":NaN}', '{"v":Infinity}'])
def test_strict_json(text):
    with pytest.raises(Invalid):
        loads(text)


@pytest.mark.parametrize("path", ["../secret", "/tmp/secret", "C:/secret", "a\\b"])
def test_path_escape(tmp_path, path):
    with pytest.raises(Invalid):
        local_file(tmp_path, path)


def test_source_groups_cannot_cross_splits(tmp_path, brief):
    write(tmp_path / "a.json", brief)
    second = {**brief, "id": "writing-train-002", "split": "train"}
    write(tmp_path / "b.json", second)
    with pytest.raises(Invalid, match="crosses splits"):
        protocol.suite(tmp_path)


def test_reference_task_revision_and_attestation(tmp_path, brief):
    path = make_artifact(tmp_path / "human", brief, "human")
    data = protocol.artifact(path)
    protocol.human_reference(data, brief["id"], digest(brief))
    data["reference"]["authorship_attestation"] = "unknown"
    with pytest.raises(Invalid, match="authorship"):
        protocol.human_reference(data, brief["id"], digest(brief))


def test_aggregate_has_fixed_coverage_and_no_fixture_leaderboard(tmp_path, brief):
    pair, private, root = pair_at(tmp_path, brief)
    row = scoring.score(pair, private, votes_for(pair), root, {"passed": True}, panel="human")
    with pytest.raises(Invalid, match="official"):
        scoring.aggregate([row], [brief["id"]])
    with pytest.raises(Invalid, match="coverage"):
        scoring.aggregate([row], [brief["id"], "missing"], allow_fixtures=True)
    report = scoring.aggregate([row], [brief["id"]], allow_fixtures=True)
    assert report["reward_ci95"] is None
    assert report["n_tasks"] == 1


def test_blind_review_escapes_submission_html(tmp_path, brief):
    c = make_artifact(tmp_path / "c", brief, content="<script>alert('injection')</script>")
    blind.build(brief, c, c, tmp_path / "public", tmp_path / "private.json", fixture=True)
    html = (tmp_path / "public" / "index.html").read_text(encoding="utf-8")
    assert "<script>alert('injection')" not in html
    assert "&lt;script&gt;" in html


def test_empty_writing_fails_objective_gate(tmp_path, brief):
    p = make_artifact(tmp_path, brief, content="")
    result = quality.check(brief, protocol.artifact(p), p.parent)
    assert not result["passed"]


def test_elo_uses_matches_not_style_scores():
    r = scoring.elo([{"id": "m1", "a": "base", "b": "evolved", "a_score": 0}])
    assert r["ratings"] == {"base": 988, "evolved": 1012}
