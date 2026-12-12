import copy
import pytest
from turingbench import capture, rsi
from turingbench.io import Invalid, write


def test_signed_capture_is_bound_to_assets_and_task(tmp_path, brief):
    task = {**brief, "domain": "behavior", "scenario": "browser", "output_kind": "trajectory"}
    key = b"fixture-key-never-used-in-production!"
    assets = [{"sha256": "abc"}]
    receipt = capture.seal(task, assets, session_id="test-session", environment="browser",
                           goal_verified=True, latency_separated=True, key=key)
    write(tmp_path / "receipt.json", receipt)
    artifact = {"assets": assets, "capture": {"receipt": "receipt.json"}}
    assert capture.verify(task, artifact, tmp_path, key)["goal_verified"]
    artifact["assets"] = [{"sha256": "forged"}]
    with pytest.raises(Invalid, match="bind"):
        capture.verify(task, artifact, tmp_path, key)
    with pytest.raises(Invalid, match="capture key"):
        capture.verify(task, artifact, tmp_path, None)


def test_self_claimed_capture_is_rejected(tmp_path, brief):
    with pytest.raises(Invalid, match="signed"):
        capture.verify(brief, {"capture": {"verified_by_evaluator": True}}, tmp_path, b"x" * 32)


def test_test_scores_cannot_select_a_skill():
    row = {"task_id": "one", "split": "test", "status": "scored", "panel": "human", "quality": .9, "reward": .8}
    with pytest.raises(Invalid, match="validation"):
        rsi.select([row], [row], ["one"])


def test_quality_regression_rejects_candidate():
    row = {"task_id": "one", "split": "val", "status": "scored", "panel": "human", "quality": .9, "reward": .5}
    bad = {**row, "quality": .7, "reward": .9}
    assert not rsi.select([row], [bad], ["one"])["accepted"]


def test_frozen_skill_cannot_be_overwritten(tmp_path, brief):
    skill = tmp_path / "input.md"
    skill.write_text("Use evidence, preserve facts.", encoding="utf-8")
    state = rsi.freeze(skill, tmp_path / "frozen", [{**brief, "split": "train"}])
    assert not state["training_answers_exported"]
    with pytest.raises(Invalid, match="already"):
        rsi.freeze(skill, tmp_path / "frozen", [{**brief, "split": "train"}])
