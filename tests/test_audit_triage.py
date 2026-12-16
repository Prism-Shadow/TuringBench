"""Exercise priority and sampling independently of human answers."""
from pathlib import Path
import runpy

import pytest

triage = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/audit_triage.py"))
priority = triage["priority"]
build_queue = triage["build_queue"]


def vote(status="pass", material="covered", severity=None):
    issues = [] if not severity else [{"kind": "omission", "severity": severity, "source_ids": ["M1"]}]
    return {"status": "valid", "prediction": {"status": status, "materials": [{"id": "M1", "status": material}],
            "dimensions": {"era": {"status": "pass"}}, "issues": issues}}


@pytest.mark.parametrize("results", [
    [], [vote(), {"status": "not_run"}], [{"status": "protocol_failure"}],
    [vote(), vote("defect", severity="minor")], [vote("defect", "contradicted", "minor")],
    [vote("defect", "missing", "minor")], [vote("defect", "partial")], [vote("uncertain")],
    [vote("defect", severity="major")], [vote("defect", severity="uncertain")],
])
def test_priority_does_not_let_a_missing_judge_or_substantial_issue_become_advice(results):
    assert priority("正文", results)["category"] == "priority"


def test_clear_format_residue_is_detected_even_on_a_model_pass():
    assert priority("正文。\n</parameter>\n", [vote()])["reasons"] == ["trailing_tag"]
    assert priority("正文。", [vote()])["category"] == "pass_candidate"
    assert priority("正文。", [vote("defect", "partial", "minor")])["category"] == "advice"
    assert priority("正文。", [vote(material="missing")],
                    rules=[{"id": "M1", "required": False}])["category"] == "pass_candidate"


def test_both_lower_risk_pools_are_sampled_and_priority_never_drops():
    task = {"mode": "quality", "conditions": {}, "text": "正文。"}
    entries = [(str(i), task, [vote()]) for i in range(6)]
    entries += [(str(i), task, [vote("defect", severity="minor")]) for i in range(6, 11)]
    entries.append(("failed", task, [{"status": "transport_failure"}]))
    result = build_queue(entries)
    assert result == build_queue(reversed(entries))
    assert result["sampled"] == 3 and result["review"] == 4
    assert result["queue"]["failed"]["review"] and not result["automatic_release_enabled"]
    with pytest.raises(ValueError):
        build_queue(entries + entries[:1])
