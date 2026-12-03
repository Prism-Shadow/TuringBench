from pathlib import Path
import pytest
from turingbench.io import Invalid, write
from turingbench.packages import export, validate
from turingbench.readiness import audit


def test_real_suite_is_complete_and_export_is_parseable(tmp_path):
    root = Path(__file__).resolve().parents[1]
    export(root / "tasks", tmp_path, preview=True)
    report = validate(tmp_path)
    assert report["cases"] == 36 and len(report["packages"]) == 3
    assert "LOCAL DEVELOPMENT PREVIEW" in next(tmp_path.glob("*/CASE-*/statement/README.md")).read_text()


def test_release_export_requires_real_address_and_sha(tmp_path):
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(Invalid, match="actual GitHub"):
        export(root / "tasks", tmp_path, data_url="https://example.com/data", commit="main")


def test_current_release_gate_does_not_invent_human_references():
    root = Path(__file__).resolve().parents[1]
    report = audit(root)
    assert not report["release_ready"]
    assert report["verified_reference_count"] == 0
