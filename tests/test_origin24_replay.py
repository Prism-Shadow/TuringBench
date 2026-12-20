"""Post-run comparison must cover exactly the files produced by each analysis."""

import json
from copy import deepcopy

import pytest

from turingbench.origin import replay_audit as audit
from turingbench.origin import replicate


def inputs(tmp_path, monkeypatch):
    folder = tmp_path / "published"
    trial = tmp_path / "separate"
    monkeypatch.setattr(audit, "RELEASE", folder)
    monkeypatch.setattr(
        replicate,
        "plan",
        lambda: {
            "x": ("test", ["a.json", "b.csv"]),
            "y": ("test2", ["c.json"]),
        },
    )
    for base in (folder, trial):
        (base / "results").mkdir(parents=True)
        (base / "results/a.json").write_text('{"label": 1}')
        (base / "results/b.csv").write_text("0.3" if base == folder else "3e-1")
    data = dict(
        python="3.12.4",
        numpy="2.2.0",
        scipy="1.16.0",
        analyses={"x": dict(files=2, identical=1, numeric=1, max_difference=0.0, differences=[])},
    )
    (trial / "verification.json").write_text(json.dumps(data))
    return folder, trial


def test_postrun_records_distinguish_coverage_and_recheck_expected_sha(tmp_path, monkeypatch):
    folder, trial = inputs(tmp_path, monkeypatch)
    report = audit.collect([trial])
    counts = audit.verify(report, complete=False)
    assert counts["identical"] == counts["numeric"] == 1
    md = audit.render(report, complete=False)
    assert "1 / 2" in md and "--partial" in md
    with pytest.raises(ValueError):
        audit.verify(report, complete=True)
    with pytest.raises(ValueError):
        audit.collect([trial, trial])
    with pytest.raises(ValueError):
        wrong = deepcopy(report)
        wrong["analyses"]["x"].pop("results/a.json")
        audit.verify(wrong, complete=False)
    (folder / "results/a.json").write_text('{"label": 2}')
    with pytest.raises(ValueError):
        audit.verify(report, complete=False)
    with pytest.raises(ValueError):
        audit.collect([trial])


def test_postrun_catches_bad_receipts_and_numeric_count_changes(tmp_path, monkeypatch):
    folder, trial = inputs(tmp_path, monkeypatch)
    note = trial / "verification.json"
    data = json.loads(note.read_text())
    (trial / "results/b.csv").write_bytes((folder / "results/b.csv").read_bytes())
    with pytest.raises(ValueError, match="summary"):
        audit.collect([trial])
    data["analyses"]["x"]["differences"] = [["missing", "entry"]]
    note.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Failed"):
        audit.collect([trial])
    with pytest.raises(ValueError):
        audit.file_record(note, note)
    with pytest.raises(ValueError):
        audit.collect([folder])
