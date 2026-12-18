"""Regression tests for local batch scoring. No third-party inference package is needed."""

import importlib.util
import json

import pytest

from turingbench.origin import batch, brief, classify
from turingbench.origin.__main__ import main
from turingbench.origin.common import RELEASE


def test_batch_reuses_single_analysis_and_minimizes_fields(tmp_path):
    source = RELEASE / "examples" / "reading.jsonl"
    out = tmp_path / "batch.jsonl"
    reference = classify.Detector("reference")
    counts = batch.run(reference, source, out, prior=0.1)
    needs_numpy = importlib.util.find_spec("numpy") is None
    assert counts.total() == 3 and counts["error"] == int(needs_numpy)
    lines = source.read_bytes().splitlines()
    saved = out.read_text(encoding="utf8")
    parsed = [json.loads(line) for line in saved.splitlines()]
    assert [r["line"] for r in parsed] == [1, 2, 3]
    if needs_numpy:
        assert parsed.pop()["error"] == "缺少所需依赖"
        lines.pop()
    domains = ["personal-essay", "fiction", "error-recovery"]
    assert [r["result"]["domain"] for r in parsed] == domains[: len(lines)]
    for raw, row in zip(lines, parsed, strict=True):
        obs = batch.observe(raw, source.parent)
        original = brief.attach(reference.predict(obs, prior=0.1))
        got = row["result"]
        assert got["brief"] == original["brief"]
        assert got["probability"] == original["probability"]
        assert got["flags"] == original["flags"]
        assert got["decision"] == original["decision"]
        assert "evidence" not in got
    assert all(s not in saved for s in ("error-recovery.json", "两场雨", "The boat"))
    with pytest.raises(FileExistsError):
        batch.run(reference, source, out)
    assert out.read_text(encoding="utf8") == saved


def test_failure_is_a_row_not_a_negative_prediction(tmp_path, capsys):
    source = tmp_path / "local.jsonl"
    out = tmp_path / "local.results.jsonl"
    source.write_bytes(
        b'\xef\xbb\xbf{"text":"A rainy morning."}\n'
        b'{"text":"dupe","text":"dupe"}\n'
        b'{"file":"no-such-book.txt"}\n'
        b'{"text":"never-read","label":"ai"}\n'
        b"\xff\n"
        b'{"text":"The bell stopped. Then the door closed."}\n'
    )
    with pytest.raises(SystemExit) as status:
        main(
            [
                "--batch",
                str(source),
                "--out",
                str(out),
                "--engine",
                "reference",
                "--domain",
                "fiction",
                "--json",
            ]
        )
    assert status.value.code == 1
    raw = out.read_text(encoding="utf8")
    saved = list(map(json.loads, raw.splitlines()))
    assert [v["line"] for v in saved if "error" in v] == [2, 3, 4, 5]
    assert not any("result" in v for v in saved if "error" in v)
    assert "evidence" in saved[0]["result"] and saved[-1]["result"]["domain"] == "fiction"
    assert "失败 4" in capsys.readouterr().out
    assert not any(w in raw for w in ("no-such-book", "never-read", "dupe"))


@pytest.mark.parametrize(
    "row",
    [
        {"domain": "unknown", "text": "x"},
        {"domain": None, "text": "x"},
        {"file": "../passage.txt"},
        {"file": "C:\\Passage.txt"},
        {"file": "/passage.txt"},
        {"file": "\\\\storage\\passage.txt"},
        {"file": "https://example.org/file.txt"},
        {"file": "file:passage.txt"},
        {"file": "article.txt", "page": 1},
        {"file": "article.txt", "text": "x"},
        {"text": "x", "page": 1},
        {"panels": ["article.txt"]},
        {"panels": "article.txt"},
        None,
        [],
    ],
)
def test_batch_checks_location_and_schema_before_scoring(tmp_path, row):
    (tmp_path / "article.txt").write_text("small text")
    with pytest.raises(ValueError):
        batch.observe(json.dumps(row).encode(), tmp_path)


@pytest.mark.parametrize(
    "extra", [["--out", "x"], ["--batch", "x"], ["--batch", "x", "--out", "y", "--replay"]]
)
def test_batch_requires_an_explicit_output(extra):
    with pytest.raises(SystemExit) as status:
        main(extra)
    assert status.value.code == 2
