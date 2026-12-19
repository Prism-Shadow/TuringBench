"""Exercise the standalone preview command without installing TuringBench."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_export(output, *options, check=True):
    return subprocess.run(
        [sys.executable, "-I", "-B", ROOT / "datasets/briefs.py", output, *options],
        cwd=output.parent,
        check=check,
        capture_output=True,
    )


def test_domain_preview_and_separate_evaluator_files(tmp_path):
    output = tmp_path / "preview"
    result = run_export(output, "--domain", "fiction")
    assert json.loads(result.stdout) == {"train": 30, "val": 10, "test": 10}
    for part, count in json.loads(result.stdout).items():
        package = output / f"turingbench-briefs-{part}"
        meta = tomllib.loads((package / "benchmark_config.toml").read_text("utf-8"))
        assert meta["id"] == package.name and meta["status"] == "draft"
        assert meta["runs"] == 1 and meta["author"] == {"name": "Prism-Shadow"}
        assert meta["data_url"] == "https://github.com/Prism-Shadow/TuringBench"
        assert "origin" not in meta
        cases = list(package.glob("CASE-*"))
        assert len(cases) == count
        for case in cases:
            config = tomllib.loads((case / "task_config.toml").read_text("utf-8"))
            assert config["id"] == case.name and "origin" not in config
            qid = case.name.split("-", 2)[2]
            source = ROOT / "02_questions/writing/fiction/questions" / f"{qid}.json"
            q = json.loads(source.read_text("utf-8"))
            assert q["split"] == part
            statement = (case / "statement/README.md").read_text("utf-8")
            rubric = (case / "rubric/README.md").read_text("utf-8")
            assert q["prompt"] in statement and q["deliverable"] in statement
            assert all(req in statement for req in q["quality_requirements"])
            for key in ("source_group", "content_sha256", "rubric_id"):
                assert q[key] in rubric and q[key] not in statement
            assert "40%" in rubric and "低于 3 分" in rubric and "奖励为 0" in rubric
            assert "candidate" in rubric and "100 分" in rubric


def test_behavior_preview_and_destination_guards(tmp_path):
    output = tmp_path / "preview"
    result = run_export(output, "--domain", "browser-exploration", "--split", "test")
    assert json.loads(result.stdout) == {"test": 10}
    assert [p.name for p in output.iterdir()] == ["turingbench-briefs-test"]
    case = next(output.glob("*/CASE-*"))
    assert "仅有环境规格" in (case / "statement/README.md").read_text("utf-8")
    assert "specification_only" in (case / "rubric/README.md").read_text("utf-8")
    assert run_export(output, check=False).returncode != 0
    assert case.is_dir()
    bad = tmp_path / "bad"
    assert run_export(bad, "--domain", "unknown", check=False).returncode != 0
    assert run_export(bad, "--split", "unknown", check=False).returncode != 0
    assert not bad.exists()
