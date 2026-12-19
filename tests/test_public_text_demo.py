"""Exercise the documented standalone evaluation with no installed detector."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def invoke(script, *args):
    return subprocess.run(
        [sys.executable, "-X", "utf8", str(script), *map(str, args)],
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=30,
    )


@pytest.fixture(scope="module")
def kit(tmp_path_factory):
    path = tmp_path_factory.mktemp("public") / "demo"
    prepare = ROOT / "examples/origin24/prepare.py"
    run = invoke(prepare, path)
    assert run.returncode == 0, run.stderr
    assert invoke(prepare, path).returncode != 0
    return path


def records(path):
    return list(map(json.loads, path.read_text(encoding="utf8").splitlines()))


def test_export_matches_public_holdout_only(kit):
    pool = {}
    for name in ("fiction", "technical"):
        source = ROOT / f"research/origin24/data/readable/{name}.jsonl.gz"
        with gzip.open(source, "rt", encoding="utf8") as stream:
            for row in map(json.loads, stream):
                if row["split"] == "test":
                    pool[row["case"]] = row
    assert len(pool) == 607 and set(pool) == {r["case"] for r in records(kit / "credits.jsonl")}
    key, inputs = records(kit / "key.jsonl"), records(kit / "test.jsonl")
    assert len(key) == len(inputs) == 1214
    for i, (truth, sample) in enumerate(zip(key, inputs, strict=True), start=1):
        assert truth["line"] == i
        row = pool[truth["case"]]
        text = row[("human", "ai")[truth["y"]]]
        assert sample == {"text": text, "domain": row.get("domain", "fiction")}


def test_standalone_score_does_not_depend_on_prediction_order(kit, tmp_path):
    answers = records(kit / "key.jsonl")
    path = tmp_path / "scores.jsonl"

    def run(rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
        return invoke(kit / "score.py", path)

    scores = [{"line": a["line"], "score": a["y"]} for a in reversed(answers)]
    perfect = run(scores)
    assert perfect.returncode == 0, perfect.stderr
    assert perfect.stdout.splitlines()[-1].split() == ["macro", "607", "1.000000", "1.000000", "0.000000"]
    tied = run({"line": a["line"], "result": {"probability": 0.5}} for a in answers)
    assert tied.stdout.splitlines()[-1].split() == ["macro", "607", "0.500000", "0.500000", "0.250000"]
    for invalid in (
        scores[:-1],
        scores + scores[:1],
        [{"line": 1, "score": -1}],
        [{"line": 1, "error": "X"}],
    ):
        assert run(invalid).returncode != 0
