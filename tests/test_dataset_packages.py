"""Regression checks against the published corpus and the detector demo."""

import gzip
import json
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
PACKAGES = ROOT / "packages"


def cli(*args, success=True):
    result = subprocess.run([sys.executable, "-B", *args], cwd=ROOT, capture_output=True)
    assert (result.returncode == 0) == success, result.stderr[-700:]
    return result.stdout


def test_catalog_matches_published_files():
    cli(DATA / "bench.py", "verify")
    catalogs = json.loads((DATA / "catalog.json").read_text(encoding="utf8"))
    assert len(catalogs["tracks"]["features"]) == 30
    assert (
        sum(
            sum(x["pairs"].values())
            for x in catalogs["tracks"]["features"].values()
            if x["family"] != "extension"
        )
        == 79261
    )
    assert {
        key: sum(sum(x["pairs"].values()) for x in entries.values())
        for key, entries in catalogs["tracks"].items()
    } == {"features": 162252, "genres": 7417, "text": 4179, "charts": 21}


def test_text_demo_backwards_compatible(tmp_path):
    folder = tmp_path / "kit"
    cli(DATA / "bench.py", "export", "text", "test", folder)
    meta = json.loads((folder / "manifest.json").read_text("utf8"))
    assert meta["pairs"] == 607
    assert (
        meta["sha256"]["inputs.jsonl"] == "67889843f98abf20a9fff6445a476208b28dfb1ec270215b7233c2ebf8462b68"
    )
    assert (
        meta["sha256"]["private/key.jsonl"]
        == "ddfee94e3319c8a6c8dd615c9a57a099bc7c2581929cb6a20a497ed2091e3557"
    )
    assert (folder / "private/notices/go.txt").is_file()
    assert b"book_info" in (folder / "private/credits.jsonl").read_bytes()
    cli(DATA / "bench.py", "export", "text", "test", folder, success=False)
    cli(DATA / "bench.py", "export", "charts", "test", tmp_path / "empty", success=False)
    assert not (tmp_path / "empty").exists()


@pytest.mark.parametrize(
    "track,split,domain,n",
    [
        ("features", "test", "web-ui", 32),
        ("genres", "test", "news", 264),
        ("charts", "external", "data-viz", 21),
    ],
)
def test_export_with_known_scores(tmp_path, track, split, domain, n):
    folder = tmp_path / "kit"
    cli(DATA / "bench.py", "export", track, split, folder, "--domain", domain)
    rows = [json.loads(s) for s in (folder / "inputs.jsonl").read_text("utf8").splitlines()]
    key = [json.loads(s) for s in (folder / "private/key.jsonl").read_text("utf8").splitlines()]
    assert len(rows) == len(key) == 2 * n
    if track == "charts":
        assert all(
            set(r) == {"domain", "image"} and re.fullmatch(r"images/[0-9]{6}\.png", r["image"]) for r in rows
        )
        assert len({(folder / r["image"]).read_bytes() for r in rows}) < len(rows)
    else:
        columns = json.loads((folder / "columns.json").read_text("utf8"))[domain]
        assert all(set(r) == {"domain", "values"} and len(r["values"]) == len(columns) for r in rows)
        assert all(r["group"] for r in key)
    pred = tmp_path / "scores.jsonl"
    pred.write_text(
        "".join(json.dumps({"line": r["line"], "score": r["y"]}) + "\n" for r in key), encoding="utf8"
    )
    scores = json.loads(cli(folder / "score.py", folder, pred))
    assert scores["macro"] == {"pairs": n, "auc": 1, "paired": 1, "brier": 0}


def test_native_packages_and_answers():
    # Regenerate in memory and compare each entry, independent of local zlib version.
    cli(DATA / "penguin.py")
    expected = {"text-mini-test": 12, "text-test": 607, "features-test": 30, "charts-external": 21}
    readable = ROOT / "research/origin24/data/readable"
    text = {}
    for path in ["fiction.jsonl.gz", "technical.jsonl.gz"]:
        with gzip.open(readable / path) as file:
            for r in map(json.loads, file):
                if r["split"] == "test":
                    text[r["case"]] = r
    seen = {}
    for suffix, n in expected.items():
        name = "turingbench-" + suffix
        counts = Counter()
        with ZipFile(PACKAGES / (name + ".zip")) as z:

            def read(path):
                return z.read(name + "/" + path).decode("utf8")

            meta = tomllib.loads(read("benchmark_config.toml"))
            assert (
                meta["id"] == name
                and meta["status"] == "published"
                and meta["runs"] == 1
                and "origin" not in meta
            )
            cases = {p.split("/")[1] for p in z.namelist() if p != name + "/benchmark_config.toml"}
            assert len(cases) == n and all(re.fullmatch("CASE-[0-9]{3}-[a-z0-9-]+", s) for s in cases)
            for task in cases:
                assert tomllib.loads(read(task + "/task_config.toml"))["id"] == task
                prompt = read(task + "/statement/README.md")
                rubric = read(task + "/rubric/README.md")
                answer = re.search(r"\*\*([AB=]+)\*\*", rubric)[1]
                assert "标准答案" not in prompt and "100 分" in rubric
                assert len(answer) == (5 if suffix == "features-test" else 1)
                counts.update(answer)
                if suffix.startswith("text"):
                    case = re.search("记录编号 ([a-f0-9]+)", rubric)[1]
                    assert case not in prompt
                    pair = json.loads(prompt.split("~~~json\n")[1].split("\n~~~")[0])
                    assert pair[answer] == text[case]["ai"]
                    assert pair["B" if answer == "A" else "A"] == text[case]["human"]
                    seen.setdefault(suffix, set()).add(case)
                if suffix == "charts-external":
                    png = [z.read(f"{name}/{task}/statement/{s}.png") for s in ("A", "B")]
                    assert (answer == "=") == (png[0] == png[1])
        assert counts["="] == {"charts-external": 9, "features-test": 14}.get(suffix, 0)
    assert len(seen["text-mini-test"]) == 12
    assert seen["text-mini-test"] < seen["text-test"] == text.keys()
