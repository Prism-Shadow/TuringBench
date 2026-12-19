"""Tests that run without a GPU, model hub, private corpus or numerical packages."""

import json
from itertools import islice
from types import SimpleNamespace

import pytest

from turingbench.origin import (
    explorer,
    export_sft,
    gallery,
    public_text,
    replicate,
    workflow,
)
from turingbench.origin.catalog import DATA, load_json
from turingbench.origin.common import ROOT, read


def test_source_aware_training_exports():
    cfg = load_json(export_sft.OUT / "index.json")
    assert cfg["readable"]["rows"] < cfg["readable"]["trained_on"]
    assert cfg["table"]["rows"] == cfg["table"]["trained_on"]
    for profile in ("readable", "table", "passages"):
        rows = export_sft.records(profile, ["fiction"])
        sample = list(islice(rows, 2))
        assert len(sample) == 2 and sample[0]["case"] == sample[1]["case"]
        if profile == "passages":
            assert cfg[profile]["rows"] == 9728 and cfg[profile]["trained_on"] == 81642
            assert sample[0]["width"] == sample[1]["width"] and "fold" not in sample[0]
            assert all(r["prompt"].endswith("证据") for r in sample)
        else:
            assert sample[0]["fold"] == sample[1]["fold"]
        training = {r["case"] for r in read(DATA / "fiction.jsonl.gz") if r["split"] == "train"}
        for r, letter in zip(sample, "RM", strict=True):
            assert r["split"] == "train" and r["case"] in training
            assert r["completion"].endswith(" " + letter + "<|im_end|>")
            assert r["case"] not in r["prompt"] and r["group"] not in r["prompt"]
            if profile in ("readable", "passages"):
                assert r["source"]["url"].startswith("https://")
                assert bool(r["generator"]) == (letter == "M")
    with pytest.raises(ValueError):
        list(export_sft.records("readable", ["empathy"]))


def test_viewer_avoids_parsing_a_passage_as_markup_or_script():
    payload = {"literal": "</script><img src=x><script>"}
    page = explorer.render(payload)
    assert payload["literal"] not in page
    assert r"\u003c/script>\u003cimg src=x>\u003cscript>" in page
    example = dict(
        title="test", credit="group", license="test", source="peps.zip", url="https://github.com.example.org"
    )
    with pytest.raises(ValueError):
        gallery.credit(example, {})
    assert gallery.credit({**example, "url": "https://github.com/org/project"}, {})["notice"] is None


def test_news_overlap_grouping_and_title_numbers():
    rows = {
        "a": {"text": "An example title with three letters"},
        "b": {"text": "AN EXAMPLE TITLE WITH THREE LETTERS! An extra sentence."},
        "c": {"text": "无关的另一篇测试文章没有跟上文重复的连续字词"},
    }
    groups, edges = public_text.near_groups(rows)
    assert groups["a"] == groups["b"] != groups["c"] and edges == 1
    assert public_text.near_groups(dict(reversed(rows.items())))[0] == groups
    checks = public_text.number_checks("2017年增长12％", "2018年增长12%")
    assert (checks["title"], checks["retained"], checks["new_years"]) == (2, 1, 1)


def test_archive_alignment_includes_all_literal_context():
    import io

    from turingbench.origin.zh_history import batches, compatible

    assert compatible("A<UNK>BCBRAND", "A90BCd")
    assert compatible("<UNK><UNK>", "XY")
    assert compatible("one", "one")
    assert not compatible("one", "done")
    assert not compatible("<UNK><UNK>", "X")
    assert not compatible("a<UNK>b", "ab")
    assert not compatible("X<UNK>Y<UNK>Z", "XYYZ")
    assert not compatible("X<UNK>Y<UNK>Z", "XaYbZz")
    fixture = [["甲", "乙"], ["a]", "b,", "\n"], ["X", "Z"]]
    payload = json.dumps(fixture, indent=0, ensure_ascii=False).encode()
    assert list(batches(io.BytesIO(payload))) == fixture
    with pytest.raises(ValueError):
        list(batches(io.BytesIO(b"{}")))


def test_edit_labels_project_to_alphanumeric_positions():
    item = {"text": "a中😀b 2", "ai_spans_char": "[[1, 4]]", "ai_char_ratio": 0.5}
    assert public_text.alnum(item["text"]) == "a中b2"
    assert public_text.edit_flags(item) == [0, 1, 1, 0]
    for bad in ({"ai_char_ratio": 0.8}, {"ai_spans_char": "[[1,4],[2,3]]"}, {"ai_spans_char": "[[0,9]]"}):
        with pytest.raises(ValueError):
            public_text.edit_flags({**item, **bad})


def test_replay_compares_complete_objects_and_preserves_labels(tmp_path):
    a, b = [tmp_path / (s + ".json") for s in ("reference", "actual")]
    obj = {"n": 2, "x": [0.21, 0.4], "choice": "yes"}
    a.write_text(json.dumps(obj), encoding="utf-8")
    b.write_bytes(a.read_bytes())
    assert replicate.validate(a, b) == ("identical", 0.0)
    b.write_text(json.dumps({**obj, "x": [0.21, 0.4 + 1e-12]}), encoding="utf-8")
    assert replicate.validate(a, b)[0] == "numeric"
    for change in ({"n": 2.0}, {"x": [0.21]}, {"x": [0.21, 0.41]}, {"label": True}, {"choice": "no"}):
        with pytest.raises(ValueError):
            replicate.compare(obj, {**obj, **change})
    with pytest.raises(ValueError):
        replicate.compare(1, True)
    assert replicate.compare("0.345", "0.345000005", csv_mode=True) < 1e-8
    assert replicate.compare("0.3", "3e-1", csv_mode=True) == 0.0
    for pair in (("3e-1", "4e-1"), ("11", "011"), ("100000000000000001", "100000000000000002")):
        with pytest.raises(ValueError):
            replicate.compare(*pair, csv_mode=True)


def test_rebuild_plan_is_explicit_and_bounded():
    jobs = workflow.select()
    assert list(jobs)[0] == "fetch.01"
    assert list(workflow.select("access", "access.02")) == ["access.01", "access.02"]
    assert set(workflow.select("code", "code").values()) == set(workflow.steps()["code"])
    assert all((ROOT / "src/turingbench/origin" / (k.split()[0] + ".py")).is_file() for k in jobs.values())
    deployments = [v for v in jobs.values() if v.startswith("finetune ")]
    assert len(deployments) == 3 and all("--publish" in v for v in deployments)
    assert sum("--direct" in v for v in deployments) == sum("--passages" in v for v in deployments) == 1
    controls = [v for v in jobs.values() if v.startswith("supervision train ")]
    assert len(controls) == 6 and not any("--publish" in v for v in controls)
    assert not any(v.endswith("evidence 743359") for v in controls)
    assert all(
        k.startswith("fetch.") or "--verify" in job
        for k, job in jobs.items()
        if job.startswith(("challenge_files", "fetch"))
    )
    for start, stop in [("missing", None), ("access.03", "access.01")]:
        with pytest.raises(ValueError):
            workflow.select(start, stop)


def test_local_scratch_preserves_the_release_and_refuses_modified_inputs(tmp_path):
    with pytest.raises(ValueError):
        workflow.initialize(ROOT / "research" / "do-not-write")
    unmarked = tmp_path / "exists"
    unmarked.mkdir()
    (unmarked / "user").touch()
    with pytest.raises(ValueError):
        workflow.initialize(unmarked)
    folder = tmp_path / "separate"
    build = workflow.initialize(folder)
    assert build.is_relative_to(tmp_path)
    assert workflow.environment(build)["TB_ROOT"] == str(build)
    assert not (build / "research/origin24/results/audit.json").exists()
    assert workflow.initialize(folder) == build
    path = build / "01_domains/domains.csv"
    assert path.read_bytes() == (ROOT / "01_domains/domains.csv").read_bytes()
    path.write_text("changed", encoding="utf8")
    with pytest.raises(ValueError):
        workflow.initialize(folder)


def test_generation_restarts_only_after_a_recorded_batch(tmp_path, monkeypatch):
    calls = []

    def simulated(command, *, cwd, **kwargs):
        calls.append(command)
        assert cwd == tmp_path and command[3] == "turingbench.origin.generate"
        if len(calls) == 1:
            (cwd / command[5]).write_text("{}\n", encoding="utf-8")
        return SimpleNamespace(returncode=0 if len(calls) == 2 else 75)

    monkeypatch.setattr(workflow.subprocess, "run", simulated)
    tasks = {"test.01": "generate q4 work/temp.jsonl"}
    workflow.run(tmp_path, tasks)
    assert len(calls) == 2
    with pytest.raises(SystemExit, match="exit 75"):
        workflow.run(tmp_path, tasks)
    assert len(calls) == 3


def test_display_empirical_band_after_decision():
    from turingbench.origin import bands
    from turingbench.origin.__main__ import replay_observation, saved_result

    assert [bands.which(p) for p in (0, 0.09, 0.1, 0.9, 1)] == [0, 0, 1, 9, 9]
    for bad in (-1, 1.2, float("nan")):
        with pytest.raises(ValueError):
            bands.which(bad)
    assert bands.lookup("../secrets", "lora", 0.5) is None
    assert bands.summarize([], ("x", 0)) is None
    sample = bands.summarize([("A", 1, 0.53, True), ("A", 1, 0.51, False), ("B", 0, 0.57, False)], ("x", 5))
    assert sample["n"] == 3 and sample["groups"] == 2 and sample["wrong_domain"] == 1
    assert sample["equal_group"] == 0.5 and sample["rate"] == 2 / 3 and sample["interval"] is None
    assert sample["effective_groups"] == 9 / 5
    obj = replay_observation("architecture", 0, 0)
    report = saved_result(obj, prior=0.5)
    reduced = saved_result(obj, prior=0.1)
    assert reduced["score_band"] == report["score_band"]
    band = report["score_band"]
    assert band["routing"] == "known" and band["all"]["n"] > 0 and band["all"]["wrong_domain"] == 0
    assert band["low"] <= report["balanced_probability"] <= band["high"]
    assert "测试材料" in "".join(bands.describe(band))


def test_all_routed_scores_have_consistent_denominators():
    from turingbench.origin import bands
    from turingbench.origin.common import read

    index = load_json(bands.HOME / "index.json")
    n = sum(
        sum(v["n"] for v in bands.report(d).get("review", {}).get("auto", {}).get("all", []) if v)
        for d in bands.TEXT_DOMAINS
    )
    expected = sum(r["split"] == "test" for r in read(DATA / "automatic-text.jsonl.gz"))
    assert n == index["outputs"]["review-auto"]
    assert n + index["no_auto_rating"]["review"] == expected


def test_provenance_registry_and_overlapping_groups():
    import csv

    from turingbench.origin import lineage
    from turingbench.origin.catalog import DOMAINS, RESULTS

    directory = lineage.registry()
    sheets = load_json(RESULTS / "audit.json")["domains"]
    used = {lineage.match(k, tuple(directory)) for v in sheets.values() for k in v["sources"]}
    assert used == set(directory)
    with pytest.raises(ValueError):
        lineage.match("new-source", tuple(directory))
    with pytest.raises(ValueError):
        lineage.match("wiki.tgz", ("wiki.*", "*.tgz"))
    with lineage.OUTPUT.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert all(int(r["last_year"]) <= 2021 for r in rows)
    for d in DOMAINS:
        count = sum(int(r["pairs"]) for r in rows if r["domain"] == d)
        assert count == sheets[d]["pairs"]
    graph = load_json(lineage.GRAPH)
    assert graph["core"]["all"]["in_multiple"] > 0
    assert graph["combined"]["all"]["groups"] == load_json(RESULTS / "audit.json")["groups"]


def test_replay_availability_needs_every_expected_output(tmp_path, monkeypatch):
    monkeypatch.setattr(
        replicate,
        "plan",
        lambda: {"first": ("mod", ["a.json"]), "second": ("mod", ["a.json", "b.json"]), "none": ("mod", [])},
    )
    folder = tmp_path / "results"
    folder.mkdir()
    (folder / "a.json").write_text("{}")
    (folder / "b.json").mkdir()
    assert replicate.availability(tmp_path) == {"first": True, "second": False, "none": False}
