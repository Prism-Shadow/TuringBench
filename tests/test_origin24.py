"""Tests for the shareable study. No GPU, network or private media required."""

import copy
import http.client
import json
import math
import struct
import threading
from collections import Counter
from http.server import ThreadingHTTPServer

import pytest

from turingbench.origin import classify, decision, evidence, local
from turingbench.origin.__main__ import main, replay_observation
from turingbench.origin.audit import record_check
from turingbench.origin.catalog import (
    CORE,
    DATA,
    DOMAINS,
    domain_table,
    schema,
    sha256,
    vector,
)
from turingbench.origin.common import read, row, write
from turingbench.origin.fetch import destination


def test_coincident_inputs_bound_forced_classification_and_ranking():
    from turingbench.origin.collisions import envelope

    same = envelope([("a", "a")] * 10)
    assert same["empirical_auc_max"] == same["forced_accuracy_max"] == 0.5
    assert same["tpr_max_at_five"] == 0.05
    assert same["unavoidable_errors"] == 10
    separate = envelope([("a", "b"), ("a", "c")])
    assert separate["tpr_max_at_five"] == separate["empirical_auc_max"] == 1
    crossed = envelope([("a", "b"), ("b", "a")])
    assert crossed["equal_pairs"] == 0 and crossed["forced_accuracy_max"] == 0.5
    mixed = envelope([("a", "b"), ("a", "a")])
    assert mixed["empirical_auc_max"] == mixed["forced_accuracy_max"] == 0.75
    assert mixed["tpr_max_at_five"] == 0.525
    with pytest.raises(ValueError):
        envelope([])


def test_workbook_domains_and_extensions(capsys):
    main(["--list", "--json"])
    info = json.loads(capsys.readouterr().out)
    assert info == domain_table()
    assert set(info) == set(DOMAINS)
    assert len(CORE) == 24 and len(DOMAINS) == 30
    assert Counter(v["family"] for v in info.values()) == dict.fromkeys(
        ["behavior", "social", "writing", "visual", "extension"], 6
    )


def test_workbook_rows_link_to_real_grouped_results():
    from turingbench.origin import study_scope

    scope = study_scope.read_scope()
    assert set(scope) == set(CORE)
    assert [r["row"] for r in scope.values()] == list(range(9, 33))
    assert sum(r["pairs"] for r in scope.values()) == 79261
    assert sum(r["test"] for r in scope.values()) == 12097
    for r in scope.values():
        assert r["groups"] >= r["example_groups"] > 0
        assert r["test"] >= r["example_n"] > 0
        assert (DATA.parent / r["topic"]).is_file()
    study_scope.publish(verify=True)


def test_group_extremes_are_conservative_including_ties():
    from turingbench.origin.groupcheck import calibrators, collisions, result

    pool = calibrators([(i, 0, 1) for i in range(19)] + [(0, 2, 0)])
    assert len(pool["human"]) == 19
    assert result(pool, 2)["human_tail"] == 0.1
    assert result(pool, 3)["retained"] == ["model"]
    assert result(pool, 0)["model_tail"] == 0.1
    assert result(calibrators([(1, 0, 1)]), 8)["retained"] == ["human", "model"]
    tally = collisions(
        [dict(split=s, x=x) for s, x in [("train", [[1], [2]]), ("test", [[1], [1]]), ("test", [[3], [1]])]]
    )
    assert tally["same_human"] == 1 and tally["same_model"] == 2
    assert tally["irreducible_here"] == 1 and tally["identical_pairs"] == 1


def test_quill_contributions_survive_edits_and_utf16_offsets():
    from turingbench.origin.coauthor import (
        PERSON,
        SYSTEM,
        BadLog,
        Draft,
        portion,
        windows,
    )

    draft = Draft("P\n")
    draft.apply([{"retain": 1}, {"insert": "A🙂 "}, {"insert": {"image": "unused"}}], PERSON)
    draft.apply([{"retain": 6}, {"insert": "red blue"}], SYSTEM)
    draft.apply([{"retain": 6}, {"insert": "new"}, {"delete": 3}], PERSON)
    text, mask = draft.body()
    assert text == "A🙂 new blue"
    assert portion(text, mask) == dict(chars=9, api=4)
    assert [v[0] for v in windows(text, mask, 2)] == ["A🙂 new"]
    with pytest.raises(BadLog):
        draft.apply([{"retain": 99}], SYSTEM)


def test_curated_passages_are_self_contained_and_dated():
    from turingbench.origin import readable

    for lang in ("zh", "en"):
        row = json.loads(readable.show(lang, "test", 1, "json"))
        assert row["issued"] < "2022-01-01"
        assert row["human"] and row["ai"] and row["context"] in row["prompt"]
        assert row["human"] == readable.show(lang, "test", 1, "human")
        assert row["url"].endswith(row["book"])
        with pytest.raises(ValueError):
            readable.show(lang, "test", 0, "pair")


def test_date_cutoff_grouping_and_stable_export(tmp_path):
    a = row("fiction", "a", "p", "book", None, year=1918)
    b = row("fiction", "a", "q", "book", None, year=2021)
    assert a["case"] != b["case"]
    assert a["group"] == b["group"] and a["split"] == b["split"]
    with pytest.raises(ValueError):
        row("fiction", "a", "p", "book", None, year=2022)
    p, q = tmp_path / "a.gz", tmp_path / "b.gz"
    for f in (p, q):
        write(f, [a, b])
        assert list(read(f)) == [a, b]
    assert p.read_bytes() == q.read_bytes()
    for bad in ("../escape", "x:y", "..\\test", ""):
        with pytest.raises(ValueError):
            destination(tmp_path, bad)


def test_feature_integrity():
    assert vector(["x", "y"], {"y": 0.1, "x": 13}) == [13, 0.1]
    with pytest.raises(ValueError):
        vector(["x"], {"x": math.nan})
    with pytest.raises(ValueError):
        vector(["x"], {"x": 1, "label": "M"})
    s = schema("poster")
    record = next(read(DATA / "poster.jsonl.gz"))
    record_check(record, s)
    assert sha256(DATA / "poster.jsonl.gz") == s["sha256"]
    for fields in (
        {"year": 2022},
        {"author": "abc"},
        {"case": "path/to/file"},
        {"split": "train", "checks": {}},
    ):
        corrupted = copy.deepcopy(record)
        corrupted.update(fields)
        with pytest.raises(ValueError):
            record_check(corrupted, s)


def test_evidence_slots_keep_counterevidence_and_verify_ids():
    w = [0.123, 1.2, 1.1, 0.01, 1.07, 0.8, 0.7, 0.6, 0.5, -0.04, -0.02]
    ref = dict(
        intercept=0.1,
        pairs=100,
        terms=[
            dict(index=i, cuts=[], effect=[v], decile=[5], support=[[100, 100]], span=[0, 1])
            for i, v in enumerate(w)
        ],
    )
    keys = list(map(str, range(len(w))))
    s = dict(columns=keys, description=dict(zip(keys, keys)))
    x = [0] * len(w)
    t = evidence.table(ref, x)
    assert len(t["cells"]) == 8
    assert (sum(v[2] for v in t["cells"]) + t["rest"]) == round((sum(w) + 0.1) * 100)
    answers = evidence.target(t)
    parts = evidence.explain(ref, x, answers, s)
    assert [q["key"] for q in parts["for_model"]] == ["1", "2"]
    assert [q["key"] for q in parts["against_model"]] == ["9", "10"]
    for codes in ("XXXX", answers[0] * 4, answers[::-1], answers[:-1]):
        with pytest.raises(ValueError):
            evidence.explain(ref, x, codes, s)
    assert evidence.eligible_codes(t, answers) == evidence.LABELS
    assert evidence.target({"cells": [], "rest": 0}) == "XXXX"


def test_calibration_and_strict_abstention():
    cal = {"high": 0.9, "low": 0.1, "offset": 0, "slope": 1, "blockers": []}
    assert evidence.calibrated(0, cal, 0.1) == pytest.approx(0.1)
    assert evidence.calibrated(math.log(9), cal, 0.1) == pytest.approx(0.5)
    assert decision.decide(cal, 0.9, 0.9, [])[0] == "uncertain"
    assert decision.decide(cal, 0.95, 0.95, [])[0] == "model"
    assert decision.decide(cal, 0.95, 0.5, []) == ("uncertain", ["prior"])
    assert decision.decide(cal, 0.05, 0.05, [])[0] == "human"
    assert decision.decide(cal, 0.95, 0.95, ["short"])[0] == "uncertain"
    assert decision.decide(dict(cal, blockers=["flat"]), 0.95, 0.95, [])[0] == "uncertain"
    for prior in (0, 1, float("nan")):
        with pytest.raises(ValueError):
            evidence.calibrated(0, cal, prior)


def test_removed_term_changes_rebuild_exact_table_and_label_contradictions():
    from turingbench.origin import influence

    fields = {"columns": ["a", "b", "c"], "description": {"a": "A", "b": "B", "c": "C"}}
    ref = dict(
        intercept=0.23,
        pairs=20,
        terms=[
            dict(index=j, cuts=[], effect=[value], decile=[6], support=[[20, 20]])
            for j, value in enumerate([0.4, -0.8, 0.9])
        ],
    )
    x = [1, 2, 3]
    problem = evidence.table(ref, x)
    answer = evidence.target(problem)
    changed = influence.tasks(ref, x, answer)
    assert len(changed) == 3 and all(len(q["cells"]) == 2 for q in changed.values())
    for idx, q in changed.items():
        assert idx not in {t[0] for t in q["cells"]} and q["rest"] == 23
    with pytest.raises(ValueError):
        influence.tasks(ref, x, "ABCD")
    response = dict(
        engine="lora",
        evidence=evidence.explain(ref, x, answer, fields),
        probability=0.5,
        prior=0.5,
        label_margin=0.0,
    )
    influence.annotate(response, {0: -0.1, 1: -0.5, 2: 0.025}, dict(slope=1.0, offset=0.0), fields)
    statuses = {q["key"]: q["ablation"]["status"] for f in response["evidence"].values() for q in f}
    assert statuses == {"a": "consistent", "b": "opposite", "c": "small"}


def test_source_and_route_guards():
    assert classify.observed_language("The room is empty.") == "en"
    assert classify.observed_language("山雨刚停，花叶上还有水。") == "zh"
    assert classify.observed_language("Пример текста") == "unknown"
    for bad in ("", " " * 40, "a" * 40001):
        with pytest.raises(ValueError):
            classify.text_observation(bad, "fiction")
    with pytest.raises(ValueError):
        replay_observation("not-a-domain", 0, 1)
    with pytest.raises(ValueError):
        classify.action_type({"ms": [1], "apps": [1]})
    with pytest.raises(ValueError):
        classify.action_type({"state": [[1, 2, 3]], "actions": [1]})


def test_local_binary_and_path_guards():
    block = struct.pack("!I", 3) + b"abc"
    assert local.unpack_panels(block * 6) == [b"abc"] * 6
    for malformed in (block * 5, block * 9, block * 6 + b"x", struct.pack("!I", 5) + b"abc"):
        with pytest.raises(ValueError):
            local.unpack_panels(malformed)
    for kind in ("../file.txt", ".exe", "https://example.org", ".svg", ".html", ".mp4/../file"):
        with pytest.raises(ValueError):
            local.observe(b"x", kind, None)


def test_loopback_server_requires_same_origin_and_only_material_bytes():
    detector = classify.Detector("reference")
    server = ThreadingHTTPServer(("127.0.0.1", 0), local.handler(detector, b"<html></html>"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host = f"127.0.0.1:{server.server_port}"

    def request(path="/api/analyze?domain=fiction&kind=text", **extra):
        conn = http.client.HTTPConnection(host, timeout=5)
        headers = {
            "Host": host,
            "Origin": "http://" + host,
            "X-Origin24": "local",
            "Content-Type": "application/octet-stream",
        }
        conn.request("POST", path, body=b"a rainy morning", headers=headers | extra)
        response = conn.getresponse()
        data = response.status, json.loads(response.read())
        conn.close()
        return data

    try:
        status, body = request()
        assert status == 200 and body["domain"] == "fiction" and body["prior"] == 0.5
        assert body["engine"] == "reference" and body["decision"] == "uncertain"
        assert body["brief"]["text"] and "a rainy morning" not in body["brief"]["text"]
        assert request(Origin="https://example.org")[0] == 403
        assert request(Host="example.org")[0] == 403
        assert request("/api/analyze?kind=..%2Ftest.txt")[0] == 400
        assert request("/api/analyze?kind=text&prior=nan")[0] == 400
        assert request("/other")[0] == 404
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
