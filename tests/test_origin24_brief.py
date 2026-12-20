"""Briefs remain useful without quoting material. Full results can still carry the original excerpts."""

import json

from turingbench.origin import brief
from turingbench.origin.__main__ import replay_observation, saved_result


def test_replay_summary_retains_the_verdict_but_not_values_quoted_as_examples():
    r = saved_result(replay_observation("personal-essay", 0, 1))
    r["evidence"]["for_model"][0]["examples"] = ["test-private-data"]
    out = brief.attach(r)
    note = out["brief"]["text"]
    assert "证据不足" in note and "44.7%" in note
    assert "测试预测重放" in note and "偏模型" in note and "偏人类" in note
    assert "test-private-data" not in note and "test-private-data" in json.dumps(out)
    assert "brief" not in r


def test_opposing_or_tiny_ablations_are_not_a_main_reason():
    entry = dict(measurement="字符数", value=83, effect=0.8)
    for status in ("weak", "opposite"):
        assert brief.line(dict(entry, ablation=dict(status=status, effect=1)), "lora", 1) is None
    assert brief.line(dict(entry, ablation=dict(status="consistent", effect=-0.4)), "lora", 1) is None


def test_text_note_never_includes_passage_or_filename_even_in_surface_checks():
    r = saved_result(replay_observation("personal-essay", 0, 1))
    r.update(
        engine="review",
        filename="private-sample-name",
        surface_note="用于参考。",
        surface_reference=r["evidence"],
    )
    r["surface_reference"]["for_model"][0]["examples"] = ["private-token"]
    r["evidence"] = dict(
        for_model=[
            dict(fragment="A", effect=0.1, without=0.2, excerpt="private-sentence"),
            dict(fragment="B", effect=0.8, without=0.1, excerpt="private-strong"),
        ],
        against_model=[dict(index=3, effect=-0.2, neutral=0.6, excerpt="private-string")],
    )
    data = brief.build(r)
    assert "private" not in json.dumps(data)
    assert "片段 B" in data["text"] and "第 3 段" in data["text"]
    assert "同领域语料参照" in data["text"]
    assert "100.0%" not in brief.percent(0.999999)
    assert brief.percent(0.000001) != "0.0%"


def test_shift_report_matches_profile_and_keeps_frozen_verdict():
    from turingbench.origin import transfer_note

    saved = saved_result(replay_observation("context-recall", 0, 1))
    out = brief.attach(saved)
    assert "CrossWOZ" in out["brief"]["text"] and "0.187" in out["transfer"]["warning"]
    assert out["decision"] == saved["decision"] and out["probability"] == saved["probability"]
    background = transfer_note.study("context-recall", "review")
    assert "0.199" in background["warning"] and "67.6%" in background["warning"]
    assert [a["key"] for a in background["archives"]] == [
        "test",
        "crosswoz",
        "service-standard",
        "service-concise",
    ]
    assert "另一批咨询" in background["summary"]
    assert all(0 < v["n"] <= 1200 for a in background["archives"][2:] for v in a["rows"])
    assert background["archives"][1]["rows"][0]["n"] == 370
    assert transfer_note.study("architecture", "direct")["warning"] is None
    assert transfer_note.study("python", "review") is None
    assert transfer_note.study("context-recall", "reference") is None


def test_voice_transfer_uses_matched_speakers_and_withholds_identity():
    from turingbench.origin import transfer_note

    example = saved_result(replay_observation("speech", 0, 0))
    report = brief.attach(example)
    assert report["decision"] == example["decision"]
    assert "LibriSeVoc" in report["brief"]["text"]
    for engine in ("reference", "lora"):
        transfer = transfer_note.study("speech", engine)
        assert "说话人身份" in transfer["condition"]
        assert "16 位量化" in transfer["summary"]
        assert ("84.3%" if engine == "lora" else "88.5%") in transfer["summary"]
        assert [v["key"] for v in transfer["archives"]] == ["native", "matched", "narrow"]
        for archive in transfer["archives"]:
            rows = archive["rows"]
            assert len(rows) == len({r["generator"] for r in rows}) == 6
            assert {(r["n"], r["groups"]) for r in rows} == {(13201, 221)}
            assert len({r["issued_fpr"] for r in rows}) == 1
            assert all(0 <= r["auc"] <= 1 for r in rows)
