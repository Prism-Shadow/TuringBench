"""Recover music evidence from individual notes, validate the split and both independent readers."""

from __future__ import annotations

import csv
import json
import shutil
import struct
import subprocess
from collections import Counter
from itertools import groupby

import pytest

from turingbench.origin import chorale_archive as archive
from turingbench.origin import chorale_listen as listen
from turingbench.origin import chorale_measure as measure
from turingbench.origin import chorale_score as music
from turingbench.origin.catalog import load_json
from turingbench.origin.common import RELEASE, read

BASE = archive.BASE


def variable(t):
    result = [t & 127]
    while t >= 128:
        t >>= 7
        result.append(128 + (t & 127))
    return bytes(reversed(result))


def smf(parts):
    data = b"MThd" + struct.pack(">IHHH", 6, 1, 5, 480)
    tracks = [b"\x00\xff\x58\x04\x04\x02\x18\x08"]
    for part in parts:
        raw = b""
        for key, items in groupby(part):
            raw += bytes([0, 144, key, 75]) + variable(120 * len(list(items))) + bytes([128, key, 0])
        tracks.append(raw)
    for track in tracks:
        chunk = track + b"\x00\xff\x2f\x00"
        data += b"MTrk" + struct.pack(">I", len(chunk)) + chunk
    return data


def test_kern_and_midi_notes():
    assert music.kern_token("4CC#;") == (37, 8)
    assert music.kern_token("8.bb-") == (82, 6)
    assert music.kern_token("[2.r") == (0, 24)
    assert music.kern_token("16g#XJJ]") == (68, 2)
    assert music.kern_token("0c") == (60, 64)
    assert music.kern_score("*M3/4\n") is None
    v = [[k] * 40 + [k + 2] * 56 for k in [72, 65, 60, 48]]
    original = smf(v)
    assert music.midi_score(original) == v
    for payload in [
        original[:8],
        original[:-1],
        original + b"?",
        original.replace(b"\x58\x04\x04", b"\x58\x04\x03"),
        original.replace(b"\x90", b"\x99"),
    ]:
        with pytest.raises(ValueError):
            music.midi_score(payload)
    den, events = music.analyze(v)
    assert events == [(40, 0, 1, 7), (40, 0, 2, 0), (40, 0, 3, 0), (40, 2, 3, 0)]
    assert den["parallel"] == (4, 6)
    assert den["together"] == (1, 1)
    assert music.excerpt([[64] * 95] * 4) is None
    assert music.excerpt([[64] * 100] * 4)[0] == 0
    assert music.excerpt([[0] + [64] * 103] * 4)[0] == 4


def test_melody_transposition_repeats_and_transitive_closure():
    family = measure.Melodies()
    first = [60, 63, 67, 64, 68, 69, 71, 73, 74, 65, 64, 71, 72, 61]
    second = [65, 67, 70, 63, 67, 68, 72, 79, 76, 77, 73, 74, 75, 76]
    family.add("a", first)
    family.add("b", second)
    assert family.root("a") != family.root("b")
    family.add("c", [p + 2 for p in first + second for _ in range(2)])
    assert family.root("a") == family.root("b") == family.root("c")
    with pytest.raises(ValueError):
        family.add("a", first)


def test_coconet_onset_uses_quarter_tempo_and_ignores_timing_gaps():
    header = "pitch,onset,offset,note_length\n"
    data = header + "60,0,123,123\n0,123,125,2\n61,125,210,85\n"
    voice, error, reason = archive.coco_voice(data, 120)
    assert not reason and error == 0 and voice == [60] * 4 + [61] * 124
    assert archive.coco_voice(data + "62,134,140,6\n", 120)[-1] == "onset"
    assert archive.coco_voice(header + "60,4000,4100,100\n", 120)[-1] == "boundary"


def test_provenance_and_counts():
    sources = {r["name"]: r for r in read(RELEASE / "sources/files.jsonl.gz") if r["study"] == "chorale"}
    assert len(sources) == 28
    assert {k: sources[k]["sha256"] for k in archive.ARCHIVES} == archive.ARCHIVES
    assert sources["sapp-2021.zip"]["license"] == "CC-BY-NC-SA-4.0"
    assert sources["sapp-2021.zip"]["asof"] == "2021"
    info = load_json(BASE / "summary.json")
    assert info["votes"]["total"] == [list(v) for v in archive.VOTES]
    assert info["votes"]["retained"][-1] == [3952, 2261]
    assert info["all"]["panels"]["bach"]["flagged"] == 14
    assert [info["coverage"][p]["retained"] for p in archive.PANEL] == [301, 489, 684, 24000]
    folds = listen.fold_map()
    assert len(folds) == 25474
    groups = {}
    with measure.TABLE.open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            assert int(r["fold"]) == groups.setdefault(r["group"], int(r["fold"]))
            assert int(r["parallel_n"]) == int(r["fifth"]) + int(r["octave"])
    assert len(groups) == 20551
    assert len(info["all"]["differences"]) == 24
    for stage in ("all", "omit_largest"):
        stats = info[stage]
        for k in ("ks", "coco", "extension"):
            assert stats["differences"][f"{k}-parallel"]["family_interval"][0] > 0
        assert stats["ranking"]["coco-coco"]["auc"]["value"] > stats["ranking"]["coco-ks"]["auc"]["value"]


def test_published_example_recovers_both_estimates_from_notes():
    song = next(r for r in read(archive.scores("bach")) if r["id"] == "bach-364")
    report = listen.inspect(smf(song["satb"]))
    assert report["matched_folds"] == [1] and "相反" in report["conclusion"]
    assert report["counts"]["parallel"] == (1, 69)
    assert report["models"]["ks"]["score"] == pytest.approx(0.8030544341)
    assert report["models"]["coco"]["score"] == pytest.approx(0.1219154574)
    assert listen.flags(0.20, 0.80).startswith("两个比较方向相反")
    assert "保留" in listen.flags(0.73, 0.07)


def test_group_rank_comparisons_against_expanded_data():
    np = pytest.importorskip("numpy")
    scipy = pytest.importorskip("scipy.stats")
    from turingbench.origin import chorale_fit as fit

    p = np.array([0.2, 0.8, 0.3, 0.9, 0.8, 0.1])
    v = np.array([3, 4, 5, 1, 4, 9])
    w = np.array([[1, 1, 2, 1, 1, 0], [2, 3, 1, 1, 4, 5]])
    values = fit.Ranking(p, np.arange(3), np.arange(3, 6)).stats(w)
    spearman = fit.rank_correlation(p, v, w)
    for i, row in enumerate(w):
        a = np.repeat(p[:3], row[:3])
        b = np.repeat(p[3:], row[3:])
        assert values[i, 0] == pytest.approx(np.mean([(x < y) + 0.5 * (x == y) for x in a for y in b]))
        assert values[i, 1] == pytest.approx((np.mean(a**2) + np.mean((1 - b) ** 2)) / 2)
        assert spearman[i] == pytest.approx(scipy.spearmanr(np.repeat(p, row), np.repeat(v, row)).statistic)
    info = load_json(BASE / "summary.json")
    data = fit.load()
    for source in fit.LEARN:
        for fold, model in enumerate(info["all"]["models"][source]):
            used = fit.training_set(data, source, fold)
            assert not (set(data.family[used]) & set(data.family[data.fold == fold]))
            assert Counter(data.panel[used]) == {"bach": model["n"][0], source: model["n"][1]}


def test_offline_replay_includes_only_local_scripts():
    html = listen.DEST.read_text(encoding="utf8")
    assert "connect-src 'none'" in html and "<script src" not in html and "@@" not in html
    assert "innerHTML" not in html
    node = shutil.which("node")
    if node is None:
        return
    major = int(subprocess.check_output([node, "--version"], text=True).lstrip("v").split(".")[0])
    if major < 20:
        return
    data = json.loads(subprocess.check_output([node, str(RELEASE / "check-music.cjs")], text=True))
    assert (data["flags"], data["scores"], data["measurements"]) == (8669, 50948, 203792)


def test_phrase_context_and_hold_sensitivity():
    from turingbench.origin import chorale_boundaries as check

    marks = load_json(check.CONTEXT)
    assert (
        len(marks) == 14 and sum(r["fermata"] for r in marks) == 6 and sum(r["section"] for r in marks) == 2
    )
    example = next(r for r in marks if r["id"] == "bach-364")
    assert example["fermata"] and example["section"] and example["grid"] == 64
    assert example["bwv"] == "BWV 417"
    chords = [[72] * 4 + [84] * 92, [68] * 96, [63] * 96, [53] * 4 + [65] * 92]
    assert check.without(chords) == [(1, 1), (0, 0), (0, 0), (0, 0), (0, 1)]
    data = load_json(check.REPORT)["results"]
    for name in check.RULES:
        assert all(data[panel][name]["mean"] > data["bach"][name]["mean"] for panel in archive.PANEL[1:])
    assert data["bach"]["both_removed"]["events"] == 7
    assert data["coco"]["both_removed"]["events"] == 3073


def test_local_score_does_not_invent_missing_opportunities():
    r = listen.inspect(smf([[p] * 96 for p in (71, 65, 58, 54)]))
    assert "models" not in r and "保留意见" in r["conclusion"]
