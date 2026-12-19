"""Historical checks must compare the actual answer, without disclosing it."""

import hashlib
import io

import pytest

from turingbench.origin import qa_history as q
from turingbench.origin.catalog import load_json, sha256


def test_multiple_answers_title_prefix_and_format():
    strict = q.lookup("Question A?", "It isn't ready.", "Question A?", ["Unrelated", "It is n't ready ."])
    assert all(strict.values())
    loose = q.lookup("请问：今天星期几？还有明天呢", "星期三。", "今天星期几", ["星期三"])
    assert loose == dict(title_equal=False, title_in_query=True, answer_equal=False, answer_alnum=True)
    assert not q.corroborated(dict(match=loose))
    assert not q.corroborated(dict(match=None))
    assert not q.corroborated(dict(match=q.lookup("Topic A", "yes", "Topic B", ["yes"])))
    assert not q.corroborated(dict(match=q.lookup("Topic A", "yes", "Topic A", ["yesterday", "no"])))
    with pytest.raises(ValueError):
        q.lookup("a", "  !!!", "a", [""])


def test_stream_comparison_including_boundaries_and_tail():
    line = b'{"title":"hi","answer":"yes"}'
    raw = b" " * (2**20 - 2) + line + b"\r\n\n" + line.replace(b"yes", b"no")
    for targets in [{0: None}, {1: None}, {0: None, 1: None}, {}]:
        data, size, digest = q.member_data(io.BytesIO(raw), targets, "answer")
        assert data == {i: ("hi", [["yes", "no"][i]]) for i in targets}
        assert size == len(raw) and digest == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        q.member_data(io.BytesIO(raw), {2: None}, "answer")


def test_archives_and_missing_controls_are_preserved():
    ed = q.check_editions()
    assert len(ed["registered"]) == 3 and len(ed["members"]) == 5
    assert all(r["identical"] for r in ed["members"].values())
    items = q.validated()
    result = load_json(q.SUMMARY)
    assert result["anchors"] == sha256(q.ANCHORS)
    assert result["editions"] == sha256(q.EDITIONS)
    assert result["matrix"] == q.schema("open-qa")["sha256"]
    for label, n, located, verified in [
        ("all", 7429, 6912, 6887),
        ("eli5", 4569, 4052, 4027),
        ("baike", 931, 931, 931),
        ("webtext", 1929, 1929, 1929),
    ]:
        subset = [r for r in items if label == "all" or r["archive"] == label]
        stats = q.count(subset)
        assert stats == result["coverage"][label]["all"]
        assert (stats["n"], stats["located"], stats["corroborated"]) == (n, located, verified)
        assert stats["alnum"] == verified
    test = result["test"]["all"]
    for kind, n in [("all", 1089), ("corroborated", 1011), ("other", 78)]:
        assert test[kind]["n"] == n * 2
        assert test[kind]["pairs"] == test[kind]["groups"] == n
    assert test["all"]["accepted"] == test["corroborated"]["accepted"] + test["other"]["accepted"]
    assert test["all"]["errors"] == test["corroborated"]["errors"] == 1


def test_no_hidden_source_data_or_impossible_agreement():
    entry = next(v for v in q.validated() if v["match"] and v["match"]["answer_equal"])
    source = next(r for r in q.matrix("open-qa") if r["case"] == entry["case"])
    for change in [
        dict(forum_id="hidden"),
        dict(match=None),
        dict(match={**entry["match"], "answer_alnum": False}),
    ]:
        with pytest.raises(ValueError):
            q.validate_one({**entry, **change}, source)


def test_english_addenda_keep_the_denominator():
    from turingbench.origin import qa_more as m

    assert m.remove_tag(" [ELI5]: My question") == "My question"
    assert m.remove_tag("(eliF), words") == "words"
    assert m.remove_tag("ELI5 ELI5 water") == "ELI5 water"
    assert m.remove_tag("Eliford questions ELI5") == "Eliford questions ELI5"
    assert m.remove_tag("What is ELI5?") == "What is ELI5?"
    assert len(list(m.declarations())) == 66
    t = load_json(m.SUMMARY)
    assert t["anchors"] == sha256(q.ANCHORS)
    assert t["more"] == sha256(m.EVIDENCE)
    assert t["revisions"] == sha256(m.REVISIONS)
    items = m.validated()
    assert len(items) == 7429 and sum(map(m.union, items)) == 6950
    for field in ["answer_equal", "answer_alnum"]:
        value = m.counts(items, field)
        assert value == t["coverage"][field]["all"]["all"]
        assert [value["stages"][k]["added"] for k in m.STAGES] == [6887, 0, 60, 0, 3]
        assert value["remaining"] == 479
    assert t["test"]["all"]["all"] == load_json(q.SUMMARY)["test"]["all"]["all"]
    assert t["test"]["all"]["corroborated"]["pairs"] == 1017
    assert t["test"]["all"]["other"]["pairs"] == 72


def test_dated_arrow_coverage_includes_the_unavailable_cases():
    from turingbench.origin import qa_cache as cache

    docs = cache.validated()
    table = load_json(cache.SUMMARY)
    assert len(docs) == 7429
    assert table["evidence"] == sha256(cache.EVIDENCE)
    assert table["revisions"] == sha256(cache.EDITIONS)
    assert table["previous"] == sha256(cache.qa_more.EVIDENCE)
    for k, item in table["coverage"].items():
        assert cache.counts([z for z in docs if k == "all" or z["split"] == k]) == item
        assert item["total"] + item["remaining"] == item["n"]
        assert item["total"] == item["previous"] + item["newly_confirmed"]
    all_rows = table["coverage"]["all"]
    assert (all_rows["located"], all_rows["answer_id"], all_rows["newly_confirmed"]) == (4569, 4535, 446)
    assert (all_rows["total"], all_rows["remaining"]) == (7396, 33)
    assert table["test"]["all"]["other"]["pairs"] == 5
    assert table["test"]["all"]["corroborated"]["accepted"] == 1907
    assert table["test"]["all"]["all"] == load_json(q.SUMMARY)["test"]["all"]["all"]


def test_cached_title_and_answer_must_refer_to_the_same_post():
    from turingbench.origin import qa_cache as cache

    a = dict(context="Why do leaves fall? At dawn", human="Seasonal changes.")
    z = dict(a_id=["B", "A"], text=["Other", "Seasonal changes."])
    good = cache.compare(a, "A", "Why do leaves fall?", z)
    assert good["answer_id"] and good["match"]["answer_equal"]
    assert not cache.compare(a, "B", "Why do leaves fall?", z)["match"]["answer_equal"]
    assert not cache.compare(a, "C", "Why do leaves fall?", z)["answer_id"]
    fake = dict(case="example", part="train", **good)
    old = dict(case="example", source_part="train")
    cache.check_record(old, fake)
    for value in [dict(part="validation"), dict(answer_id=False), dict(answer="private")]:
        with pytest.raises(ValueError):
            cache.check_record(old, {**fake, **value})
