"""Prevent hidden answers, extra reply material and pseudoreplication in the 4x7 study."""

from copy import deepcopy

import pytest

from turingbench.origin import verse_archive as a
from turingbench.origin import verse_features as f
from turingbench.origin import verse_study as s
from turingbench.origin.catalog import load_json


def test_source_selection_and_no_shared_lines():
    rows, letters, body = s.source()
    assert len(rows) == 2307 and len({r["group"] for r in rows}) == 926
    assert sum(r["target"] is not None for r in rows) == 1734
    assert len({line for r in rows for line in r["lines"]}) == 9228
    assert "下平声一先" in letters["先"] and "下平声一先" not in body.get("先", [])
    assert len(letters) == 3501 and len(a.load_json(a.TABLE)) == 30
    assert sum(any(ord(c) > 65535 for c in "".join(r["lines"])) for r in rows) == 31
    assert s.study() == load_json(s.OUT / "history.json")
    sample = s.study()["panels"]["all"]["sources"]["historical"]
    assert (sample["passed"], sample["body_passed"], sample["changed"]) == (1883, 1881, 2)


def test_variants_differ_by_the_candidate_list_but_share_no_answer_fields():
    rows, _, _ = s.source()
    r = next(row for row in rows if row["target"])
    plain, hint = (a.task(r, k) for k in a.MODES)
    assert plain["sample_seed"] == hint["sample_seed"] == r["case"]
    assert plain["case"] != hint["case"] and r["options"] not in plain["instruction"]
    assert r["target"] in plain["instruction"] and r["options"] in hint["instruction"]
    assert r["lines"][0][-1] not in r["options"] and len(set(r["options"])) == 24
    modified = deepcopy(r)
    modified.update(title="X", author="Y", original=[], group="other", entry="Z")
    modified["lines"][1:] = ["wrong"] * 3
    assert hint == a.task(modified, "hint")
    with pytest.raises(ValueError):
        a.task(next(t for t in rows if not t["target"]), "hint")


@pytest.mark.parametrize("tag", ["<think>", "</think>"])
def test_tagged_verse_is_counted_as_a_failure_without_storing_text(tag):
    from turingbench.origin import challenge_generate as g

    r = a.task(s.source()[0][0], "plain")

    def chat(_):
        choice = dict(message=dict(content=tag + "ABC"), finish_reason="length")
        return dict(choices=[choice], usage=dict(completion_tokens=88, prompt_tokens=133))

    result = g.predict_one(chat, "qwen9", r)
    assert result["non_answer"] and not result["answer"] and "ABC" not in repr(result)
    record = dict(lines=[], segments=[], characters=0, nonhan=0, echo=False, **result)
    assert s.valid_metadata(record)
    assert not s.valid_metadata(dict(record, segments=[21]))
    missing = dict(record, tokens=None, clipped=None)
    original = dict(missing, request="ac0c06fb876decf1585736a7")
    assert s.valid_metadata(original)
    assert not s.valid_metadata(missing)
    assert not s.valid_metadata(dict(original, non_answer=False))
    with pytest.raises(RuntimeError, match="Unexpected non-answer"):
        g.predict_one(chat, "qwen9", dict(r, task="arithmetic"))


def test_malformed_and_echoed_continuations_never_repaired():
    pytest.importorskip("opencc")
    first = "一二三四五六七"
    lines = ["甲乙丙丁戊己庚", "子丑寅卯辰巳午", "春夏秋冬草木花"]
    assert a.parse("，".join(lines) + "。", first)["strict"]
    assert a.parse("\n".join(lines), first)["lines"] == lines
    other = a.parse("".join(lines), first)
    assert not other["strict"] and other["loose"]
    assert a.parse("𫔎" + lines[0][1:] + "\n" + "\n".join(lines[1:]), first)["strict"]
    for text in (
        "",
        "xyz",
        "说明\n" + "\n".join(lines),
        first + "，" + "\n".join(lines),
        "\n".join([first, *lines[:2]]),
    ):
        trial = a.parse(text, first)
        assert not trial["strict"] and not trial["loose"]


def test_candidate_target_rhyme_ambiguity_and_duplicate_endings():
    lookup = {"甲": ["a"], "乙": ["a", "b"], "丙": ["b"]}
    matched = s.rhyme("甲", "乙", "a", lookup)
    assert matched["passed"] and not matched["unique"]
    assert not s.rhyme("甲", "乙", "b", lookup)["passed"]
    assert not s.rhyme("乙", "乙", None, lookup)["passed"]
    assert s.rhyme("丙", "丁", None, lookup)["unchecked"]
    assert not s.rhyme("甲", "丙", None, lookup)["passed"]


def test_five_gram_repetition_excludes_other_works_by_same_author():
    v = ["甲乙丙丁戊己庚", "子丑寅卯辰巳午", "春夏秋冬草木花"]

    def item(g):
        return dict(group=g, lines=["一二三四五六七", *v])

    assert s.reuse([item(1), item(1)], "historical")["shared"] == 0
    multiple = s.reuse([item(1), item(2), item(2)], "historical")
    assert multiple["any"] == 3 and multiple["shared"] == multiple["starts"] == 27


def test_lexicon_replication_weights_and_group_tail_ties():
    v = ["一二三四五六七", "甲乙丙丁戊己庚", "子丑寅卯辰巳午", "春夏秋冬草木花"]
    lex = f.lexicon([[v, v, v, v]])
    features = f.inputs(v, lex, {})
    assert len(features) == len(f.LABELS)
    assert [features[i] for i in [0, 1, 3, 4, 6, 7]] == [0] * 6
    ranks = dict(human=[0] * 19, model=[2] * 19, usable=True)
    assert f.decide(1, 0.8, ranks)["direction"] == "model"
    assert f.decide(0, 0.95, ranks)["direction"] == "uncertain"
    assert f.decide(1, 0.2, ranks)["direction"] == "human"
    assert f.decide(2, 0.01, ranks)["direction"] == "uncertain"
    with pytest.raises(ValueError):
        f.lexicon([[v, ["七六五四三二一", *v[1:]]]])


def test_grouped_numerical_predictions_and_exact_ties():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import verse_fit as fit

    def item(p):
        return dict(probability=p, direction="uncertain")

    x = [0.1, 0.3, 0.7]
    y = [0.2, 0.3, 0.9]
    result = fit.evaluate(
        list(map(item, x)), list(map(item, y)), ["A", "B", "A"], dict(A=np.ones(5), B=np.ones(5))
    )
    assert result["ties"] == 1 and result["paired"] == pytest.approx(2.5 / 3)
    assert result["auc"] == pytest.approx((1 + 1.5 + 3) / 9)
    assert result["interval"]["auc"] == pytest.approx([result["auc"]] * 2)
    data = np.array([[[0.1, 0], [0.2, 0], [0.7, 0]], [[0.2, 0], [0.8, 0], [0.9, 0]]])
    alt = np.concatenate((data, data[:, 1:]), axis=1)
    first, second = fit.logistic(data, 0.1), fit.logistic(alt, 0.1)
    assert first["weight"] == pytest.approx(second["weight"])
    assert first["weight"][0] > 0 and first["weight"][1] == 0
