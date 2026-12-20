"""Distinct snapshots, positive controls and hidden answer tests without private prompts."""

from collections import Counter

import pytest

from turingbench.origin import referents as r
from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import RELEASE, read


def test_source_snapshots_language_and_direction_totals():
    files = [j for j in read(RELEASE / "sources/files.jsonl.gz") if j["study"] == "referents"]
    assert {v["name"].split("/")[-1]: v["sha256"] for v in files} == r.HASHES
    assert len(files) == 9 and max(v["asof"] for v in files) < "2022"
    index = load_json(r.INDEX)
    data = list(read(r.LABELS))
    assert len(data) == index["n"] == 3746 and sha256(r.LABELS) == index["tasks"]
    assert index["audit"]["zh"]["id_mismatch"] == 41
    assert index["audit"]["en"]["unique_id"] == 7498
    assert all(
        set(v)
        == set(
            "case group wording language kind topic y nearest most depth distance speaker mentions split".split()
        )
        for v in data
    )
    ref = load_json(r.SUMMARY / "baseline.json")
    for language, pairs, both, earlier in [("zh", 1012, 805, 9), ("en", 111, 695, 106)]:
        pair = ref[language]["paired"]
        assert pair["units"] == pairs and pair["counts"]["nearest"] == pairs * 2
        same = ref[language]["both"]
        assert same["units"] == both
        assert same["counts"]["nearest"] == both - earlier
        assert same["panels"]["earlier"]["groups"] == earlier
        assert same["balanced"]["nearest"] == 0.5
        if earlier < 20:
            assert "groups_ci" not in same["panels"]["earlier"]


def test_only_reconstructed_chains_and_observed_names():
    assert r.co_spans([("海", "(2"), ("边", "2)"), ("它", "(3)")]) == [("2", 0, 2), ("3", 2, 3)]
    assert not r.co_spans([("海", "(2"), ("边", "3)")])
    assert not r.co_spans([("它", "(2")])
    base = [
        {
            "turn_id": 0,
            "user_utterance": "姐姐好",
            "system_utterance": "请看海岛",
            "system_actions": [["Recommend", "景点", "名称", "海岛"]],
        },
        {"turn_id": 1, "user_utterance": "那里在哪儿", "system_utterance": "只供核对", "system_actions": []},
    ]
    forms = [
        {"turn": 0, "usr": {"transcript": "姐姐好", "phenomena": "无"}, "sys": {"sent": "请看海岛"}},
        {
            "turn": 1,
            "usr": {"transcript": "那里在哪儿", "phenomena": "指代", "transcript_complete": "海岛在哪儿"},
            "sys": {"sent": "只供核对"},
        },
    ]
    turns = [
        ("user", "姐姐好", []),
        ("system", "请看海岛", [("0", 2, 4)]),
        ("user", "那里在哪儿", [("0", 0, 2)]),
        ("system", "只供核对", []),
    ]

    def candidates():
        return list(
            r.chinese_candidates(
                dict(dialogue=base), dict(goal_id="test", split="dev", dial=forms), turns, Counter()
            )
        )

    (q,) = candidates()
    assert q.marked == "【那里】在哪儿" and q.target == "海岛"
    assert q.history == ("姐姐好", "请看海岛")
    forms[1]["usr"]["transcript_complete"] = "小河在哪儿"
    assert candidates() == []
    forms[1]["usr"]["transcript_complete"] = "海岛在哪儿"
    base[0]["system_actions"] = []
    assert candidates() == []


def test_explicit_person_link_and_invalid_offsets():
    person = dict(text="Jordan", turn_id=1, span=dict(start=5, end=11))
    pronoun = dict(text="him", turn_id=2, span=dict(start=6, end=9))
    rows = [
        dict(
            number=1, utterance="Call Jordan.", named_entities={"person": [person]}, references={}, links=[]
        ),
        dict(
            number=2,
            utterance="Found him.",
            named_entities={},
            references={"personal_pronoun": [pronoun]},
            links=[[person, pronoun]],
        ),
    ]

    def candidates():
        return list(r.english_candidates("calling", "test", dict(turns=rows, split="test"), Counter()))

    (q,) = candidates()
    assert q.marked == "Found 【him】." and q.target == "Jordan"
    person["span"]["end"] += 1
    assert not candidates()
    person["span"]["end"] -= 1
    rows[1]["number"] = 3
    assert not candidates()


def test_contrast_pairs_are_distinct_and_reversible():
    def make(name, doc, other=None):
        history = (f"Call {name}.",) if not other else (f"Call {name}.", f"Call {other}.", "Okay.")
        return r.Question(
            "en", "calling", doc, history, "Call 【him】?", name, (name, other) if other else (name,), "train"
        )

    q = make("Jordan", "abc")
    p = make("Morgan", "bcd")
    assert not list(r.pairing([q, make("Jordan", "z")]))
    assert not list(r.pairing([q, make("Morgan", "abc")]))
    assert len(list(r.pairing([q, p]))) == 1
    assert not r.allowed("Joseph Ray", "Oscar Ray", "en")
    assert not r.allowed("海", "海岛", "zh")
    conflict = make("Jordan", "efg", "Morgan")
    assert conflict.competitor() == "Morgan"
    entry, private = r.label(conflict, "both", "Morgan", "test")
    assert entry["nearest"] != entry["y"] and entry["distance"] == 3
    assert set(private) == {"case", "history", "current", "options", "language"}


def test_no_history_is_an_identical_query_and_ties_abstain():
    pytest.importorskip("scipy")
    from turingbench.origin import referent_study as study
    from turingbench.origin import referent_tasks as task

    items = task.tasks()
    assert len(set(z for row in items for z in task.tags(row))) == 10115
    one = dict(options=["新月", "飞鸟"], language="zh", current="【它】在哪里？", history=["甲", "新月"])
    two = dict(one, history=["乙", "飞鸟"])
    assert task.prompts(one, "blank") == task.prompts(two, "blank")
    assert task.prompts(one, "full") != task.prompts(two, "full")
    assert "甲" not in task.prompts(one, "previous")[0]
    assert study.collapse([[-1, -3], [-3, -1]])["choice"] == 0
    assert study.collapse([[-1, -3], [-1, -3]])["choice"] == -1
    assert study.collapse([[-1, -5], [-2, -1]])["consistent"] == 1
