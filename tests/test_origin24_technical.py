"""Only unprompted continuation terms may have independent support in a different historical passage."""

import pytest

from turingbench.origin import technical as t
from turingbench.origin.catalog import load_json, sha256
from turingbench.origin.common import read


def test_introduced_identifiers_must_be_distinct_and_not_echo_the_prompt():
    v = t.terms("HTTP API f32 lang::build_data a.b CDView run() 12.2 Python 条件写法")
    assert {"http", "api", "f32", "lang::build_data", "a.b", "cdview", "run"} == v["names"]
    assert v["numbers"] == {"12.2"} and "python" in v["words"]
    assert {"写法", "条件", "件写"} <= v["words"]
    m = t.details(
        "If HTTP and CSV disagree, use myCode. CSV wins.",
        {"http"},
        {"csv", "mycode"},
        {"mycode"},
        set(),
        {"csv"},
        (set(), set()),
    )
    assert m["names"] == 2 and m["identifiers"] == m["exclusive_names"] == 1
    assert m["condition"] == 1 and m["shared"] == 1 and m["specific"] == 1
    assert t.has_condition("When CSV fails, this narrow rule misses the condition.") == 0
    assert t.has_condition("When CSV fails, use another format.", extended=True) == 1
    assert t.has_condition("If CSV fails, use another format.", absent={"csv"}) == 0
    assert t.has_condition("If it works, use this. CSV is an alternative.") == 0
    assert t.has_condition("如果超过32个单位，取消运行。") == 1
    assert t.references("PEP 8, PEP-8, SE-0012 RFC 1 Rust RFC 12", "go.zip") == {
        ("pep", 8),
        ("se", 12),
        ("rfc", 12),
    }


def test_overlap_blocks_and_control_identity():
    text = " ".join(["only", "alphaBeta"] + ["one"] * 23)
    other = " ".join(["only", "alphaBeta"] + ["two"] * 23)
    different = " ".join(["decoy"] * 25)

    def sample(case, doc, context, target):
        return dict(
            domain="technical-blog",
            case=case,
            group="g" + doc,
            archive="go.zip",
            doc=doc,
            lang="en",
            context=context,
            text={k: target for k in t.VERSIONS},
        )

    rows = [
        sample("aa", "x", "this", text),
        sample("ab", "x", text, other),
        sample("ac", "y", "alternative", different),
    ]
    a, b, c = list(t.comparisons(rows, set()))
    assert (a["reference_parts"], a["reference"]) == (1, 25)
    assert a["other"] == "y" and a["equal"]["human"]["identifiers"] == 1
    assert b["equal"]["human"]["identifiers"] == 0
    assert c["reason"] == "no_reference"
    assert t.prefix("aa bb 5.2 cc!", 3) == "aa bb 5.2"
    with pytest.raises(ValueError):
        t.prefix("aa", 2)


def test_public_records_are_numeric_and_reproduce_design():
    meta = load_json(t.INDEX)
    assert meta["sha256"] == sha256(t.MEASURES)
    assert meta["proposal_numbers"] == dict(pep=576, rfc=511, se=336)
    rows = list(read(t.MEASURES))
    assert len(rows) == 783
    assert sum(r["reason"] == "kept" for r in rows) == 712
    assert all(not (r.keys() & {"text", "context", "locator", "author", "source"}) for r in rows)
    assert all(type(v) is int for q in rows if "equal" in q for z in q["equal"].values() for v in z.values())
    results = load_json(t.SUMMARY)
    assert results["comparisons"] == 6
    assert results["domains"]["architecture"]["matched"]["specific"]["interval"][1] < 0
    assert results["domains"]["technical-blog"]["matched"]["condition"]["interval"][1] > 0


def test_mean_weights_and_minimum_clusters():
    np = pytest.importorskip("numpy")
    from turingbench.origin import technical_study as study

    x = np.zeros((30, 5))
    x[:, 1:] = 0.25
    x[0, 0] = 1
    f = study.comparison(x, np.arange(30), True)
    assert f["difference"] == pytest.approx(0.25 - 1 / 30)
    assert f["se"] == pytest.approx(1 / 30)
    assert study.comparison(x, [0] * 30, True)["interval"] is None
    with pytest.raises(ValueError):
        study.comparison(x[:, :4], np.arange(30))
