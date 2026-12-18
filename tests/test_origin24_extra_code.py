"""Exceptional inputs, type preservation, missing output and repeated trials."""

from __future__ import annotations

import pytest

from turingbench.origin import extra_tests as ex


def test_literal_examples_remove_originals_and_duplicate_inputs():
    task = dict(case="example", entry="f", locator="HumanEval/123", split="external")
    values = [[(i,)] for i in range(150)]
    result = list(range(150))
    supplied = {123: dict(entry_point="f", test=f"inputs={values!r}\nresults={result!r}")}
    meta = {123: dict(entry_point="f", base_input=[[[0]]], plus_input=values[1:] + values, atol=0)}
    tag, rows, tol = ex.choose(task, meta, supplied)
    assert tag == "eligible" and len(rows) == 96 and tol == 1e-6
    assert 0 not in {i for i, _, _ in rows}
    assert all(args == [(v,)] and i == v for i, args, v in rows)
    assert ex.choose(task, meta, supplied)[1] == rows
    assert ex.choose(dict(task, entry="other"), meta, supplied)[0] == "interface"
    with pytest.raises(ValueError):
        list(ex.literals("inputs=[object()]\nresults=[0]"))
    with pytest.raises(ValueError):
        list(ex.literals("inputs=[1,2]\nresults=[1]"))
    assert len(list(ex.batches([(i, [i], "abc" * 1200) for i in range(12)]))) == 2


def test_tally_makes_missing_calls_visible_and_never_runs_on_the_host():
    assert [len(b) for b in ex.batches([(i, [], 0) for i in range(1025)])] == [512, 512, 1]

    def guest(source, debug):
        assert debug and "_tb_call=f" in source
        return "pass", b"TB_RESULT pdeppepppp\n", b"", 44

    source = "def f(a):\n    return a"
    examples = [(n, [n], n) for n in range(10)]
    result = ex.check(guest, source, "f", examples, 1e-6)
    assert result["first"] == {"different": 1, "exception": 2}
    assert result["final"] == "conflict" and result["counts"]["exception"] == 2
    unanswered = ex.check(lambda *a, **kw: ("fuel", b"", b"", 0), source, "f", examples, 1e-6)
    assert unanswered["errors"] == {"fuel": 10} and unanswered["final"] == "unknown"
    row = dict(
        eligibility="eligible",
        split="external",
        original={m: "pass" for m in ex.SOURCES},
        indices=list(range(10)),
        extra={m: unanswered if m == "human" else result for m in ex.SOURCES},
    )
    ex.validate(row)
    assert ex.counts([row], "ai")["bounds"] == [1.0, 1.0]
    assert ex.counts([row], "human")["bounds"] == [0.0, 1.0]
    with pytest.raises(ValueError):
        ex.validate(dict(row, indices=list(range(11))))
    with pytest.raises(ValueError):
        ex.check(guest, source, "wrong.name", examples, 1e-6)
