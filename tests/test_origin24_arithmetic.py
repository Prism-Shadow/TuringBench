"""Checks for the arithmetic annotations, including correct final answers with false equations."""

from fractions import Fraction

import pytest

from turingbench.origin import sum_checks as s
from turingbench.origin import sum_study as t
from turingbench.origin.catalog import load_json
from turingbench.origin.sum_archive import task


def test_bounded_expression_and_safe_rejection():
    t1, y = s.equation(" - (1,200 + .5) ÷ 2 − 0.05 = −600.30")
    assert s.calculate(t1) == y == Fraction(-6003, 10)
    assert s.calculate(s.equation("30/5/2=3")[0]) == 3
    assert s.equation("3/4=3/4")[1] == Fraction(3, 4)
    for expr in (
        "2**8=256",
        "3=1=3",
        "2^3=8",
        "0b1=1",
        "1,23+1=124",
        "3 5=35",
        "*(3)=5",
        "12()=12",
        "(" * 64 + "4" + ")" * 64 + "=4",
        "x=8",
        "(2-4=2",
        "3=1/0",
    ):
        with pytest.raises(ValueError):
            s.equation(expr)
    q = s.parse_output("30/0=3\nFINAL: 3")
    a = s.check(q, 3)
    assert a["correct_with_error"] and a["undefined"] == 1 and not a["sound"]


def test_equations_and_final_answer_are_different_questions():
    a = s.check(s.parse_output("2+3=6\n6+3=9\nFINAL: 9"), 9)
    b = s.check(s.parse_output("2+3=5\n5+3=8\nFINAL: 8"), 9)
    c = s.check(s.parse_output("2+3=5\nFINAL: 9"), 9)
    d = s.check(s.parse_output("3.01-1=2\nFINAL: 2"), 2)
    assert a["correct_with_error"] and a["unequal"] == 1 and a["last_match"] and not a["verified"]
    assert b["coherent_wrong"] and b["valid_wrong"] and not b["correct_with_error"]
    assert c["sound"] and c["correct_bad_link"] and not c["verified"]
    assert d["near"] == 1 and d["correct_with_error"]
    assert not s.check(s.parse_output("FINAL: 5"), 5)["sound"]
    assert s.parse_output("It is 5")["final"] is None
    assert s.parse_output("2+3=5")["final"] is None
    assert s.parse_output("Answer: 3")["final"] == "3"
    assert not s.parse_output("Answer: 3")["bare"]
    assert s.check(s.parse_output("3=3\nFINAL: 3"), 3)["without_operation"] == 1


def test_distinguish_two_forms_that_work_once():
    def tree(x):
        return s.Arithmetic(x).parse()

    assert s.equivalent(tree("7-(2-4)"), tree("4+7-2"))
    assert s.equivalent(tree("7/(2/4)"), tree("(7*4)/2"))
    assert s.equivalent(tree("5*4+5*7"), tree("5*(7+4)"))
    assert not s.equivalent(tree("2+2"), tree("2*2"))
    r = dict(source="svamp", digits=["2", "4", "8"], equations=["4*2=8"], final="8", case="demo")

    def model(raw):
        return dict(**s.parse_output(raw), tokens=3, clipped=False)

    q, k = t.evaluate(r, dict(direct=model("7"), listed=model("4+4=8\nFINAL: 8")))
    assert k == "not_equivalent" and q["verified_not_equivalent"] and q["listed_only"]
    assert t.selection({**r, "digits": ["2", "2", "4"]}) == "repeated_input"
    assert t.selection({**r, "digits": ["2", "3"]}) == "outside_input"
    assert t.selection({**r, "equations": ["4*2=7"]}) == "reference_error"


def test_two_modes_share_seed_and_never_see_register():
    one = {"case": "p", "source": "svamp", "final": "76543", "equations": ["76543=76543"]}
    d = task("What is the total?", one, "direct")
    z = task("What is the total?", one, "listed")
    assert d["sample_seed"] == z["sample_seed"] and d["case"] != z["case"]
    assert all(
        "76543" not in x["instruction"] and x["instruction"].endswith("What is the total?") for x in (d, z)
    )


def test_history_on_original_annotations():
    q = t.reconcile()
    report = load_json(t.HOME / "history.json")
    assert {k: t.history(v) for k, v in q.items()} == report
    assert report["svamp"]["inconsistent"] == [[680, 1]]
    assert report["svamp"]["symbolic_input"]["eligible"] == 990
    assert report["svamp"]["different_questions"] == dict(groups=201, items=549)
    m = report["gsm"]["counts"]
    assert m["marked"] == 4282 and m["unequal"] == 0
    assert m["no_equation"] == 18 and m["sound"] - m["last_match"] == 93
