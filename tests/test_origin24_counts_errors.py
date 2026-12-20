"""Only error types from the unrestricted answers are kept, with mutually exclusive line categories."""

import json

from turingbench.origin import counts as c
from turingbench.origin import counts_errors as errors
from turingbench.origin.common import read


def fixture():
    parsed = [tuple(v) for v in [(0, 0.25, 55, 9), (1, 3, 53, 12), (2, 1, 11, 100)]]
    return [(j, v, m, h, c.rank(m, h)) for j, v, m, h in parsed]


def test_wrong_choice_versus_bad_copy():
    cells = fixture()
    prompt, expected = c.generate("abstract", cells)
    true = expected + "人类"
    assert errors.diagnose(prompt, expected, true) == {"model": ["match"], "human": ["match"]}
    a, b, decision = true.splitlines()

    def rewrite(text):
        obj = errors.diagnose(prompt, expected, "\n".join((text, b, decision)))
        assert errors.valid(obj)
        assert obj["human"] == ["match"]
        return obj["model"]

    assert rewrite("偏向模型　" + b.split("　", 1)[-1]) == ["opposite"]
    alt = c.generate("abstract", [cells[1]])[1].splitlines()[0].replace("　A ", "　B ")
    assert rewrite(alt) == ["other"]
    assert rewrite("偏向模型　" + c.EMPTY) == ["omitted"]
    assert rewrite("偏向模型　引入额外的一句说明") == ["format"]
    assert rewrite(a.replace("　A ", "　Z ")) == ["unknown"]
    assert rewrite(a.replace("　A ", "　A 另一名称")) == ["copy", "name"]
    assert rewrite(a.replace("0.25", "0.2500")) == ["copy", "notation"]
    assert rewrite(a.replace("0.25", "0.257").replace(" 55 ", " 65 ").replace(" 9 ", " 11 ")) == [
        "copy",
        "value",
        "model_count",
        "human_count",
    ]
    assert not errors.valid({"model": ["match"]})
    assert not errors.valid({"model": ["copy", "value", "value"], "human": ["match"]})
    assert not errors.valid({"model": ["copy"], "human": ["match"]})
    assert not errors.valid({"model": ["match", "name"], "human": ["match"]})


def test_diagnose_does_not_retain_the_raw_model_claim():
    for i, row in enumerate(read(c.CORPUS)):
        if i >= 60:
            break
        x = row["prompt"]
        g = row["target"][:-2]
        y = row["target"]
        assert errors.valid(a := errors.diagnose(x, g, y))
        assert errors.valid(b := errors.diagnose(x, g, "an unverified explanation"))
        assert "unverified" not in json.dumps(b)
        totals = errors.totals([a, b])
        for side in c.DIRECTIONS:
            assert totals[side + "_format"] == totals[side + "_match"] == 1
            assert sum(totals[side + "_" + k] for k in errors.MODES) == 2
