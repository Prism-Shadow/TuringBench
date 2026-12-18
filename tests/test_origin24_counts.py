"""Controls for the archive-only, count-conditioned Chinese evidence reader."""

import math

import pytest

from turingbench.origin import counts as c
from turingbench.origin import counts_reader as reader
from turingbench.origin.catalog import DOMAINS, load_json, sha256
from turingbench.origin.common import read


def cell(j, a, h, v=0):
    return [j, v, a, h, c.rank(a, h)]


def test_cross_fit_uses_matching_sides_and_never_dev():
    pytest.importorskip("numpy")
    from turingbench.origin import counts_fit as train

    width = len(c.definition("books")["columns"])
    rows = [
        dict(
            case=str(i), group=f"g{i // 2}", split="train", x=[[0] * width, [int(i >= 1)] + [0] * (width - 1)]
        )
        for i in range(18)
    ]
    ref = train.fit("books", rows)
    assert ref["terms"] == [dict(column=0, cuts=[1.0], cells=[[0, 17, 9], [17, 0, 9]], span=[0.0, 1.0])]
    assert c.clues(ref, [0] * width) == [cell(0, 0, 17)]
    assert c.clues(ref, [1] * width) == [cell(0, 17, 0, 1)]
    stats = {}
    out = list(train.samples("books", rows, stats))
    assert len(out) == 36
    for r in out:
        i = c.fold(r["group"])
        subset = [q for q in rows if c.fold(q["group"]) != i]
        assert stats["folds"][str(i)]["reference"] == len(subset)
        x = rows[int(r["case"])]["x"][r["side"]]
        expected = c.item("books", train.fit("books", subset), x)
        assert expected["prompt"] == r["prompt"]
        assert expected["reason"] + c.CHOICES[r["side"]] == r["target"]
    rows[0]["split"] = "dev"
    with pytest.raises(ValueError, match="training"):
        train.fit("books", rows)


def test_cut_right_minimum_discordant_pairs_groups_and_sign_tie():
    ref = dict(
        columns=list(range(7)),
        terms=[
            dict(column=j, cuts=[0.5], cells=[[9, 0, 5], v])
            for j, v in enumerate(
                [[7, 0, 4], [10, 0, 3], [4, 4, 6], [8, 0, 4], [8, 0, 5], [0, 10, 6], [1, 9, 8]]
            )
        ],
    )
    entries = c.clues(ref, [0.5] * 7)
    assert [q[0] for q in entries] == [3, 4, 5, 6]
    assert c.leaders(entries) == {"model": 0, "human": 2}
    variants = dict(c.variants(entries))
    assert variants["model"] == entries[1:] and variants["human"] == entries[:2] + entries[3:]
    with pytest.raises(ValueError):
        c.clues(ref, [float("nan")] * 7)
    with pytest.raises(ValueError):
        c.generate("books", [[4, 0.1, 10, 0, 300]])
    assert c.rank(8, 0) == 400


def test_input_has_no_origin_and_legal_omission_when_one_sign_missing():
    p, r = c.generate("news", [cell(4, 0, 16, -0.1234567)])
    assert c.EMPTY in r and "16 对" in r and "-0.12346" in p
    assert r.endswith("\n来源判断　")
    assert all(not p.endswith(label) for label in c.CHOICES)
    assert c.simple([]) == 0
    assert c.simple([cell(1, 0, 16)]) == pytest.approx(math.log(6 / 22))
    assert c.generate("news", [])[1].count(c.EMPTY) == 2
    with pytest.raises(ValueError):
        c.generate("books", [cell(4, 16, 0), cell(4, 12, 6)])


def test_frozen_supervision_never_includes_the_six_new_genres():
    inv = load_json(c.INVENTORY)
    assert inv["rows"] == 51516 and inv["dev_pairs"] == 1925
    assert sha256(c.CORPUS) == inv["sha256"]
    assert len(inv["datasets"]) == 36
    assert all(
        row["selected"] == row["development"] == 0 for d, row in inv["datasets"].items() if d not in DOMAINS
    )
    first = next(read(c.CORPUS))
    assert first["domain"] in DOMAINS
    assert first["fold"] == c.fold(first["group"])
    prompt, reason = c.generate(first["domain"], first["cells"])
    assert first["prompt"] == prompt and first["target"] == reason + c.CHOICES[first["side"]]
    assert sum(q["counts"]["test"] for q in inv["datasets"].values()) == 30587


def test_inclusive_add_one_tails_and_reject_if_unchecked():
    cal = dict(n=39, groups=5, dev_auc=0.6, slope=1, offset=0, human=[0] * 38 + [5], model=[-5] + [0] * 38)
    assert reader.tails(cal, 5)["model"] == reader.tails(cal, -5)["human"] == 0.05
    raw = dict(raw=5, delta={"model": 0.08, "human": 0.08})
    assert reader.decide(raw, cal)["direction"] == "model"
    assert reader.decide(dict(raw=-5, delta={"human": -0.08}), cal)["direction"] == "human"
    assert reader.decide(raw, cal, 0.01)["direction"] == "uncertain"
    assert reader.decide(dict(raw=5, delta={"model": -0.1}), cal)["reasons"] == ["effect"]
    assert reader.decide(dict(raw=5, delta={}), cal)["reasons"] == ["evidence"]
    assert reader.decide(raw, {**cal, "human": [0] * 37 + [5] * 2})["reasons"] == ["tail"]
    assert reader.decide(raw, {**cal, "groups": 4})["reasons"] == ["groups"]
    assert reader.decide(raw, {**cal, "dev_auc": 0.59})["reasons"] == ["weak"]
    assert reader.decide(raw, cal, flags=["route"])["direction"] == "uncertain"
    with pytest.raises(ValueError):
        reader.confirm({"human": math.nan})


def test_directional_effects_reselect_nothing_and_show_true_counts():
    a, h = cell(1, 16, 1), cell(2, 3, 19)
    both = reader.observed([a, h], {"full": {"margin": 2.0}, "model": 1.5, "human": 2.75})
    assert both["chinese"]["delta"] == {"model": 0.5, "human": -0.75}
    assert both["simple"]["delta"]["human"] == pytest.approx(c.simple([h]))
    terms = [dict(column=j, cells=[[0, 0, 0], [m, n, 4]], cuts=[0], span=[-1, 0]) for j, _, m, n, _ in (a, h)]
    ref = dict(columns=c.definition("news")["columns"], terms=terms)
    out = reader.statement("news", ref, [a, h], both["chinese"])
    assert out["human"]["groups"] == 4 and out["model"]["lower"] == 0
    assert out["model"]["upper"] is None
    with pytest.raises(ValueError):
        reader.statement("news", ref, [cell(1, 17, 1), h], both["chinese"])
    with pytest.raises(ValueError):
        reader.observed([a, h], {"full": {"margin": 0.0}, "model": 1})


def test_paired_bootstrap_multiple_cases_per_group_and_score_ties():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import counts_study as st

    def result(g, value, direction):
        return dict(group=g, chinese=(value, direction, {"human": True}))

    pairs = [
        (result("g", 0.3, "human"), result("g", 0.9, "model")),
        (result("g", 0.9, "model"), result("g", 0.1, "human")),
        (result("h", 0.5, "uncertain"), result("h", 0.9, "model")),
    ]
    vals, boot = st.evaluate(pairs, "chinese", ({"g": 0, "h": 1}, np.array([[1, 1], [1, 0], [0, 1]])))
    assert vals["auc"] == pytest.approx(5 / 9)
    assert vals["coverage"] == pytest.approx(5 / 6)
    assert vals["fpr"] == vals["reverse"] == pytest.approx(1 / 3)
    assert vals["confirmations"]["model"]["among_present"] is None
    assert boot[:, 0] == pytest.approx([5 / 9, 0.375, 1])
    assert boot[:, 3] == pytest.approx([1 / 3, 0.5, 0])


def test_nonmonotone_calibration_can_flatten_but_never_reverse():
    pytest.importorskip("scipy")
    from turingbench.origin import counts_study as st

    data = {
        key: [(str(key) + str(i // 2), i % 2, dict(chinese=1 - i % 2, simple=2 * (i % 2))) for i in range(80)]
        for key in ("dev", "cal")
    }
    fitted = st.fit(data)
    assert fitted["chinese"]["slope"] == 0
    assert fitted["chinese"]["gates"] == ["weak", "flat"]
    assert fitted["simple"]["slope"] > 0 and not fitted["simple"]["gates"]
    with pytest.raises(ValueError):
        st.fit({**data, "test": []})
    with pytest.raises(ValueError):
        st.fit(dict(dev=data["dev"], cal=data["dev"]))
