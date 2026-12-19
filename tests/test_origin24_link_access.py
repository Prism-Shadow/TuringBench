"""Tests for counts and denominators in local keyboard and hit testing."""

import pytest


def test_without_focus_is_not_proof_of_coverage():
    pytest.importorskip("PIL")
    from turingbench.origin import link_access as a

    states = {"vertical": ["hidden"] * 40, "centered": ["hit"] * 40}
    q = a.policy([(0, "covered", 10, 800), (15, "hit", 0, 100), (16, "hit", 0, 200)], states, 390, 844)
    assert q["tab"] == 3 and q["tab_hit"] == 2
    assert q["body"]["tab"] == {"covered": 1}
    assert q["nav"]["tab"] == {"hit": 1}
    assert q["tab_horizontal"] == 1 and q["backtrack"] == 1
    assert q["sidebar_step"] == 3
    with pytest.raises(ValueError):
        a.policy([(0, "hidden", 0, 0)] * 2, states, 390, 844)
    with pytest.raises(ValueError):
        a.policy([], dict(states, vertical=[]), 390, 844)


def test_use_all_links_not_only_reachable_links():
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    from turingbench.origin import link_access as a
    from turingbench.origin import link_study as s

    data = a.policy(
        [(0, "hit", 0, 0)], {"vertical": ["hit"] * 16 + ["no_area"] * 24, "centered": ["hit"] * 40}, 1280, 900
    )
    m = s.measures(data)
    assert (m["tab_hit"], m["vertical"], m["centered"]) == (1 / 40, 0.4, 1)
    assert m["nav_vertical"] == 0 and m["footer_vertical"] == 1
    assert s.pvalue(["g", "g"], [0, 1], [1, 0], "case", draws=64) == 1
    data["all"]["vertical"]["hidden"] = 1
    with pytest.raises(ValueError):
        s.measures(data)


def test_missing_css_counted_in_attempts():
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    from turingbench.origin import link_access as a
    from turingbench.origin import link_study as s

    v = a.policy([], {"vertical": ["hit"] * 40, "centered": ["hit"] * 40}, 390, 844)
    rows = [
        dict(
            group=str(i),
            systems={k: {"views": {"390": (v if i == 0 or k == "human" else None)}} for k in ("human", "q4")},
        )
        for i in range(2)
    ]
    q = s.compare(rows, "q4", 390, "test", draws=0)
    assert q["tried"] == 2 and q["n"] == 1
    assert q["all_attempts"]["vertical"] == 0.5
    assert q["indicators"]["vertical"]["ai"] == 1
    assert q["indicators"]["tab_hit"]["ai"] == 0


def test_paired_theme_archive_counts_replays_and_primary_family():
    pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    from turingbench.origin import link_access as a
    from turingbench.origin import link_study as s
    from turingbench.origin.catalog import load_json

    records = s.verify()
    meta = load_json(a.META)
    assert meta["systems"] == sum(len(r["systems"]) for r in records) == 750
    assert meta["repeats"] == 36 and meta["changes"] == 0
    held = [t for t in records if t["split"] == "test"]
    assert (len(held), len({t["group"] for t in held})) == (32, 27)

    def count(system, k):
        return sum(t["systems"][system]["views"]["390"]["all"][k].get("hit", 0) for t in held)

    assert [count("human", k) for k in ("vertical", "tab", "centered")] == [757, 1219, 1235]
    frozen = load_json(s.SUMMARY)
    hypotheses = []
    for row in frozen["results"]:
        for k, t in row["indicators"].items():
            if "holm" in t:
                assert row["scope"] == "test" and row["groups"] == 27 and row["tried"] == row["n"] == 32
                assert row["width"] in (390, 1280) and k in s.PRIMARY
                assert (t["holm"] < 0.05) == (row["width"] == 390 and k == "vertical")
                if row["width"] == 390:
                    assert t["ai"] == pytest.approx(
                        count(row["system"], "vertical" if k == "vertical" else "tab") / 1280
                    )
                hypotheses.append((row["system"], row["width"], k))
    assert len(hypotheses) == len(set(hypotheses)) == frozen["tests"] == 20
