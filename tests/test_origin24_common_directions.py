"""Sensitivity across resampled editions, matched cap subsets, and answerers."""

import csv
import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from turingbench.origin import common_directions as study


def artificial(n=25, retained=25, delta=1):
    return [(i, i < retained, {m: (0, delta) for m in study.c.ANSWERERS}) for i in range(n)]


def test_nested_duplicates_do_not_increase_effective_size():
    samples = dict.fromkeys(study.VERSIONS, artificial())
    stats, rows = study.evaluate("failed", samples)
    assert stats == dict(means=1, direction=1, p=2**-24)
    assert len(rows) == 24 and all(r["up"] == r["groups"] == 25 for r in rows)
    assert study.evaluate("answer_sim", samples)[0]["p"] == 1
    samples["archive"] = artificial(21, 20)
    assert study.evaluate("failed", samples)[0]["p"] == 2**-19
    samples["archive"] = artificial(21, 19)
    assert study.evaluate("failed", samples)[0]["p"] == 1
    samples["archive"] = artificial(21, 0)
    stats, rows = study.evaluate("failed", samples)
    assert stats["means"] == 0 and stats["p"] == 1
    assert sum(r["gap"] is None for r in rows) == 4


def test_missing_direction_in_one_cell_and_weighting_conflict():
    samples = {k: artificial() for k in study.VERSIONS}
    samples["archive"] = artificial(delta=-1)
    assert study.evaluate("failed", samples)[0] == dict(means=0, direction=0, p=1.0)
    samples["archive"] = artificial(26, 25)
    samples["archive"][-1][2]["ai"] = (0, -100)
    stats, _ = study.evaluate("failed", samples)
    assert stats["means"] == 0 and stats["p"] < 0.001


def test_verify_requires_stable_counts_on_both_panels():
    rows = study.evaluate("failed", dict.fromkeys(study.VERSIONS, artificial(24, 20)))[1]
    ref = {k: str(v) for k, v in rows[0].items()}
    ref.update({"retained_" + k: str(v) for k, v in rows[4].items()})
    for row in rows:
        study.verify(row, ref)
    ref["retained_groups"] = "24"
    with pytest.raises(ValueError):
        study.verify(rows[4], ref)


def test_all_cells_reproduce_family_with_independent_binomial_implementation():
    from scipy.stats import binomtest

    with (study.DEST / "common-cells.csv").open(encoding="utf-8-sig", newline="") as f:
        cells = list(csv.DictReader(f))
    endpoints = study.lookup(study.DEST / "common-directions.csv", ("domain", "key"))
    assert len(endpoints) == 131 and len(cells) == 131 * 24
    directions = {}
    for r in cells:
        key = r["domain"], r["key"]
        identity = r["version"], r["scope"], r["model"]
        assert identity not in directions.setdefault(key, {})
        up, down, ties = (int(r[k]) for k in ("up", "down", "ties"))
        assert up + down + ties == int(r["groups"]) <= int(r["pairs"])
        p = [1.0, 1.0]
        if r["key"] not in {"answer_sim", "retrieval", "specificity"} and up + down >= 20:
            p = [binomtest(n, up + down, 0.5, alternative="greater").pvalue for n in (up, down)]
        assert all(
            math.isclose(float(r[k]), v, abs_tol=1e-290, rel_tol=1e-9) for k, v in zip(("p_up", "p_down"), p)
        )
        directions[key][identity] = p
    assert directions.keys() == endpoints.keys()
    raw = {}
    for key, values in directions.items():
        assert len(values) == 24
        raw[key] = min(1, 2 * min(max(p) for p in zip(*values.values())))
    for key, r in endpoints.items():
        corrected = min(
            1,
            max(sum(x >= level for x in raw.values()) * level for level in raw.values() if level <= raw[key]),
        )
        assert float(r["p"]) == pytest.approx(raw[key], abs=1e-290, rel=1e-9)
        assert float(r["holm"]) == pytest.approx(corrected, abs=1e-290, rel=1e-9)
        assert int(r["supported"]) == (corrected < 0.05 and int(r["means"]) == int(r["direction"]) != 0)
