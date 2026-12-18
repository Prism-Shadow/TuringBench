"""Validate the history subsets, uncertainty checks, and per-row results against published data."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from statistics import fmean

import pytest

from turingbench.origin.catalog import CORE, DATA, DOMAINS, RESULTS, domain_table, load_json, sha256
from turingbench.origin.common import RELEASE, read
from turingbench.origin.study_scope import read_scope

HISTORY = RESULTS / "period"
PANEL = ("all", "archive", "archive-plus")


def load_csv(path):
    with path.open(encoding="utf-8-sig") as stream:
        return {(r["domain"], r["key"]): r for r in csv.DictReader(stream)}


def test_checked_samples_and_domains_match_all_workbook_rows():
    report = load_json(HISTORY / "outcome-checks.json")
    assert report["original"] == sha256(RESULTS / "outcomes.csv")
    assert report["original_selection"] == sha256(HISTORY / "selection.json")
    assert report["supplement"] == sha256(HISTORY / "early-links.json")
    assert set(report["domains"]) == set(DOMAINS)
    counts = report["domains"]
    scope = read_scope()
    labels = domain_table()
    document = (RELEASE / "HISTORICAL.md").read_text(encoding="utf-8")
    for d, r in counts.items():
        items = r["samples"]
        assert 0 < items["archive"]["test"] <= items["archive-plus"]["test"] <= items["all"]["test"]
        ref = items["archive-plus"]
        line = scope[d]["row"] if d in CORE else "扩展"
        row = (
            f"| {line} | {labels[d]['label']} | {ref['pairs']:,} | {ref['test']:,} / {ref['test_groups']:,} | "
            f"{r['endpoints']} | {r['at_level']['archive-plus']} | {r['conservative']} |"
        )
        assert document.count(row) == 1
    for domains, split in ((DOMAINS, "all"), (CORE, "required")):
        totals = report[split]
        assert sum(counts[d]["endpoints"] for d in domains) == totals["endpoints"]
        assert sum(counts[d]["conservative"] for d in domains) == totals["conservative"]
        expected = (161082, 29420, 92) if split == "all" else (78124, 11926, 66)
        assert (
            sum(counts[d]["samples"]["archive-plus"]["pairs"] for d in domains),
            sum(counts[d]["samples"]["archive-plus"]["test"] for d in domains),
            totals["conservative"],
        ) == expected


def test_adjustments_with_missing_evidence_and_influential_groups():
    pytest.importorskip("scipy")
    from turingbench.origin import historical_outcomes as study

    assert study.holm([0.4, 0.03, 0.01, 0.03]) == pytest.approx([0.4, 0.09, 0.04, 0.09])
    assert study.corrected([[{"p": 0.003}, {}, {"p": 0.002}]]) == [1.0]
    assert study.sign(1e-13) == 0
    data = [("a", 0, 2), ("a", 0, 1), ("b", 1, 0), ("c", 1, 0.5)]
    expected = [fmean(v - u for g, u, v in data if g != omit) for omit in "abc"]
    limits = study.leave_one_out(data)
    assert limits == (min(expected), max(expected))
    assert not study.stable(dict(n=4, groups=3, diff=0.375, group_mean=0.25), limits, 1)
    assert study.leave_one_out(data[:2]) is None
    assert not study.band_supports({"interval": [0.0, 0.1]}, 1)
    assert not study.band_supports({}, -1)


def test_reproduce_holm_and_sign_filters_from_the_three_tables():
    detail = load_csv(HISTORY / "outcome-checks.csv")
    panels = [load_csv(RESULTS / "outcomes.csv")]
    panels.extend(load_csv(HISTORY / f"outcomes-{name}.csv") for name in PANEL[1:])
    assert len(detail) == 197 and all(t.keys() == detail.keys() for t in panels)
    # Display tables are rounded to nine decimals. Use the unrounded p-values
    # for step-down multiplication after checking each against its display row.
    p_max = {key: max(float(row[f"{v}_p"]) for v in PANEL) for key, row in detail.items()}
    for key, value in p_max.items():
        assert value == float(detail[key]["maximum_p"])
        assert value == pytest.approx(max(float(t[key]["p"]) for t in panels), abs=5.01e-10)
    high = 0
    for i, key in enumerate(sorted(detail, key=p_max.get)):
        row = detail[key]
        high = min(1, max(high, (len(detail) - i) * p_max[key]))
        assert high == pytest.approx(float(row["holm"]), abs=1e-9)
        direction = 1 if float(row["all_diff"]) > 0 else -1
        same, supported = True, True
        for label, table in zip(PANEL, panels, strict=True):
            r = table[key]
            assert int(r["n"]) == int(row[f"{label}_n"])
            for stat in ("p", "q", "group_mean", "diff"):
                assert float(r[stat]) == pytest.approx(float(row[f"{label}_{stat}"]), abs=1e-9)
            values = [
                float(row[f"{label}_{field}"]) for field in ("diff", "group_mean", "drop_min", "drop_max")
            ]
            same &= min(direction * x for x in values) > 1e-12
            supported &= min(direction * float(r[k]) for k in ("lower", "upper")) > 1e-12
        assert int(row["stable_direction"]) == int(same)
        assert int(row["conservative"]) == int(same and supported and high < 0.05)


def test_changed_domains_recompute_effects_from_eligible_test_pairs():
    from turingbench.origin import period

    archived = load_csv(HISTORY / "outcomes-archive-plus.csv")
    audit = load_csv(HISTORY / "outcome-checks.csv")
    changed = {k[0] for k, v in audit.items() if v["all_n"] != v["archive-plus_n"]}
    assert changed == {"fiction", "open-qa", "personal-essay", "technical-blog"}
    exclude = period.excluded("archive-plus")
    for d in changed:
        diffs = defaultdict(lambda: defaultdict(list))
        for row in read(DATA / (d + ".jsonl.gz")):
            if row["case"] in exclude or row["split"] != "test":
                continue
            assert 0 < row["year"] < 2022
            for key, (human, model) in row["checks"].items():
                diffs[key][row["group"]].append(model - human)
        for key, groups in diffs.items():
            r = archived[d, key]
            numbers = [v for vals in groups.values() for v in vals]
            assert len(numbers) == int(r["n"])
            assert fmean(numbers) == pytest.approx(float(r["diff"]), abs=1e-9)
            assert fmean(map(fmean, groups.values())) == pytest.approx(float(r["group_mean"]), abs=1e-9)
            groupsums = {name: math.fsum(vals) for name, vals in groups.items()}
            removed = [
                math.fsum(y for g, y in groupsums.items() if g != skip) / (len(numbers) - len(groups[skip]))
                for skip in groups
            ]
            for name, value in [("min", min(removed)), ("max", max(removed))]:
                assert value == pytest.approx(float(audit[d, key]["archive-plus_drop_" + name]), abs=1e-10)
