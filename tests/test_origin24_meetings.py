"""Historical meeting selection, hidden continuations and action accounting."""

from collections import Counter, defaultdict

import pytest

from turingbench.origin import meeting_archive as arc
from turingbench.origin.catalog import RESULTS, load_json, sha256
from turingbench.origin.common import RELEASE, read


def test_meeting_archive_before_2022_and_counts():
    (f,) = [r for r in read(RELEASE / "sources/files.jsonl.gz") if r["study"] == "meetings"]
    info = load_json(arc.META)
    assert f["asof"] < "2022" and f["sha256"] == info["archive"] == arc.DIGEST
    assert info["labels"] == sha256(arc.LABELS)
    assert info["groups"] == 35 and info["counts"]["sessions"] == 137
    assert info["counts"]["reversed_endpoints_only"] == 1
    assert info["counts"]["overlap"] == sum(r["overlap"] for r in info["selection"].values()) == 7769
    for k, v in info["selection"].items():
        assert v["initial"] == sum(v.get(m, 0) for m in ("eligible", "edge", "overlap", "tied_next"))
        assert v["eligible"] == info["eligible"][k] >= info["retained"][k]
        assert v["overlap"] == sum(n for tag, n in v.items() if "_" in tag and tag != "tied_next")
    assert sum(t["start_self"] for t in info["selection"].values()) == 2950
    labels = list(read(arc.LABELS))
    assert len(labels) == len({r["case"] for r in labels}) == 1698
    allowed = set(
        "case year group meeting first addressed recent visible lag linked extracted kind act".split()
    )
    assert all(set(r) == allowed for r in labels)
    actual = load_json(RESULTS / "meetings/history.json")["history"]
    for kind, n, first, chosen in [
        ("all", 203, 151, 42),
        ("single", 252, 196, 51),
        ("unmarked", 613, 477, 124),
        ("support", 630, 439, 108),
    ]:
        t = actual[kind]
        assert t["cases"] == n
        assert t["windows"]["4000"]["first"] == first
        assert t["windows"]["4000"]["extracted"] == chosen
    single = actual["single"]["windows"]["4000"]
    assert single["counted"] == 30 and single["addressed"]["hits"] == 166


def scene(role="ME", when=1120, overlap=False, tie=False):
    a = arc.Act
    turns = [
        a("one", "UI", 10, 200, 4, (), "Earlier"),
        a("two", "PM", 300, 400, 6, (), "Before"),
        a("three", "PM", 500, 1000, 5, ("ME",), "What do you think?"),
        a("response", role, when, when + 100, 4, (), "Should stay hidden"),
        a("end", "ID", 5500, 6100, 4, (), "Later"),
    ]
    if overlap:
        turns.append(a("ongoing", "ID", 800, 1060, 6, (), "In flight"))
    if tie:
        turns.append(a("simultaneous", "ID", when, when + 200, 4, (), "Also next"))
    info = Counter()
    counts = defaultdict(Counter)
    return list(
        arc.opportunities(turns, {"response"}, set(), "session", "team", 2004, info, set(), counts)
    ), counts["single"]


def test_skip_overlaps_and_do_not_skip_continuing_speaker():
    rows, info = scene(when=1000)
    assert not rows and info["start_other"] == 1
    assert scene(overlap=True)[1]["ongoing_other"] == 1
    assert scene(tie=True)[1]["tied_next"] == 1
    assert scene("PM")[0][0][0]["first"] == -1
    assert scene(when=5000)[0][0][0]["first"] == 1
    assert scene(when=5001)[0][0][0]["first"] == -1
    ((r, text),), _ = scene()
    assert r["first"] == r["addressed"] == 1
    assert r["recent"] == r["visible"] == 2
    assert r["lag"] == 120 and r["extracted"] and not r["linked"]
    assert "hidden" not in str(text)


def test_prompt_access_and_mask():
    pytest.importorskip("scipy")
    from turingbench.origin import meeting_tasks as task

    ((r, text),), _ = scene()
    task.validate(r)
    task.validate_input(r, text)
    with pytest.raises(ValueError):
        task.validate_input(r, dict(text, first=1))
    with pytest.raises(ValueError):
        task.validate(dict(r, first=-1))
    x, y = task.prompts(text, "forecast", 1)
    assert task.AUDIENCE in x and "A. Stay back." in x and "B. Stay back." in y
    assert "hidden" not in x
    assert task.AUDIENCE not in task.prompts(text, "masked", 1)[0]
    assert len({k for row in task.tasks() for k, _, _ in task.tags(row)}) == 11553


def test_paired_orders_and_primary_restrict_nonrecipients():
    pytest.importorskip("scipy")
    from turingbench.origin import meeting_study as study

    ((r, _),), _ = scene()
    x = study.decision([[-4, -1], [-1, -4]])
    y = study.decision([[-1, -4], [-4, -1]])
    z = study.decision([[-1, -4], [-1, -4]])
    assert (x["speak"], x["stable"]) == (1, 1)
    assert (y["speak"], y["stable"]) == (0, 1)
    assert (z["speak"], z["stable"], z["tied"]) == (0, 0, 1)
    assert study.target(r) == study.count(r, [y, x, y]) == 0
    assert study.target(dict(r, first=2)) == study.count(r, [x, x, y]) == 1
    assert study.highest([2, 2, 0], 1) == 0.5
    s = study.describe([r], [[y, x, y]])
    assert s["top"]["4000"]["exclusive"] == 1 and s["exact_sets"] == 1
    assert s["linked"]["rate"] is None and s["counted"] == [1, 0, 0]
