"""Tests without remote images, annotation worker identifiers, external models, or CUDA."""

import math
from collections import Counter

import pytest

from turingbench.origin import poster_archive as archive
from turingbench.origin import poster_votes as data
from turingbench.origin.common import RELEASE, read


def test_archived_preference_snapshots_and_vote_direction():
    items = data.checked()
    sets = {k: [r for r in items if r["panel"] == k] for k in data.PANEL_SIZES}
    assert len(items) == 678 and sum(len(r["images"]) for r in items) == 1446
    assert all(r["canvas"][0] == r["canvas"][1] for r in items)
    assert sum(bool(r["training_names"]) for r in sets["designer"]) == 1
    assert len({r["family"] for r in items}) == 11
    first = sets["designer"][0]
    assert first["case"] == "designer-001" and (first["human"], first["automatic"]) == (34, 17)
    a = sets["random"][0]
    assert (a["human"], a["automatic"]) == (2, 37) and a["topic"] == "absdesign_0"
    assert Counter(t["case"] for t in read(data.TRAIN)).most_common(1)[0][1] == 1
    with pytest.raises(ValueError):
        data.check(items[:-1])
    with pytest.raises(ValueError):
        list(archive.parse("designer", "<hr>Test 1<br>"))


def test_all_private_image_links_replaced_by_numbered_rows():
    inventory = [r for r in read(RELEASE / "sources/files.jsonl.gz") if r["study"] == "poster-votes"]
    assert len(inventory) == len(archive.SOURCE) + 1446
    for info in inventory:
        name = info["name"]
        assert name.startswith("layout2014/")
        if "/images/" in name:
            assert "url" not in info
            assert name.split("/")[-1].split("-")[0] in data.PANEL_SIZES
            assert set(info) == {"study", "name", "sha256", "size", "collection", "retrieved", "asof"}
        else:
            assert archive.SOURCE[name.split("/")[-1]] == info["sha256"]


def test_block_prefers_equal_topics_to_equal_ballots_and_conserves_matched_sets():
    pytest.importorskip("scipy")
    from turingbench.origin import poster_preference as ab

    rows = [
        dict(topic="a", family="one", human=80, automatic=20),
        dict(topic="a", family="one", human=1, automatic=1),
        dict(topic="b", family="one", human=1, automatic=3),
        dict(topic="c", family="two", human=1, automatic=0),
    ]
    p = ab.preference(rows)
    assert p["pooled"] == pytest.approx(24 / 107)
    assert p["topic_weighted"]["mean"] == pytest.approx((0.35 + 0.75) / 3)
    assert p["topic_weighted"]["equal_family"] == pytest.approx(0.275)
    assert p["topic_weighted"]["leave_one_out"] == pytest.approx([0, 0.55])
    assert ab.difference(rows, rows[::-1])["interval"] == [0, 0]
    with pytest.raises(ValueError):
        ab.difference(rows, rows[:-1])
    assert ab.approval(rows[0], None) == 0.5 and ab.approval(rows[0], 0) == 0.8
    assert ab.approval(rows[0], 1) == 0.2
    with pytest.raises(ValueError):
        ab.approval(rows[2], 3)


def test_ridge_is_order_invariant_and_retains_constant_columns():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import poster_preference as ab

    x = [[0.1, 3], [0.8, 3], [1, 3]]
    y = [[0, 0], [0.3, 0], [0.6, 0]]
    a = ab.ridge(x, y)(x)
    b = ab.ridge(x[::-1], y[::-1])(x)
    assert np.allclose(a, b) and a[2, 0] > a[0, 0] and np.all(a[:, 1] == 0)
    assert math.isclose(a[:, 0].mean(), (math.sqrt(0.3) + math.sqrt(0.6)) / 3)


def test_blind_ballot_stability_and_same_preference_tests():
    pytest.importorskip("scipy")
    from turingbench.origin import poster_judges as j

    rows = data.checked()
    assert len(list(j.tasks(rows))) == 678 + 96
    assert len([i for i in j.prompt(True)[1]["content"] if i["type"] == "image"]) == 3
    x = rows[0]
    meta = j.key(x, False, "qvl")
    assert j.key(x, False, "qvl") == j.key(dict(x, human=0, automatic=100), False, "qvl")
    a = dict(p=[0.8, 0.1, 0.1], mass=0.6, format=True)
    b = dict(p=[0.2, 0.7, 0.1], mass=0.8, format=True)
    record = dict(**meta, first=a, second=b)
    j.check(record, meta)
    ballot = j.preferences.ballot(record)
    assert ballot["stable"] == 0 and not ballot["position"]
    assert j.preferences.ballot(dict(record, second=a))["position"] == 1
    with pytest.raises(ValueError):
        j.check(dict(record, first=dict(a, p=[0.9, 0.1, 0.1])), meta)
    with pytest.raises(ValueError):
        j.check(record, j.key(x, True, "qvl"))
