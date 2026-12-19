"""Tests for deployment geometry and the two disjoint historical cohorts."""

import math

import pytest

from turingbench.origin import earlier_pages as old
from turingbench.origin.catalog import ARTIFACTS, RESULTS, load_json, sha256
from turingbench.origin.common import RELEASE, read


def test_older_pdfs_and_public_counts():
    index, publications = old.metadata()
    inputs = [f for f in read(RELEASE / "sources/files.jsonl.gz") if f["study"] == "earlier-layouts"]
    assert len(inputs) == 81
    pdf = {r["name"].split("/")[-1]: r for r in inputs if r["name"].endswith(".pdf")}
    assert len(pdf) == len(publications) == 56 and all(r["asof"] < "2016" for r in pdf.values())
    assert all(
        r["sha256"] == pdf[r["file"]]["sha256"] and r["crc32"] == pdf[r["file"]]["revision"]
        for r in publications
    )
    assert len(old.records("all-slides")) == 1359
    assert len(old.records("slide-aesthetics")) == 105 and len(old.records("poster")) == 16
    assert len({r["group"] for r in old.records("slide-aesthetics")}) == 35
    assert {r["case"] for r in old.records("slide-aesthetics")} < {
        r["case"] for r in old.records("all-slides")
    }
    params = load_json(ARTIFACTS / "placements.json")
    authors = {r["author"] for r in publications}
    assert len(authors.intersection(params["membership"])) == params["excluded"] == 5
    assert all(params["membership"].get(k, "test") == "test" for k in authors)
    z = load_json(RESULTS / "conference/layout-check/later.json")
    assert sha256(ARTIFACTS / "placements.json") == z["parameters"]
    a = z["earlier_slides"]
    assert a["alerts"]["files"] == 6 and a["alerts"]["pages"] == 16
    for d, n, fp in [("slide-aesthetics", 126, 5), ("poster", 37, 0)]:
        ref = z["domains"][d]
        assert ref["primary"]["conditions"]["both"]["assessed"] == 4 * n
        assert ref["primary"]["history"]["pages"] == fp
        assert ref["primary"]["conditions"]["greedy"]["alerts"] == 0
        assert ref["primary"]["conditions"]["greedy"]["auc"]["point"] < 0.5
        assert index["domains"][d]["files"] > 10


def test_no_historical_xy_in_proposed_placement():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import layout_score as ls

    page = old.records("slide-aesthetics")[0]
    xy = ls.snap(page)
    other = dict(page, moving=[[0.0, 0.0, a, b] for _, _, a, b in page["moving"]], case="not an input")
    assert np.array_equal(ls.measures(other, xy[None]), ls.measures(page, xy[None]))
    params = ls.parameters("slide-aesthetics")
    result = ls.score_page(page, params)
    assert len(result["features"]) == 10
    assert ls.expit(
        result["intercept"] + sum(v["contribution"] for v in result["features"])
    ) == pytest.approx(result["probability"])
    for v in result["features"]:
        assert ls.expit(result["score"] - v["contribution"]) == pytest.approx(v["neutral"])


def test_distinct_ranking_definitions_and_ties():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin.layout_study import rates

    z = rates([0, 1, 2], [[0, 1], [1, 2], [2, 3]], np.ones((3, 3)) / 3)
    assert z["paired"]["point"] == pytest.approx(0.75)
    # (0.5 + 1.5 + 1.5 + 2.5 + 2.5 + 3) / 18
    assert z["auc"]["point"] == pytest.approx(11.5 / 18)
    assert math.isfinite(z["brier"]["point"])


def test_header_attribution_and_pdf_without_text(tmp_path):
    pytest.importorskip("scipy")
    pdf = pytest.importorskip("pymupdf")
    pytest.importorskip("cv2")
    from turingbench.origin import brief, classify
    from turingbench.origin import layout_score as ls

    path = tmp_path / "sample.pdf"
    with pdf.open() as doc:
        page = doc.new_page(width=800, height=500)
        for i, text in enumerate(
            ["An example heading", "First observation", "Second idea", "Third passage", "Other words"]
        ):
            page.insert_text((42, 68 + 78 * i), text, fontsize=30 if i == 0 else 15)
        doc.new_page(width=800, height=500)
        doc.save(path)
    _, item, _, _ = classify.pdf_page(path, "slide-aesthetics", 1)
    doc = item.placement
    assert len(doc["features"]) == 10
    assert 0 < doc["probability"] < 1
    assert not doc["alert"] or doc["probability"] >= ls.THRESHOLD
    text = "\n".join(brief.placement(dict(placement=doc)))
    assert "三块文字" in text and "example" not in text and "heading" not in str(doc)
    _, item, _, _ = classify.pdf_page(path, "slide-aesthetics", 2)
    assert set(item.placement) == {"reason"}


def test_median_class_cannot_invert_calibration():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin.layout_fit import fit

    b = fit(np.array([[1.0], [-1.0]]), np.array([0.0, 1.0]), np.array([0.5, 0.5]), 0.001, True)
    assert b.tolist() == [0.0, 0.0]
