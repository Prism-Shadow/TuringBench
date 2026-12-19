"""Local image arithmetic should never alter the input vector or suggest a generated region."""

from __future__ import annotations

import json
import math
from statistics import mean, pstdev

import pytest

from turingbench.origin import brief, catalog, classify, image_trace


def toolkit():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    pytest.importorskip("PIL.Image")
    from turingbench.origin import pixels

    return np, pixels


def test_definition_replay_needs_no_image_dependencies():
    keys = {k for d in catalog.IMAGES for k in catalog.schema(d)["columns"]}
    assert keys == set(image_trace.METHODS)
    assert len(keys) == 48
    assert all(image_trace.qualification(k) and image_trace.METHODS[k] for k in keys)
    assert "不能" in image_trace.NO_MASK


@pytest.mark.parametrize("d", sorted(catalog.IMAGES))
def test_capture_preserves_the_vector_and_statistics(d):
    np, pixels = toolkit()
    size = (32, 32) if d == "photo-32" else (77, 138)
    r, c = np.indices(size)
    patterns = [
        np.zeros(size, dtype="uint8"),
        np.full(size, 255, dtype="uint8"),
        (r // 7 + c // 4).astype("uint8") % 2 * 255,
        ((r * 6 + c * 3) % 256).astype("uint8"),
    ]
    for i, pattern in enumerate(patterns):
        rgb = np.repeat(pattern[..., None], 3, axis=-1)
        before = pixels.features(rgb, d)
        measurement = classify.FileMeasurements.from_image(rgb, d)
        a = measurement.visual_audit
        assert measurement == before
        assert a["terms"].keys() == before.keys()
        assert {k: v["value"] for k, v in a["terms"].items()} == before
        json.dumps(a, allow_nan=False)
        for k, row in a["terms"].items():
            assert row["details"] and row["calculation"] and row["key"] == k
            assert row["calculation"] == image_trace.METHODS[k]
        v = a["visual"]
        assert v["source"] == list(size[::-1])
        if d == "photo":
            assert v["window"] == [30, 0, 107, 77] and v["measured"] == [512, 512]
        elif d == "photo-32":
            assert v["window"] == [0, 0, 32, 32] and v["measured"] == [32, 32]
        else:
            assert v["window"] == [0, 0, 138, 77] and v["measured"] == [448, 250]
            assert pstdev(v["tone"]) == pytest.approx(before["tone_spread"], abs=3e-7)
            assert pstdev(v["edges"]) == pytest.approx(before["edge_spread"], abs=3e-7)
        for key, original in [("edges", "edges"), ("tone", "luma")]:
            assert len(v[key]) == v["grid_width"] ** 2 == 144 and min(v[key]) >= 0 and max(v[key]) <= 1
            assert math.isclose(mean(v[key]), before[original], abs_tol=2e-6)
        if i < 2:
            assert not any(v["edges"]) and mean(v["tone"]) == pytest.approx(i, abs=1e-6)
            assert before["clamp"] == 1 and before["weak_edges"] == 1
            if d not in ("photo", "photo-32"):
                assert before["periphery"] == 1 and before["center_mass"] == 0
                assert before["shape_range"] == before["n_shapes"] == 0


def test_crop_evidence_excludes_sides_and_attaches_only_to_matching_image(tmp_path):
    np, _ = toolkit()
    from PIL import Image

    img = np.zeros((64, 129, 3), dtype=np.uint8)
    img[:, 32:96] = 255
    p = tmp_path / "private-name.png"
    Image.fromarray(img).save(p)
    obs = classify.file_observation(p, "photo")
    detector = classify.Detector(engine="reference")
    report = brief.attach(detector.predict(obs))
    assert report["visual"]["window"] == [32, 0, 96, 64] and report["visual"]["measured"] == [512, 512]
    assert min(report["visual"]["tone"]) > 0.99999
    assert "中央方形" in report["brief"]["text"] and "private-name" not in json.dumps(report)
    raw = detector.predict(("photo", dict(obs[1]), [], None))
    for k in ("probability", "label_margin", "balanced_probability", "decision"):
        assert report[k] == raw[k]
    assert "visual" not in raw
    r = [q for v in report["evidence"].values() for q in v]
    assert r and all(q["image_measure"]["value"] == q["value"] for q in r)
    example = dict(domain="photo", engine="counts", evidence=dict(model=dict(key="luma", value=1)))
    image_trace.attach(example, obs[1].visual_audit)
    assert "image_measure" in example["evidence"]["model"]
    with pytest.raises(ValueError):
        image_trace.attach(dict(example, domain="poster"), obs[1].visual_audit)
    example["evidence"]["model"]["value"] = 0
    with pytest.raises(ValueError):
        image_trace.attach(example, obs[1].visual_audit)


def test_reference_text_measurements_are_local_and_excerpt_free_in_brief():
    s = "Novafelorium is a long name. " * 11
    r = brief.attach(classify.Detector("reference").predict(classify.text_observation(s, "abstract")))
    entries = [q for v in r["evidence"].values() for q in v]
    assert entries and all(e["trace"]["value"] == e["value"] for e in entries)
    assert "Novafelorium" not in r["brief"]["text"]
    assert any(e["trace"]["calculation"] in r["brief"]["text"] for e in entries)
