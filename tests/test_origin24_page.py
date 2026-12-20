"""Synthetic rectangle controls for the second look at conference layouts."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


def test_sparse_collision_calculation_matches_brute_force():
    from turingbench.origin.page_detail import hit

    rng = np.random.default_rng(34)
    rects = np.column_stack([rng.random((500, 2)), 10 ** rng.uniform(-4, -0.4, (500, 2))])
    pts = rng.random((633, 2))
    approx = hit(pts, rects)
    brute = (np.abs(pts[:, None, :] - rects[None, :, :2]) / rects[None, :, 2:]).max(axis=-1).min(axis=-1)
    for cut in (0.6, 1):
        assert np.array_equal(approx <= cut, brute <= cut)
    assert np.isinf(hit(pts, [])).all()
    assert np.allclose(approx[brute <= 1], brute[brute <= 1])
    with pytest.raises(ValueError):
        hit(pts, [[0, 0, -1, 1]])


def test_centers_ignore_own_block_and_count_once_even_if_three_others_overlap():
    from turingbench.origin.page_detail import clashes

    a = np.array([[0.1, 0.1, 0.05, 0.05]])
    anchors = [a, a + [0.2, 0, 0, 0], a + [0.4, 0, 0, 0]]
    fixed = np.vstack([a + [0.1, 0, 0, 0], a + [0.1, 0, 0, 0]])
    offsets = np.zeros((4, 3, 2))
    offsets[1, :, 0] = [0.1, -0.1, -0.3]
    offsets[2, 0, 0] = 0.06  # within the whole box, outside the inner one
    offsets[3] = offsets[1] + [0, 0.1]  # all three moved characters coincide, no fixed text hit
    assert clashes(anchors, fixed, offsets).tolist() == [[0, 0], [3, 3], [0, 1], [3, 3]]


def test_empty_grid_includes_exact_edge_contact_and_matches_enumeration():
    from turingbench.origin.page_detail import vacant

    fixed = np.array([[0.0, 0.0, 0.1, 0.1], [0.28, 0.22, 0.5, 0.4]])
    placements = np.array(
        [[[0.1, 0, 0.1, 0.1], [0.82, 0.83, 0.13, 0.08]], [[0, 0, 0.8, 0.8], [0.04, 0.02, 0.3, 0.6]]]
    )
    grid = np.linspace(0, 0.9, 101)
    points = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
    result = []
    for moved in placements:
        boxes = np.vstack([fixed, moved])
        start = np.maximum(points[:, None, :], boxes[None, :, :2])
        end = np.minimum(points[:, None, :] + 0.1, boxes[None, :, :2] + boxes[None, :, 2:])
        result.append(float((~(end - start > 1e-12).all(axis=2).any(axis=1)).mean()))
    assert np.allclose(vacant(fixed, placements), result)
    # Contact at x=0 or y=0 stays legal along the remaining edges.
    assert vacant(np.array([[0.0, 0.0, 0.1, 0.1]]), np.array([[[0.1, 0.1, 0.9, 0.9]]]))[0] == pytest.approx(
        178 / 10201
    )
    assert vacant(np.zeros((0, 4)), np.array([[[0.1, 0.1, 0.9, 0.9]]]))[0] == pytest.approx(201 / 10201)


def test_conditional_heading_and_empty_moving_block():
    from turingbench.origin.page_detail import trial_values

    coords = np.array([[[0.1, 0.1], [0.1, 0.21], [0.1, 0.32]], [[0.1, 0.8], [0.1, 0.2], [0.1, 0.3]]])
    r = dict(
        moving=[[0.1, 0.1, 0.1, 0.1]] * 3,
        fixed=[[0.9, 0.9, 0.1, 0.1]],
        figures=[],
        font=[0.12, 0.1, 0.1],
        case="p",
    )
    chars = dict(moved=[1, 1, 0], case="p")
    v = trial_values(r, coords, chars)
    assert "inner" not in v
    assert v["large_first"].tolist() == [1, 0]
    assert np.allclose(v["separated"], [1, 1 / 3])
    r["font"][0] = 0.119
    assert "large_first" not in trial_values(r, coords, chars)


def test_blind_versions_share_the_grid_and_match_archived_measurements():
    from turingbench.origin import layout_gallery, page_detail

    for d in ("slide-aesthetics", "poster"):
        all_counts = page_detail.items()
        r = page_detail.corpus.records(d)[0]
        coords = page_detail.placements(r, page_detail.readers(d))
        counts = all_counts[r["case"]]
        page = layout_gallery.example(r, coords, counts)
        shown = page["layout"]
        assert page["items"].index(shown["pick"]) == page["modelSide"]
        assert page["items"][1 - page["modelSide"]] == 1
        assert np.allclose(np.asarray(shown["settings"][0]["xy"]) / 1e6, np.array(r["moving"])[:, :2])
        for k in page["items"]:
            i = layout_gallery.INDICES[k]
            assert shown["settings"][k]["hits"] == counts["conflicts"][i]
            assert np.allclose(np.asarray(shown["settings"][k]["xy"]) / 1e6, coords[i], atol=1e-6)
