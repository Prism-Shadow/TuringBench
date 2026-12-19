"""Exact ordering probabilities, boundary rules and published cinema tables."""

from pathlib import Path

import pytest

from turingbench.origin import explorer
from turingbench.origin.catalog import RESULTS, load_json
from turingbench.origin.common import RELEASE


def test_cinema_labels_are_available_offline_without_the_archive_or_numpy():
    rows = explorer.cinema_panel()
    orders = load_json(RESULTS / "cinema" / "orders.json")
    expected = {"scale": (114, 8355), "distance": (113, 2776), "duration": (217, 30357)}
    assert set(rows) == set(expected) == set(orders)
    for key, group in rows.items():
        by_id = {r["film"]: r for r in orders[key]}
        assert (len(group["rows"]), group["n"]) == expected[key]
        assert sum(len(x[3]) for x in group["rows"]) == 8 * group["n"]
        for case, year, fold, series in group["rows"]:
            assert year < 2022 and fold in group["models"]
            q = by_id.pop(case)
            assert len(q["feasible"]) * 8 == len(series)
            for i, (n, a, b) in enumerate(zip(q["feasible"], q["one"], q["two"], strict=True)):
                raw = series[i * 8 : (i + 1) * 8]
                assert 1 <= n <= 720
                assert sorted(a) == sorted(raw) == sorted(b)
                assert a[::7] == raw[::7] == b[::7]
        assert not by_id
    assert (Path(RELEASE) / "explorer.html").stat().st_size > 0


def test_cuts_reset_at_missing_or_discontinuous_times_and_do_not_split_ties():
    np = pytest.importorskip("numpy")
    from turingbench.origin import cinema_inputs as src

    rows = [(0, 0, 2), (1, 1, 2), (2, 2, 3), (3, 3, 9), (4, 4, 3), (5, 7, 1), (6, 8, 0), (7, 9, 2)]
    assert list(src.scales(rows)) == [[2, 3], [3], [1, 0, 2]]
    assert list(src.scales(rows, False)) == [[2, 3], [3], [1], [2]]
    assert src.pack([[2, 3, 4, 3, 2, 3, 4], [3, 7, 4, 6, 7, 3, 6, 5]]) == (["37467365"], 15)
    cols, vals = src.alignment(
        [[40, "cut", 2], [88, "cut", 3], [160, "cut", 100], [184, "cut", 1], [208, "cut", None]]
    )
    assert cols == dict(frame=0, seconds=2, offset=0, fps=24, ok=3, pairs=4)
    np.testing.assert_array_equal(vals, [48, 72, 0, 24])
    assert list(src.quintiles(vals)) == [[2, 4], [0]]
    assert list(src.quintiles([10, 10, 10, 0, 10, 10])) == [[2, 2, 2], [2, 2]]


def test_counts_are_normalized_and_hold_out_whole_films():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import cinema as c

    one = dict(fold="a", x=c.decode(["01230123", "21022304"]))
    two = dict(fold="b", x=c.decode(["34341421"]))
    tables, meta = c.train([one, two], "a", "duration")
    assert meta == dict(films=1, blocks=1)
    for got, expect in zip(tables, c.fit(two["x"], 5), strict=True):
        np.testing.assert_allclose(np.exp(got).sum(axis=-1), 1)
        np.testing.assert_array_equal(got, expect)
    with pytest.raises(ValueError):
        c.decode(["1234567"])


def test_exact_enumeration_accounts_for_duplicates_and_ties():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import cinema as c

    x = c.decode(["34364345"])[0]
    tables = [np.zeros((9,) * k) for k in range(1, 4)]
    n, m, a, top = c.evaluate(x, tables, "scale", "trial")
    assert n == 8 and a[:, 3].tolist() == [8, 8]
    assert a[:, 1].tolist() == [0.5, 0.5]
    assert m[0, 0] == 0 and m[1, -1] == pytest.approx(0.125)
    for r in m[2:]:
        np.testing.assert_allclose(r, m[1])
    assert all(s[0] == "3" and s[-1] == "5" for s in top)
    n, m, a, _ = c.evaluate(c.decode(["34343434"])[0], tables, "scale", "trial")
    assert n == 1 and np.allclose(m[:, 0], 1, atol=1e-12, rtol=0)
    n, m, a, _ = c.evaluate(c.decode(["01010101"])[0], tables, "duration", "trial")
    assert n == 20 and m[1, -1] == pytest.approx(1 / 20)
    with pytest.raises(ValueError):
        c.candidates(c.decode(["00111222"])[0], True)


def test_known_models_have_directional_information_and_symmetric_ones_do_not():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from turingbench.origin import cinema as c

    x = c.decode(["01021203"])[0]
    tables = c.fit(x[None, :], 5)
    raw = c.scores(tables, x[None, :])
    rev = c.scores(tables, x[None, ::-1])
    n, m, a, top = c.evaluate(x, tables, "duration", "t")
    assert n == 90
    np.testing.assert_allclose(a[:, 1], (raw > rev).ravel().astype(float))
    assert np.all(m[:, -1] >= 0) and np.all((m[:, -1] - 1) <= 1e-10)
    assert not np.allclose(m[1], m[-1])
