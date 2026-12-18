"""Digital-precision interventions and grouped voice ranks on generated numeric examples."""

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from turingbench.origin import audio_inputs as a
from turingbench.origin import audio_study as study


def test_real_pcm_eliminates_negative_zero_and_handles_extrema():
    x = np.array([-1.1, -1, -0.51 / 32768, -0.49 / 32768, -0.0, 0.0, 1.0, 1.1], dtype=np.float32)
    out = a.process(x, 4, "001")
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out * 32768, [-32768, -32768, -1, 0, 0, 0, 32767, 32767])
    assert not np.signbit(out[3:]).any()
    assert a.process(x, 4, "000") is x
    assert len(a.process(x, 4, "100")) == 4
    assert np.max(np.abs(a.process(x, 4, "010"))) == pytest.approx(0.95)


def test_matched_pcm_and_abbreviation_exactly_reproduce_original():
    from scipy.signal import resample_poly

    rng = np.random.default_rng(17)
    for n in (16801, 16802, 16803, 17000, 32767):
        x = rng.normal(size=n).astype(np.float32)
        wave = resample_poly(x, 2, 3)
        limit = a.trimmed({"gt": [n, "PCM_16"], "v": [n - 1, "FLOAT"]})
        assert limit == len(resample_poly(x[:-1], 2, 3))
        actual = a.process(wave, limit, "111")
        orig = a.original.standardized(wave, limit)
        assert actual.tobytes() == orig.tobytes()
        assert a.original.extract(actual) == a.original.extract(orig)
    assert a.trimmed({"gt": [24000 * 31, "PCM_16"]}) == 480000


def test_equal_group_and_equal_recording_rank_are_distinct():
    c = study.concordance(["a", "a", "a", "b"], [0.2, 0.4, 0.3, 0.5], [0.5, 0.8, 0.3, 0.1], draws=40)
    assert c["utterance_mean"] == pytest.approx(0.625)
    assert c["speaker_mean"] == pytest.approx(2.5 / 6)
    assert c["ties"] == 1
    d = {
        k: [(0.9, "model") if k[1] == "1" and k in a.CONDITIONS else (0.5, "uncertain") for _ in range(8)]
        for k in study.KEYS
    }
    out = study.effects([str(i // 2) for i in range(8)], d, draws=30)
    for key, stat in out["contrasts"].items():
        assert stat["average"]["delta"] == float(key == "gain")
        for v in stat["pairs"]:
            assert (v["added"], v["removed"]) == (8 if key == "gain" else 0, 0)


def test_zeros_intervention_preserves_all_other_features():
    n = len(a.original.columns())
    layers = {"000": [0] * n, "111": [1] * n}
    after = a.with_original_zeros(layers)
    assert [a.original.columns()[i] for i, v in enumerate(after) if v != 1] == ["exact_zero"]
    assert layers["111"] == [1] * n
