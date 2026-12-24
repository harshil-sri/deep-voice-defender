"""Checks on the pieces that can silently corrupt results. Run: pytest tests/test_detector.py"""

import numpy as np
import pytest

from detector.audio import CONDITIONS, SR, augment, corrupt, fit_length, opus, trim_edges
from detector.metrics import at_threshold, eer
from detector.store import Store, Writer, to_i16


@pytest.fixture
def speechlike():
    t = np.arange(4 * SR) / SR
    env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
    tone = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((140, 280, 560, 1120), 1))
    return (0.2 * env * tone).astype(np.float32)


def test_eer_known_values():
    assert eer([2, 3, 4], [-1, 0, 1])[0] == 0
    assert eer([-1, 0, 1], [2, 3, 4])[0] == 1
    rng = np.random.default_rng(0)
    # two unit normals 2 apart: EER = Phi(-1) = 15.87%
    assert eer(rng.normal(2, 1, 200000), rng.normal(0, 1, 200000))[0] == pytest.approx(0.1587, abs=0.003)


def test_threshold_rates_direction():
    r = at_threshold(np.array([0.9, 0.2]), np.array([0.1, 0.8, 0.3, 0.2]), 0.5)
    assert r == {"real_called_fake": 0.5, "fake_called_real": 0.25}


def test_trim_removes_only_edge_silence(speechlike):
    padded = np.concatenate([np.zeros(SR), speechlike, np.zeros(2 * SR)]).astype(np.float32)
    out = trim_edges(padded)
    assert abs(len(out) - len(speechlike)) < 0.15 * SR


def test_fit_length_repeats_instead_of_zero_padding(speechlike):
    x = fit_length(speechlike[:SR], 4 * SR)
    assert len(x) == 4 * SR
    np.testing.assert_array_equal(x[:SR], x[SR:2 * SR])


def test_opus_is_aligned_and_bitrate_matters(speechlike):
    def snr(y):
        return 10 * np.log10(np.mean(speechlike ** 2) / np.mean((speechlike - y) ** 2))
    lo, hi = opus(speechlike, 6), opus(speechlike, 64)
    assert len(lo) == len(speechlike)
    assert np.corrcoef(speechlike, hi)[0, 1] > 0.95
    assert snr(hi) > snr(lo)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_conditions_are_deterministic_and_valid(speechlike, condition):
    a, b = corrupt(speechlike, condition, 7), corrupt(speechlike, condition, 7)
    np.testing.assert_array_equal(a, b)
    assert len(a) == len(speechlike) and np.isfinite(a).all() and np.abs(a).max() <= 1


def test_augment_is_always_finite_and_same_length(speechlike):
    for s in range(60):
        y = augment(speechlike, np.random.default_rng(s))
        assert len(y) == len(speechlike) and np.isfinite(y).all() and np.abs(y).max() <= 1.0


def test_store_round_trip(tmp_path, speechlike):
    w = Writer(str(tmp_path), "t")
    meta = dict(corpus="c", attack="A01", speaker="s", condition="clean")
    w.add(to_i16(speechlike), utt="a", label=1, **meta)
    w.add(to_i16(speechlike[:SR] * 0.5), utt="b", label=0, **meta)
    w.close()
    st = Store(str(tmp_path), "t")
    assert st.labels.tolist() == [1, 0] and len(st.wave(1)) == SR
    np.testing.assert_allclose(st.wave(0), speechlike, atol=1e-4)
