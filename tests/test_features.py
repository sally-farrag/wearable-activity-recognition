import numpy as np
import pytest

from har.features import extract_features, feature_names


def test_feature_vector_length_matches_names():
    windows = np.zeros((3, 128, 9), dtype=np.float32)
    features = extract_features(windows)
    assert features.shape == (3, len(feature_names()))


def test_constant_signal_has_no_variation():
    window = np.full((1, 128, 9), 2.0, dtype=np.float32)
    features = extract_features(window)[0]
    names = feature_names()
    row = dict(zip(names, features))
    assert row["ch0_mean"] == pytest.approx(2.0)
    assert row["ch0_rms"] == pytest.approx(2.0)
    assert row["ch0_std"] == pytest.approx(0.0)
    assert row["ch0_zcr"] == pytest.approx(0.0)
    assert row["acc_corr_xy"] == pytest.approx(0.0)


def test_a_sine_wave_has_a_dominant_frequency():
    t = np.arange(128) / 50.0
    window = np.zeros((1, 128, 9), dtype=np.float32)
    window[0, :, 0] = np.sin(2 * np.pi * 5.0 * t)  # 5 Hz on channel 0
    row = dict(zip(feature_names(), extract_features(window)[0]))
    assert row["ch0_dom_freq"] == pytest.approx(5.0, abs=0.5)


def test_magnitude_features_track_axis_energy():
    window = np.zeros((1, 128, 9), dtype=np.float32)
    window[0, :, 0] = 3.0
    window[0, :, 1] = 4.0
    row = dict(zip(feature_names(), extract_features(window)[0]))
    assert row["acc_mag_mean"] == pytest.approx(5.0)


def test_wrong_shape_is_rejected():
    with pytest.raises(ValueError):
        extract_features(np.zeros((2, 100, 9), dtype=np.float32))
    with pytest.raises(ValueError):
        extract_features(np.zeros((2, 128, 6), dtype=np.float32))
