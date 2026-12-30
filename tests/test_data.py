import numpy as np

from har.data import SAMPLES_PER_WINDOW, activity_name, as_csv


def test_activity_names_match_uci_har_order():
    assert activity_name(0) == "WALKING"
    assert activity_name(5) == "LAYING"


def test_window_serialises_to_csv_with_the_right_shape():
    window = np.random.default_rng(0).normal(size=(SAMPLES_PER_WINDOW, 9))
    text = as_csv(window)
    lines = [line for line in text.strip().splitlines() if line]
    assert len(lines) == SAMPLES_PER_WINDOW
    assert len(lines[0].split(",")) == 9
