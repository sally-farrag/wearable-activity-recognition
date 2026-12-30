import numpy as np

from har.features import extract_features
from har.model import evaluate, fit


def synthetic_dataset(n_per_class=40, seed=0):
    """Three classes separated by dominant frequency, with a little noise."""
    rng = np.random.default_rng(seed)
    windows, labels = [], []
    t = np.arange(128) / 50.0
    for label, freq in enumerate([1.0, 5.0, 12.0]):
        for _ in range(n_per_class):
            window = np.zeros((128, 9), dtype=np.float32)
            for channel in range(9):
                phase = rng.uniform(0, 2 * np.pi)
                amplitude = 1.0 + 0.2 * channel
                window[:, channel] = (
                    amplitude * np.sin(2 * np.pi * freq * t + phase)
                    + rng.normal(0, 0.1, 128)
                )
            windows.append(window)
            labels.append(label)
    return np.stack(windows), np.array(labels)


def shuffled(X, y, seed=1):
    order = np.random.default_rng(seed).permutation(len(y))
    return X[order], y[order]


def test_random_forest_learns_separable_classes():
    X, y = shuffled(*synthetic_dataset())
    features = extract_features(X)
    split = 80
    model, scaler, seconds = fit("random_forest", features[:split], y[:split])
    assert seconds >= 0
    metrics = evaluate(model, scaler, features[split:], y[split:])
    assert metrics["accuracy"] > 0.9
    assert set(metrics["per_class"]) == {
        "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
        "SITTING", "STANDING", "LAYING",
    }
    assert len(metrics["confusion_matrix"]) == 6


def test_mlp_trains_on_the_same_problem():
    X, y = shuffled(*synthetic_dataset(n_per_class=60))
    features = extract_features(X)
    model, scaler, _ = fit("mlp", features[:120], y[:120])
    metrics = evaluate(model, scaler, features[120:], y[120:])
    assert metrics["accuracy"] > 0.8
