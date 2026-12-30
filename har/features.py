"""Feature extraction from a raw sensor window.

Nine channels of 128 samples become a fixed-length vector of time-domain,
correlation and frequency-domain features. The choices are deliberately
simple and explainable: no learned representation, nothing that needs the
dataset's own feature files.
"""

from __future__ import annotations

import numpy as np

from .data import SAMPLE_RATE_HZ

CHANNEL_COUNT = 9


def _channel_stats(window: np.ndarray) -> tuple[list[str], list[np.ndarray]]:
    """Mean, std, min, max, RMS, energy and zero-crossing rate per channel."""
    names, values = [], []
    for c in range(window.shape[2]):
        x = window[:, :, c]
        names += [f"ch{c}_mean", f"ch{c}_std", f"ch{c}_min",
                  f"ch{c}_max", f"ch{c}_rms", f"ch{c}_energy",
                  f"ch{c}_zcr"]
        values += [
            x.mean(axis=1),
            x.std(axis=1),
            x.min(axis=1),
            x.max(axis=1),
            np.sqrt((x ** 2).mean(axis=1)),
            (x ** 2).sum(axis=1),
            (np.abs(np.diff(np.signbit(x).astype(np.int8), axis=1))).sum(axis=1)
            / x.shape[1],
        ]
    return names, values


def _correlations(window: np.ndarray) -> tuple[list[str], list[np.ndarray]]:
    """Axis correlations: how the three axes of each sensor move together."""
    names, values = [], []
    for label, (a, b, c) in (("acc", (0, 1, 2)), ("gyro", (3, 4, 5))):
        for i, j, tag in ((a, b, "xy"), (a, c, "xz"), (b, c, "yz")):
            xi = window[:, :, i] - window[:, :, i].mean(axis=1, keepdims=True)
            xj = window[:, :, j] - window[:, :, j].mean(axis=1, keepdims=True)
            denom = np.sqrt((xi ** 2).sum(axis=1) * (xj ** 2).sum(axis=1))
            corr = np.divide((xi * xj).sum(axis=1), denom,
                             out=np.zeros_like(denom), where=denom > 0)
            names.append(f"{label}_corr_{tag}")
            values.append(corr)
    return names, values


def _magnitudes(window: np.ndarray) -> tuple[list[str], list[np.ndarray]]:
    """Magnitude of each 3-axis sensor: orientation-independent movement."""
    names, values = [], []
    for label, axes in (("acc", (0, 1, 2)), ("gyro", (3, 4, 5))):
        mag = np.sqrt((window[:, :, list(axes)] ** 2).sum(axis=2))
        names += [f"{label}_mag_mean", f"{label}_mag_std"]
        values += [mag.mean(axis=1), mag.std(axis=1)]
    return names, values


def _spectral(window: np.ndarray) -> tuple[list[str], list[np.ndarray]]:
    """Dominant frequency, spectral energy and spectral entropy per channel."""
    names, values = [], []
    n = window.shape[1]
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE_HZ)
    for c in range(window.shape[2]):
        spectrum = np.abs(np.fft.rfft(window[:, :, c], axis=1))
        power = spectrum ** 2
        total = power.sum(axis=1)
        names += [f"ch{c}_dom_freq", f"ch{c}_spec_energy", f"ch{c}_spec_entropy"]
        values += [
            freqs[np.argmax(spectrum, axis=1)],
            total / n,
            _entropy(power, total),
        ]
    return names, values


def _entropy(power: np.ndarray, total: np.ndarray) -> np.ndarray:
    safe = np.where(total > 0, total, 1.0)
    p = power / safe[:, None]
    p = np.where(p > 0, p, 1.0)
    return -(p * np.log2(p)).sum(axis=1)


def feature_names() -> list[str]:
    """Names in the order extract_features() emits them."""
    probe = np.zeros((1, 128, CHANNEL_COUNT), dtype=np.float32)
    names: list[str] = []
    for part in (_channel_stats, _correlations, _magnitudes, _spectral):
        part_names, _ = part(probe)
        names += part_names
    return names


def extract_features(windows: np.ndarray) -> np.ndarray:
    """(n, 128, 9) raw windows -> (n, d) feature matrix."""
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim != 3 or windows.shape[1] != 128 or windows.shape[2] != CHANNEL_COUNT:
        raise ValueError(
            f"expected shape (n, 128, 9), got {windows.shape}"
        )
    blocks: list[np.ndarray] = []
    for part in (_channel_stats, _correlations, _magnitudes, _spectral):
        _, values = part(windows)
        blocks += values
    return np.column_stack(blocks).astype(np.float32)
