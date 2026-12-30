"""Dataset loading for UCI HAR.

The public UCI HAR dataset records 30 volunteers wearing a smartphone on the
waist while performing six activities. Each example is a 2.56 s window at
50 Hz: 128 samples of nine channels (body acceleration x/y/z, body angular
velocity x/y/z, total acceleration x/y/z).

Nothing in this module needs the dataset's own 561 pre-computed features;
the pipeline here works from the raw windows so the feature step is visible
and testable.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = ("https://archive.ics.uci.edu/static/public/240/"
       "human+activity+recognition+using+smartphones.zip")

CHANNELS = (
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
)

ACTIVITIES = (
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
)

SAMPLES_PER_WINDOW = 128
SAMPLE_RATE_HZ = 50.0


def dataset_root(root: str | Path = "data") -> Path:
    return Path(root) / "UCI HAR Dataset"


def download(root: str | Path = "data", timeout: float = 300.0) -> Path:
    """Download and unpack the dataset once, return the dataset directory."""
    base = Path(root)
    target = dataset_root(base)
    if target.exists():
        return target

    base.mkdir(parents=True, exist_ok=True)
    archive = base / "uci_har.zip"
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=timeout) as response:  # noqa: S310
        archive.write_bytes(response.read())

    with zipfile.ZipFile(archive) as outer:
        outer.extractall(base)
        for name in outer.namelist():
            if name.endswith(".zip"):
                inner = base / name
                if inner.exists():
                    with zipfile.ZipFile(inner) as nested:
                        nested.extractall(base)

    if not target.exists():
        raise RuntimeError(
            f"dataset did not unpack to {target}; check {base} for the contents"
        )
    return target


def _load_signals(split_dir: Path) -> np.ndarray:
    columns = []
    for channel in CHANNELS:
        path = split_dir / "Inertial Signals" / f"{channel}_{split_dir.name}.txt"
        columns.append(np.loadtxt(path))
    # (n_windows, n_channels, 128) -> (n_windows, 128, n_channels)
    return np.transpose(np.stack(columns, axis=1), (0, 2, 1)).astype(np.float32)


def load_split(root: str | Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (windows, labels, subjects) for 'train' or 'test'."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    folder = dataset_root(root) / split
    X = _load_signals(folder)
    y = np.loadtxt(folder / f"y_{split}.txt", dtype=int) - 1  # labels are 1-based
    subjects = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)
    return X, y, subjects


def activity_name(index: int) -> str:
    return ACTIVITIES[index]


def as_csv(window: np.ndarray) -> str:
    """Serialise one window to CSV text: 128 rows, 9 columns, no header."""
    buffer = io.StringIO()
    np.savetxt(buffer, window, delimiter=",", fmt="%.6f")
    return buffer.getvalue()
