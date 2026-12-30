# Wearable Activity Recognition

Classifies what a person is doing from wearable motion sensors: walking,
walking upstairs, walking downstairs, sitting, standing or lying down. Nine
channels of accelerometer and gyroscope data (2.56 s windows at 50 Hz) become
100 hand-built features, and two classifiers are trained and compared.

The classifiers are trained and evaluated on a public dataset, so the
numbers can be checked by anyone.

**What it does not handle:** transitions between activities, since every 2.56 s window gets a
single label; any activity outside the six in UCI HAR; and data from a device worn anywhere
other than the waist, which is where this dataset's phone sat.

## Results

Measured by this code on the official UCI HAR test split (2,947 windows from
9 subjects who are not in the training set), seed 42:

| Model | Accuracy | Macro F1 | Train time |
| --- | --- | --- | --- |
| Random forest (300 trees) | **0.9077** | 0.9055 | 10.5 s |
| Neural network (128-64) | 0.9030 | 0.9012 | 1.0 s |

Per class, random forest:

| Activity | Precision | Recall | F1 | Windows |
| --- | --- | --- | --- | --- |
| WALKING | 0.916 | 0.952 | 0.934 | 496 |
| WALKING_UPSTAIRS | 0.847 | 0.928 | 0.885 | 471 |
| WALKING_DOWNSTAIRS | 0.953 | 0.812 | 0.877 | 420 |
| SITTING | 0.871 | 0.851 | 0.861 | 491 |
| STANDING | 0.869 | 0.883 | 0.876 | 532 |
| LAYING | 1.000 | 1.000 | 1.000 | 537 |

The confusion that matters is SITTING vs STANDING (71 + 62 windows swapped
one way, none the other). That is the known hard pair in this dataset: both
are stationary, and the difference is mostly a small tilt. Every mistake the
model makes is a walking-class mix-up or that pair; it never confuses lying
down with anything.

Run `python main.py train` and you get these numbers, or numbers very close to
them, on your machine. The full per-class report and confusion matrix are
written to `artifacts/metrics_<model>.json`.

## Quick start

```bash
pip install -r requirements.txt
python main.py train                      # downloads UCI HAR (~60 MB), trains, evaluates
python main.py predict --window examples/sample_window.csv
```

Training both models takes about 15 s after the download. `examples/sample_window.csv`
is one window from the test split (walking) so the predict command works out
of the box.

## How it works

```
raw window (128 samples x 9 channels)
   │
   ├─ per-channel time domain: mean, std, min, max, RMS, energy, zero-crossing rate
   ├─ axis correlations: acc xy/xz/yz, gyro xy/xz/yz
   ├─ magnitudes: mean and std of the 3-axis magnitude per sensor
   └─ frequency domain: dominant frequency, spectral energy, spectral entropy
   │
100 features ─► standardise ─► random forest / neural network ─► activity
```

The point of starting from raw windows rather than the dataset's own 561
pre-computed features is that the feature step is visible, explainable and
testable - `tests/test_features.py` checks the maths against signals with
known answers (a 5 Hz sine wave must report a 5 Hz dominant frequency).

## Files

| Path | What it holds |
| --- | --- |
| `har/data.py` | download, unpack and load the UCI HAR splits |
| `har/features.py` | the 100 features, vectorised over windows |
| `har/model.py` | model definitions, training, evaluation, reporting |
| `har/cli.py` | `train`, `evaluate`, `predict` |
| `tests/` | feature maths, model smoke tests, data helpers |

## What this is not

* **Trained on a public dataset, not on recordings of my own.** This
  repository trains on the public UCI HAR dataset (30 volunteers, Samsung
  Galaxy S II on the waist), which is why the results above are reproducible
  by anyone.
* **Not a state-of-the-art claim.** Published results on this dataset reach
  the mid 90s with deeper models and the full 561-feature set. 90% from 100
  hand-built features is the honest ceiling of this approach, not a record.
* **Not real-time.** This is window-at-a-time classification of recorded
  data. Streaming, buffering and on-device inference are not implemented.
* **No subject-independent cross-validation.** The reported numbers use the
  dataset's own train/test split, which is subject-disjoint by construction
  but is a single split, not a cross-validated estimate.

## Dataset

UCI Machine Learning Repository, *Human Activity Recognition Using
Smartphones* (dataset 240). 30 volunteers aged 19-48, six activities, 50 Hz
accelerometer and gyroscope from a waist-mounted phone. The loader downloads
it on first run; `data/` is git-ignored.

## Licence

MIT for this code, see `LICENSE`. The UCI HAR dataset keeps its own terms.
