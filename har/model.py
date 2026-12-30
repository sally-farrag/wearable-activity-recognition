"""Training and evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .data import ACTIVITIES
from .features import extract_features

MODEL_NAMES = ("random_forest", "mlp")


def build_model(name: str, seed: int = 42):
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, n_jobs=-1, random_state=seed
        )
    if name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            alpha=1e-4,
            batch_size=128,
            learning_rate_init=1e-3,
            max_iter=400,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=seed,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def fit(name: str, X_train: np.ndarray, y_train: np.ndarray, seed: int = 42):
    """Scale the features, fit the model, return (model, scaler, train_seconds)."""
    scaler = StandardScaler().fit(X_train)
    model = build_model(name, seed=seed)
    started = time.perf_counter()
    model.fit(scaler.transform(X_train), y_train)
    elapsed = time.perf_counter() - started
    return model, scaler, elapsed


def evaluate(model, scaler, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    predictions = model.predict(scaler.transform(X_test))
    labels = list(range(len(ACTIVITIES)))
    report = classification_report(
        y_test, predictions, labels=labels, target_names=list(ACTIVITIES),
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "per_class": {
            name: {
                "precision": round(report[name]["precision"], 4),
                "recall": round(report[name]["recall"], 4),
                "f1": round(report[name]["f1-score"], 4),
                "support": int(report[name]["support"]),
            }
            for name in ACTIVITIES
        },
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
    }


def train_and_evaluate(name: str, X_train, y_train, X_test, y_test,
                       seed: int = 42) -> tuple[dict, object, object]:
    model, scaler, seconds = fit(name, X_train, y_train, seed=seed)
    metrics = evaluate(model, scaler, X_test, y_test)
    metrics["model"] = name
    metrics["train_seconds"] = round(seconds, 2)
    metrics["n_train"] = int(len(y_train))
    metrics["n_test"] = int(len(y_test))
    return metrics, model, scaler


def save_metrics(path: str | Path, metrics: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def print_report(metrics: dict) -> None:
    print(f"\n{metrics['model']}  (trained in {metrics['train_seconds']} s "
          f"on {metrics['n_train']} windows, tested on {metrics['n_test']})")
    print(f"  accuracy : {metrics['accuracy']:.4f}")
    print(f"  macro F1 : {metrics['macro_f1']:.4f}")
    print(f"  {'activity':<20}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
    for name, row in metrics["per_class"].items():
        print(f"  {name:<20}{row['precision']:>10.3f}{row['recall']:>9.3f}"
              f"{row['f1']:>8.3f}{row['support']:>9}")
    print("  confusion matrix (rows = true, cols = predicted):")
    for name, row in zip(ACTIVITIES, metrics["confusion_matrix"]):
        print(f"    {name:<20}" + "".join(f"{v:>7}" for v in row))
