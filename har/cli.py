"""Command line interface: train, evaluate, predict."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from .data import ACTIVITIES, SAMPLES_PER_WINDOW, activity_name, download, load_split
from .features import extract_features, feature_names
from .model import MODEL_NAMES, print_report, save_metrics, train_and_evaluate


def cmd_train(args) -> int:
    download(args.data_dir)
    print("loading dataset")
    X_train, y_train, _ = load_split(args.data_dir, "train")
    X_test, y_test, _ = load_split(args.data_dir, "test")
    print(f"windows: {X_train.shape[0]} train / {X_test.shape[0]} test")

    print("extracting features")
    F_train = extract_features(X_train)
    F_test = extract_features(X_test)
    print(f"feature vectors: {F_train.shape[1]} per window")

    artifacts = Path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "feature_names.json").write_text(
        json.dumps(feature_names(), indent=2), encoding="utf-8")

    results = {}
    for name in args.models:
        metrics, model, scaler = train_and_evaluate(
            name, F_train, y_train, F_test, y_test, seed=args.seed)
        print_report(metrics)
        save_metrics(artifacts / f"metrics_{name}.json", metrics)
        joblib.dump({"model": model, "scaler": scaler, "features": feature_names()},
                    artifacts / f"model_{name}.joblib")
        results[name] = metrics

    if len(results) > 1:
        print("\nsummary")
        for name, metrics in results.items():
            print(f"  {name:<15} accuracy {metrics['accuracy']:.4f}   "
                  f"macro F1 {metrics['macro_f1']:.4f}")
    return 0


def cmd_predict(args) -> int:
    bundle = joblib.load(args.model)
    window = np.loadtxt(args.window, delimiter=",")
    if window.shape != (SAMPLES_PER_WINDOW, 9):
        print(f"expected a {SAMPLES_PER_WINDOW}x9 window, got {window.shape}",
              file=sys.stderr)
        return 2
    features = extract_features(window[None, :, :])
    probabilities = bundle["model"].predict_proba(bundle["scaler"].transform(features))[0]
    order = np.argsort(probabilities)[::-1]
    print(f"prediction : {activity_name(int(order[0]))} "
          f"({probabilities[order[0]] * 100:.1f}%)")
    print("top 3      : " + ", ".join(
        f"{activity_name(int(i))} {probabilities[i] * 100:.1f}%" for i in order[:3]))
    return 0


def cmd_evaluate(args) -> int:
    download(args.data_dir)
    bundle = joblib.load(args.model)
    X_test, y_test, _ = load_split(args.data_dir, "test")
    from .model import evaluate

    metrics = evaluate(bundle["model"], bundle["scaler"],
                       extract_features(X_test), y_test)
    metrics["model"] = Path(args.model).stem
    print_report(metrics)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Human activity recognition on UCI HAR sensor windows.")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train and evaluate on UCI HAR")
    train.add_argument("--data-dir", default="data")
    train.add_argument("--artifacts", default="artifacts")
    train.add_argument("--models", nargs="+", default=list(MODEL_NAMES),
                       choices=MODEL_NAMES)
    train.add_argument("--seed", type=int, default=42)
    train.set_defaults(func=cmd_train)

    predict = sub.add_parser("predict", help="classify one 128x9 window CSV")
    predict.add_argument("--window", required=True)
    predict.add_argument("--model", default="artifacts/model_random_forest.joblib")
    predict.set_defaults(func=cmd_predict)

    evaluate = sub.add_parser("evaluate", help="score a saved model on the test split")
    evaluate.add_argument("--model", default="artifacts/model_random_forest.joblib")
    evaluate.add_argument("--data-dir", default="data")
    evaluate.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
