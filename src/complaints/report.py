"""One way of scoring every model, so that they can be compared, and record them in MLflow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from complaints import evaluate

TARGET_ACCURACY = 0.95  # of what is routed without a person
METRICS = Path("docs/metrics.json")
TRACKING_URI = "sqlite:///mlflow.db"


def load_splits(folder: Path = Path("data/processed")) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(folder / f"{name}.parquet") for name in ("train", "validation", "test")}


def score(classes, validation_logits, validation_truth, test_logits, test_truth,
          target_accuracy: float = TARGET_ACCURACY) -> tuple[dict, np.ndarray]:
    """Temperature and threshold come from validation; every reported figure comes from test."""
    temperature = evaluate.fit_temperature(validation_logits, validation_truth)
    validation = evaluate.softmax(validation_logits / temperature)
    threshold = evaluate.choose_threshold(
        validation.max(axis=1), validation.argmax(axis=1) == validation_truth, target_accuracy)

    probability = evaluate.softmax(test_logits / temperature)
    predicted, confidence = probability.argmax(axis=1), probability.max(axis=1)
    correct = predicted == test_truth
    f1, low, high = evaluate.macro_f1_interval(test_truth, predicted)
    answered = evaluate.selective(confidence, correct, threshold)
    per_class = f1_score(test_truth, predicted, average=None, labels=range(len(classes)), zero_division=0)
    result = {
        "macro_f1": f1, "macro_f1_low": low, "macro_f1_high": high,
        "validation_macro_f1": evaluate.macro_f1(validation_truth, validation.argmax(axis=1)),
        "accuracy": float(correct.mean()),
        "calibration_error": evaluate.expected_calibration_error(confidence, correct),
        "temperature": temperature, "threshold": threshold,
        "coverage": answered["coverage"], "answered_accuracy": answered["accuracy"],
        "f1_by_class": {str(name): float(value) for name, value in zip(classes, per_class, strict=True)},
    }
    return result, predicted


def record(name: str, result: dict, parameters: dict, predicted: np.ndarray,
           folder: Path = Path("data/processed")) -> None:
    """Save to docs/metrics.json and MLflow; keep test predictions for paired comparisons."""
    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("complaint-routing")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(parameters)
        mlflow.log_metrics({k: v for k, v in result.items() if isinstance(v, float)})
        mlflow.log_dict(result["f1_by_class"], "f1_by_class.json")
    document = json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {"models": {}}
    document["models"][name] = {**result, "parameters": parameters}
    METRICS.parent.mkdir(exist_ok=True)
    METRICS.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    np.save(folder / f"predicted_{name}.npy", predicted)
