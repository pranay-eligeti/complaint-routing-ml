"""Scores, uncertainty and the rule for when to hand a complaint to a person."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar

NEVER = 1.01  # a threshold no confidence can reach


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, truth: np.ndarray) -> float:
    """One number that rescales the scores so that confidence means what it says (validation data)."""

    def loss(log_temperature: float) -> float:
        probability = softmax(logits / np.exp(log_temperature))
        return -np.log(probability[np.arange(len(truth)), truth] + 1e-12).mean()

    return float(np.exp(minimize_scalar(loss, bounds=(-3, 5), method="bounded").x))


def choose_threshold(confidence: np.ndarray, correct: np.ndarray, target_accuracy: float) -> float:
    """The lowest confidence at which everything answered still reaches the target accuracy."""
    order = np.argsort(-confidence, kind="stable")
    ranked, hits = confidence[order], correct[order]
    accuracy = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    last_of_its_value = np.append(ranked[:-1] != ranked[1:], True)
    good = np.flatnonzero(last_of_its_value & (accuracy >= target_accuracy))
    return float(ranked[good[-1]]) if good.size else NEVER


def selective(confidence: np.ndarray, correct: np.ndarray, threshold: float) -> dict[str, float]:
    answered = confidence >= threshold
    return {"coverage": float(answered.mean()),
            "accuracy": float(correct[answered].mean()) if answered.any() else 0.0}


def macro_f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(f1_score(truth, predicted, average="macro", zero_division=0))


def macro_f1_interval(truth, predicted, samples: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Macro-F1 with a 95% bootstrap interval over the test cases."""
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(samples):
        pick = rng.integers(0, len(truth), len(truth))
        scores.append(macro_f1(truth[pick], predicted[pick]))
    low, high = np.percentile(scores, [2.5, 97.5])
    return macro_f1(truth, predicted), float(low), float(high)


def mcnemar_test(truth, first, second) -> dict[str, float]:
    """Is the difference between two models on the same cases more than chance?"""
    truth, first, second = map(np.asarray, (truth, first, second))
    a, b = first == truth, second == truth
    table = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    exact = table[0][1] + table[1][0] < 25
    result = mcnemar(table, exact=exact, correction=not exact)
    return {"only_first_right": table[0][1], "only_second_right": table[1][0],
            "p_value": float(result.pvalue)}


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.minimum((confidence * bins).astype(int), bins - 1)
    error = 0.0
    for bin_number in np.unique(edges):
        inside = edges == bin_number
        error += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(error)


def psi(reference, current) -> float:
    """Population stability index between two sets of labels; above 0.25 is a large change."""
    labels = sorted(set(reference) | set(current))

    def shares(values) -> np.ndarray:
        values = list(values)
        return np.array([max(values.count(label) / len(values), 1e-4) for label in labels])

    before, after = shares(reference), shares(current)
    return float(((after - before) * np.log(after / before)).sum())
