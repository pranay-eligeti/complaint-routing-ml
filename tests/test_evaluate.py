import numpy as np
import pytest

from complaints import evaluate


def test_threshold_is_the_lowest_that_reaches_the_target_accuracy_on_what_is_answered():
    confidence = np.array([0.95, 0.9, 0.8, 0.6, 0.55, 0.4])
    correct = np.array([1, 1, 1, 0, 1, 0], dtype=bool)

    threshold = evaluate.choose_threshold(confidence, correct, target_accuracy=0.9)

    assert threshold == 0.8
    assert evaluate.selective(confidence, correct, threshold) == {"coverage": 0.5, "accuracy": 1.0}


def test_when_no_threshold_reaches_the_target_nothing_is_answered_automatically():
    assert evaluate.choose_threshold(np.array([0.9]), np.array([False]), 0.9) == 1.01


def test_bootstrap_interval_surrounds_the_score_and_is_repeatable():
    truth = np.array([0, 1, 2] * 40)
    predicted = truth.copy()
    predicted[::7] = 0

    score, low, high = evaluate.macro_f1_interval(truth, predicted, samples=300)

    assert low < score < high
    assert (score, low, high) == evaluate.macro_f1_interval(truth, predicted, samples=300)


def test_mcnemar_uses_only_the_cases_where_the_two_models_disagree():
    truth = np.zeros(100, dtype=int)
    first, second = truth.copy(), truth.copy()
    second[:30] = 1

    result = evaluate.mcnemar_test(truth, first, second)

    assert (result["only_first_right"], result["only_second_right"]) == (30, 0)
    assert result["p_value"] < 0.001


def test_calibration_error_is_zero_when_confidence_matches_accuracy():
    confidence = np.full(10, 0.7)
    correct = np.array([1] * 7 + [0] * 3, dtype=bool)

    assert evaluate.expected_calibration_error(confidence, correct) == pytest.approx(0.0)


def test_temperature_scaling_softens_overconfident_scores():
    logits = np.array([[6.0, 0.0]] * 10)
    truth = np.array([0] * 7 + [1] * 3)

    temperature = evaluate.fit_temperature(logits, truth)

    assert temperature > 3
    assert evaluate.softmax(logits / temperature)[0, 0] == pytest.approx(0.7, abs=0.02)


def test_population_stability_index_flags_a_changed_mix():
    reference = ["a"] * 50 + ["b"] * 50

    assert evaluate.psi(reference, reference) == pytest.approx(0.0, abs=1e-9)
    assert evaluate.psi(reference, ["a"] * 90 + ["b"] * 10) > 0.25
