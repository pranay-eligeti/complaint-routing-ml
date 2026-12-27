import numpy as np

from complaints import report


def test_a_model_is_scored_with_its_threshold_chosen_on_validation_only():
    classes = ["a", "b"]
    logits = np.array([[4.0, 0.0], [0.0, 4.0]] * 50)
    truth = np.array([0, 1] * 50)
    wrong_on_test = truth.copy()
    wrong_on_test[:10] = 1 - wrong_on_test[:10]

    result, predicted = report.score(classes, logits, truth, logits, wrong_on_test, target_accuracy=0.95)

    assert result["accuracy"] == 0.9 and result["coverage"] == 1.0
    assert result["answered_accuracy"] == 0.9  # the test set does not move the threshold
    assert result["macro_f1_low"] < result["macro_f1"] < result["macro_f1_high"]
    assert predicted.tolist() == [0, 1] * 50
    assert set(result["f1_by_class"]) == {"a", "b"}
