import numpy as np

from complaints import compare


def test_the_model_is_chosen_on_validation_not_on_test():
    models = {"a": {"validation_macro_f1": 0.8, "macro_f1": 0.7},
              "b": {"validation_macro_f1": 0.7, "macro_f1": 0.9}}

    assert compare.choose(models) == "a"


def test_near_copies_of_training_texts_are_flagged():
    train = ["the bank closed my account without any notice at all last week",
             "my mortgage servicer lost the escrow payment"]
    test = ["the bank closed my account without any notice at all last week ok",
            "a debt collector calls me at work every single day"]

    assert compare.near_copies(train, test, at_least=0.9).tolist() == [True, False]


def test_near_copies_are_found_across_batches():
    train = [f"unique training sentence number {word}" for word in ["alpha", "beta", "gamma"]]

    flagged = compare.near_copies(train, train, at_least=0.99, batch=2)

    assert np.array_equal(flagged, [True, True, True])
