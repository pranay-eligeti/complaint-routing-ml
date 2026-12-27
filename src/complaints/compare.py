"""Pick the model on validation data, then report how sure we can be about the difference.

    python -m complaints.compare     adds "chosen", comparisons and checks to docs/metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from complaints import evaluate, report
from complaints.baseline import clean


def choose(models: dict) -> str:
    return max(models, key=lambda name: models[name]["validation_macro_f1"])


def near_copies(train_texts, test_texts, at_least: float = 0.9, batch: int = 200) -> np.ndarray:
    """Which test texts are almost the same as some training text (cosine of TF-IDF vectors)."""
    vectoriser = TfidfVectorizer(preprocessor=clean, dtype=np.float32)
    train = vectoriser.fit_transform(train_texts).T.tocsr()
    test = vectoriser.transform(test_texts)
    flagged = np.zeros(test.shape[0], dtype=bool)
    for start in range(0, test.shape[0], batch):
        similarity = test[start:start + batch] @ train
        flagged[start:start + batch] = similarity.max(axis=1).toarray().ravel() >= at_least - 1e-6
    return flagged


def main() -> None:
    splits = report.load_splits()
    classes = sorted(splits["train"]["product"].unique())
    truth = splits["test"]["product"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    document = json.loads(report.METRICS.read_text(encoding="utf-8"))
    models = document["models"]
    predicted = {name: np.load(Path("data/processed") / f"predicted_{name}.npy") for name in models}

    best = choose(models)
    keys = ("macro_f1", "macro_f1_low", "macro_f1_high", "answered_accuracy", "coverage", "threshold")
    document["chosen"] = {"name": best, **{k: models[best][k] for k in keys}}
    others = sorted((n for n in models if n != best), key=lambda n: -models[n]["validation_macro_f1"])
    document["mcnemar_against_chosen"] = {
        other: evaluate.mcnemar_test(truth, predicted[best], predicted[other]) for other in others}

    copies = near_copies(splits["train"]["text"], splits["test"]["text"])
    document["near_copy_check"] = {
        "test_rows_nearly_identical_to_a_training_row": int(copies.sum()),
        "share": float(copies.mean()),
        "chosen_macro_f1_without_them": evaluate.macro_f1(truth[~copies], predicted[best][~copies]),
    }
    words = {name: part["text"].str.split().str.len() for name, part in splits.items()}
    document["drift_train_to_test"] = {
        "product_mix_psi": evaluate.psi(splits["train"]["product"], splits["test"]["product"]),
        "median_words": {name: float(w.median()) for name, w in words.items()},
    }
    report.METRICS.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in document.items() if k != "models"}, indent=2))


if __name__ == "__main__":
    main()
