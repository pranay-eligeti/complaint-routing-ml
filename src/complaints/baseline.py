"""Two baselines: always the commonest product, and TF-IDF with logistic regression.

Text is read in batches and the regression is trained by stochastic gradient descent, so the
whole run fits on a laptop that has little free memory.

    python -m complaints.baseline
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

from complaints import evaluate, report
from complaints.text import clean


def make_features(size: int = 2**17) -> Pipeline:
    """TF-IDF over hashed words and word pairs.

    Hashing keeps no vocabulary in memory, so this also runs on a laptop with little to spare.
    """
    return Pipeline([
        ("counts", HashingVectorizer(preprocessor=clean, ngram_range=(1, 2), n_features=size,
                                     alternate_sign=False, norm=None, dtype=np.float32)),
        ("tfidf", TfidfTransformer(sublinear_tf=True)),
    ])


def features_in_batches(features: Pipeline, path: Path, fit: bool = False, batch: int = 5000):
    """Features for the text column of a parquet file, without holding all the text in memory."""
    counts, tfidf = features.named_steps["counts"], features.named_steps["tfidf"]
    parts = pq.ParquetFile(path).iter_batches(batch_size=batch, columns=["text"])
    chunks = [counts.transform(part.column("text").to_pylist()) for part in parts]
    matrix = sparse.vstack(chunks, format="csr")
    if fit:
        tfidf.fit(matrix)
    return tfidf.transform(matrix, copy=False)


def main() -> None:
    data = Path("data/processed")
    paths = {name: data / f"{name}.parquet" for name in ("train", "validation", "test")}
    labels = {name: pd.read_parquet(path, columns=["product"])["product"] for name, path in paths.items()}
    classes = sorted(labels["train"].unique())
    index = {name: number for number, name in enumerate(classes)}
    truth = {name: column.map(index).to_numpy() for name, column in labels.items()}

    counts = np.bincount(truth["train"], minlength=len(classes))
    constant = {k: np.tile(np.log(counts / counts.sum()), (len(v), 1)) for k, v in truth.items()}
    result, predicted = report.score(classes, constant["validation"], truth["validation"],
                                     constant["test"], truth["test"])
    report.record("majority", result, {"kind": "most common class"}, predicted)

    vectoriser = make_features()
    features = {name: features_in_batches(vectoriser, paths[name], fit=name == "train") for name in paths}

    best = None
    for alpha in (1e-5, 1e-6):
        for weight in (None, "balanced"):
            started = time.time()
            model = SGDClassifier(loss="log_loss", alpha=alpha, class_weight=weight,
                                  max_iter=20, random_state=0)
            model.fit(features["train"], truth["train"])
            found = evaluate.macro_f1(truth["validation"], model.predict(features["validation"]))
            print(f"alpha={alpha} weight={weight} validation macro-F1={found:.4f} "
                  f"({time.time() - started:.0f}s)", flush=True)
            if best is None or found > best[0]:
                best = (found, model, {"alpha": alpha, "class_weight": str(weight)})

    _, model, parameters = best
    result, predicted = report.score(
        classes, model.decision_function(features["validation"]), truth["validation"],
        model.decision_function(features["test"]), truth["test"])
    facts = {**parameters, "solver": "sgd", "hashed_features": features["train"].shape[1]}
    report.record("tfidf_logistic", result, facts,
                  predicted)

    # Serving bundle: the same vectoriser and model, predicting product names.
    model.classes_ = np.array(classes)
    folder = Path("models/current")
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(Pipeline([("features", vectoriser), ("logistic", model)]), folder / "model.joblib")
    (folder / "serving.json").write_text(json.dumps({
        "version": "tfidf_logistic", "threshold": result["threshold"],
        "temperature": result["temperature"]}, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "f1_by_class"}, indent=2))


if __name__ == "__main__":
    main()
