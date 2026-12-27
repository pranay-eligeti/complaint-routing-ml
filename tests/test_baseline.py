import pickle
import runpy

import numpy as np
import pandas as pd

from complaints import baseline
from complaints.baseline import features_in_batches, make_features


def test_redaction_marks_do_not_become_features():
    matrix = make_features(size=2**10).fit_transform(["card XXXX charged twice", "card charged twice"])

    assert (matrix[0] != matrix[1]).nnz == 0


def test_features_need_no_vocabulary_and_stay_small():
    features = make_features(size=2**10)
    features.fit(["loan payment late"])
    unseen = features.transform(["entirely different words here"])

    assert unseen.shape == (1, 2**10)
    assert unseen.nnz > 0
    assert unseen.dtype == np.float32


def test_features_built_in_batches_match_building_them_at_once(tmp_path):
    texts = [f"complaint number {n} about a {'loan' if n % 2 else 'card'}" for n in range(7)]
    pd.DataFrame({"text": texts}).to_parquet(tmp_path / "part.parquet")

    matrix = features_in_batches(make_features(size=2**10), tmp_path / "part.parquet", fit=True, batch=3)

    assert np.allclose(matrix.toarray(), make_features(size=2**10).fit_transform(texts).toarray())


def test_a_model_trained_by_running_the_file_can_be_loaded_elsewhere():
    # `python -m complaints.baseline` runs the file as __main__. Anything saved from it that points
    # back at that name cannot be loaded by the service.
    script = runpy.run_path(baseline.__file__, run_name="run_as_a_script")

    saved = pickle.dumps(script["make_features"]())

    assert pickle.loads(saved).named_steps["counts"].preprocessor("Card XXXX") == "card  "
