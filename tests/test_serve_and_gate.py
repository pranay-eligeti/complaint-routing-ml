import json

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from complaints import gate, serve


@pytest.fixture
def client(tmp_path):
    texts = ["mortgage escrow payment house loan"] * 20 + ["credit card interest charge statement"] * 20
    labels = ["Mortgage"] * 20 + ["Credit card"] * 20
    model = make_pipeline(TfidfVectorizer(), LogisticRegression(alpha=0.02)).fit(texts, labels)
    joblib.dump(model, tmp_path / "model.joblib")
    (tmp_path / "serving.json").write_text(json.dumps({"threshold": 0.8, "version": "test"}))
    return TestClient(serve.create_app(tmp_path))


def test_a_clear_complaint_is_routed(client):
    reply = client.post("/route", json={"text": "my mortgage escrow payment on the house"}).json()

    assert reply["product"] == "Mortgage" and reply["decision"] == "route"
    assert reply["confidence"] >= 0.8 and reply["model_version"] == "test"


def test_an_unclear_complaint_goes_to_a_person(client):
    reply = client.post("/route", json={"text": "something bad happened yesterday"}).json()

    assert reply["decision"] == "review" and reply["confidence"] < 0.8


@pytest.mark.parametrize("body", [{"text": ""}, {"text": "   "}, {"text": "x" * 20_001}, {}])
def test_empty_or_oversized_input_is_refused(client, body):
    assert client.post("/route", json=body).status_code == 422


def test_gate_passes_only_when_every_metric_meets_its_floor(tmp_path):
    limits = {"macro_f1_min": 0.7, "answered_accuracy_min": 0.9, "coverage_min": 0.5}
    good = {"macro_f1": 0.75, "answered_accuracy": 0.92, "coverage": 0.6}

    assert gate.failures(good, limits) == []
    assert gate.failures({**good, "macro_f1": 0.69}, limits) == ["macro_f1 0.690 is below 0.700"]
    assert len(gate.failures({}, limits)) == 3
