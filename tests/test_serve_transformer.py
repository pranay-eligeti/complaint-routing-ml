"""The service with a transformer bundle, using a tiny untrained model so nothing is downloaded."""

import json

import pytest
from fastapi.testclient import TestClient

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from complaints import serve  # noqa: E402


@pytest.fixture
def bundle(tmp_path):
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "mortgage", "card", "payment"]
    (tmp_path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    transformers.DistilBertTokenizerFast(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    torch.manual_seed(0)
    config = transformers.DistilBertConfig(
        vocab_size=len(words), dim=16, hidden_dim=32, n_layers=1, n_heads=2,
        id2label={0: "Credit card", 1: "Mortgage"}, label2id={"Credit card": 0, "Mortgage": 1})
    transformers.DistilBertForSequenceClassification(config).save_pretrained(tmp_path)
    (tmp_path / "serving.json").write_text(json.dumps(
        {"kind": "transformer", "threshold": 0.99, "temperature": 1.0, "version": "tiny"}))
    return tmp_path


def test_a_transformer_bundle_answers_with_product_names(bundle):
    reply = TestClient(serve.create_app(bundle)).post("/route", json={"text": "mortgage payment"}).json()

    assert reply["product"] in {"Credit card", "Mortgage"}
    assert reply["decision"] == "review"  # an untrained model is never that sure
    assert 0.0 < reply["confidence"] < 0.99
