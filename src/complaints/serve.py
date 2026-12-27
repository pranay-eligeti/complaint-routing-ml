"""HTTP service: route a complaint, or send it to a person when the model is not sure.

    uvicorn --factory complaints.serve:app_from_env --port 8000
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator


class Complaint(BaseModel):
    text: str = Field(max_length=20_000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text is empty")
        return value


class Routing(BaseModel):
    product: str
    confidence: float
    decision: str
    model_version: str


class TransformerModel:
    """A fine-tuned transformer behind the same two names the scikit-learn pipeline offers."""

    def __init__(self, folder: Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from complaints.baseline import clean
        from complaints.neural import MAX_TOKENS

        self._torch, self._clean, self._length = torch, clean, MAX_TOKENS
        self._tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True)
        self._model.eval()
        labels = self._model.config.id2label
        self.classes_ = [labels[number] for number in range(len(labels))]

    def decision_function(self, texts: list[str]):
        tokens = self._tokenizer([self._clean(t) for t in texts], truncation=True,
                                 max_length=self._length, padding=True, return_tensors="pt")
        with self._torch.no_grad():
            return self._model(input_ids=tokens["input_ids"],
                               attention_mask=tokens["attention_mask"]).logits.numpy()


def create_app(model_dir: Path) -> FastAPI:
    settings = json.loads((model_dir / "serving.json").read_text(encoding="utf-8"))
    if settings.get("kind") == "transformer":
        model = TransformerModel(model_dir)
    else:
        model = joblib.load(model_dir / "model.joblib")  # load only a model you built yourself
    temperature = settings.get("temperature")
    app = FastAPI(title="Complaint routing")

    def probabilities(text: str):
        if temperature is None:
            return model.predict_proba([text])[0]
        from complaints.evaluate import softmax

        return softmax(model.decision_function([text]) / temperature)[0]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_version": settings["version"]}

    @app.post("/route", response_model=Routing)
    def route(complaint: Complaint) -> Routing:
        scores = probabilities(complaint.text)
        best = int(scores.argmax())
        confidence = float(scores[best])
        return Routing(product=str(model.classes_[best]), confidence=round(confidence, 4),
                       decision="route" if confidence >= settings["threshold"] else "review",
                       model_version=settings["version"])

    return app


def app_from_env() -> FastAPI:
    return create_app(Path(os.environ.get("MODEL_DIR", "models/current")))
