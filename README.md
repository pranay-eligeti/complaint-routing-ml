# Complaint routing

Send a consumer complaint to the right product team, or to a person when the model is not sure.
Built on public complaint narratives from the US Consumer Financial Protection Bureau (CFPB).

```
CFPB archives -> checksum -> clean and deduplicate -> split by date -> train -> compare -> gate -> API
```

## Results

Trained on January to April 2026, chosen on May, tested on June to 11 August (24,172 complaints,
11 products). Macro-F1 weights every product equally; the interval is a 95% bootstrap.

| Model | Validation macro-F1 | Test macro-F1 | Test accuracy | Routed without a person | Accuracy of those |
|---|---|---|---|---|---|
| Always the commonest product | 0.039 | 0.036 (0.035-0.036) | 0.243 | 0% | - |
| PyTorch bag-of-words network | 0.700 | 0.712 (0.703-0.721) | 0.793 | 47% | 94.5% |
| **TF-IDF and logistic regression** (chosen) | **0.743** | **0.748 (0.739-0.757)** | **0.820** | **52%** | **94.6%** |

- The threshold for routing without a person was set on validation to reach 95% accuracy. On the later
  test months it reached 94.6%.
- The difference between the two trained models is not chance (McNemar p = 2e-37).
- 1.4% of test complaints are nearly identical to a training one. Without them the chosen model
  scores 0.740.
- Rare products are weak: prepaid card F1 0.49, debt or credit management 0.50. Mortgage is 0.93.

**A fine-tuned transformer has not been trained.** DistilBERT and the smaller MiniLM both stopped
with out-of-memory errors: the laptop had under 4 GB of free system memory at the time. The code is
here and tested on a tiny model. No transformer result is claimed.

## Run it

```
pip install -e ".[deep,dev]"                 # install PyTorch for your machine first
python -m complaints.data --out data/raw     # about 146 MB, checked against data/manifest.json
python -m complaints.prepare --raw data/raw --out data/processed
python -m complaints.eda
python -m complaints.baseline                # about a minute
python -m complaints.neural bag
python -m complaints.neural distilbert       # needs a GPU and several GB of free memory
python -m complaints.compare
python -m complaints.gate                    # fails if the chosen model is below gate.json
uvicorn --factory complaints.serve:app_from_env --port 8000
pytest
```

`POST /route` with `{"text": "..."}` returns the product, a confidence, `route` or `review`, and the
model version. Blank or very long text is refused. To serve a trained transformer, set
`MODEL_DIR=models/distilbert`.

On the author's laptop the service answered in about 20 ms after the first request.

## How it avoids fooling itself

- Split by date, so the test is always later than the training data.
- Texts that differ only in numbers, case or redacted spans are removed before splitting.
- Model, temperature and threshold are chosen on validation. The test set only reports.
- Every run is recorded in MLflow (`sqlite:///mlflow.db`) and in [docs/metrics.json](docs/metrics.json).

## Limits

- The limits in `gate.json` were set just below the first results, so they catch regressions. They
  are not a business requirement.
- The data is US consumer finance, in English, over about seven months.
- The Docker image has not been built. CI tests the code on tiny made-up inputs; it does not train the models.

More: [data card](docs/data_card.md), [model card](docs/model_card.md),
[exploratory analysis](docs/eda.md).
