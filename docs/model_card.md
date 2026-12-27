# Model card: TF-IDF and logistic regression (chosen)

**Task:** pick one of 11 financial products for a complaint, or pass it to a person.

**Model:** words and word pairs hashed into 131,072 features with TF-IDF weighting, then logistic
regression (one-against-rest) trained by stochastic gradient descent, `alpha=1e-5`, balanced class
weights. Probabilities are temperature-scaled on validation. Below a confidence of 0.906 the
complaint goes to a person.

**Selection:** highest validation macro-F1 among the baselines and a PyTorch bag-of-words network.
Regularisation and class weighting were chosen from four combinations on validation.

**Test results (June to 11 August 2026):** macro-F1 0.748, accuracy 0.820, expected calibration error
0.038. 52% of complaints are routed without a person, 94.6% of them correctly. Per-product scores are
in [metrics.json](metrics.json).

**Intended use:** a portfolio demonstration of a routing service with a human fallback.

**Not for:** decisions about a person, complaints outside US consumer finance, or other languages.

**Weak spots**

- Prepaid card and debt or credit management (F1 about 0.5): few examples.
- About one routed complaint in 19 goes to the wrong product, so a way to re-route is still needed.
- Trained on a few months. Retrain and re-run the gate as the mix of complaints changes.

**Loading:** the model file is a Python pickle. Load only a file you built yourself.
