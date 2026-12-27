"""Describe the data before modelling it, with tests for the differences that matter.

    python -m complaints.eda     writes docs/eda.md (totals and terms only, no complaint text)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.feature_extraction.text import CountVectorizer

from complaints import evaluate, report
from complaints.baseline import clean


def cramers_v(table: np.ndarray) -> float:
    chi2 = chi2_contingency(table)[0]
    return float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def distinctive_terms(texts: pd.Series, labels: pd.Series, top: int = 8) -> dict[str, list[str]]:
    """Words far more frequent in one product than in the rest (log-odds with a prior, z-scored)."""
    vectoriser = CountVectorizer(preprocessor=clean, stop_words="english", min_df=50,
                                 token_pattern=r"(?u)\b[a-z][a-z]+\b")
    counts = vectoriser.fit_transform(texts)
    words = vectoriser.get_feature_names_out()
    total = np.asarray(counts.sum(axis=0)).ravel()
    prior = 1000 * total / total.sum()
    found = {}
    for label in sorted(labels.unique()):
        inside = np.asarray(counts[(labels == label).to_numpy()].sum(axis=0)).ravel()
        outside = total - inside
        odds_in = np.log((inside + prior) / (inside.sum() + prior.sum() - inside - prior))
        odds_out = np.log((outside + prior) / (outside.sum() + prior.sum() - outside - prior))
        z = (odds_in - odds_out) / np.sqrt(1 / (inside + prior) + 1 / (outside + prior))
        found[label] = [str(w) for w in words[np.argsort(-z)[:top]]]
    return found


def markdown(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]


def main() -> None:
    splits = report.load_splits()
    train, test = splits["train"], splits["test"]
    classes = train["product"].value_counts().index.tolist()
    shares = {name: part["product"].value_counts(normalize=True) for name, part in splits.items()}
    mix = np.array([[(part["product"] == c).sum() for c in classes] for part in (train, test)])
    lengths = train["text"].str.split().str.len()
    groups = [lengths[train["product"] == c] for c in classes]
    h = kruskal(*groups)
    epsilon = (h.statistic - len(classes) + 1) / (len(train) - len(classes))
    terms = distinctive_terms(train["text"], train["product"])

    lines = ["# Exploratory analysis", "",
             "CFPB consumer complaint narratives received January to 11 August 2026, after removing repeated",
             "texts. Figures are computed on the training set unless the table says otherwise.", "",
             "## Class balance by split", ""]
    lines += markdown(
        ["Product", "Train rows", "Train", "Validation", "Test"],
        [[c, int((train["product"] == c).sum()), *(f"{shares[s].get(c, 0):.1%}" for s in splits)]
         for c in classes])
    lines += ["", f"Commonest class: {shares['train'].iloc[0]:.1%}; rarest: {shares['train'].iloc[-1]:.1%}. "
              "Scores are therefore reported as macro-F1, which weights every product equally.", "",
              "## Does the mix change over time?", "",
              f"Chi-square test of product mix, train against test: p = {chi2_contingency(mix)[1]:.2g}, "
              f"Cramér's V = {cramers_v(mix):.3f}; population stability index "
              f"{evaluate.psi(train['product'], test['product']):.3f}.",
              "At this size almost any difference is 'significant', so read the effect size.",
              "", "## Length in words by product (training set)", ""]
    lines += markdown(
        ["Product", "Median", "25th percentile", "75th percentile"],
        [[c, int(g.median()), int(g.quantile(0.25)), int(g.quantile(0.75))]
         for c, g in zip(classes, groups, strict=True)])
    p_value = "< 1e-300" if h.pvalue == 0 else f"= {h.pvalue:.2g}"
    lines += ["", f"Kruskal-Wallis H = {h.statistic:,.0f}, p {p_value}, epsilon squared = "
              f"{epsilon:.3f}.",
              f"Longer than 256 words: {(lengths > 256).mean():.1%} of complaints, which matters for a "
              "model that reads a fixed number of tokens.", "",
              "## Words that set each product apart", ""]
    lines += markdown(["Product", "Terms"], [[c, ", ".join(terms[c])] for c in classes])
    Path("docs").mkdir(exist_ok=True)
    Path("docs/eda.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
