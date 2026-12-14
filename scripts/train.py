"""
Train and evaluate lane-lens.

Model: TF-IDF (word unigrams + bigrams) on the job title plus company and
location as extra text, then a LogisticRegression classifier.
This is deliberately a simple, beginner-explainable model: it runs on CPU
in seconds and every step can be explained in plain English.

Evaluation: stratified 80/20 train/test split (random_state=42, so the
numbers are reproducible). Metrics are printed from the actual run —
nothing here is invented.

Usage:
    python scripts/train.py            # train, evaluate, save model
"""

import pandas as pd
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_PATH = ROOT / "data" / "job_lanes.csv"
MODEL_PATH = ROOT / "model.joblib"

LANES = ["Marketing", "Software-IT", "Support-IT", "Other"]


def make_text(df: pd.DataFrame) -> pd.Series:
    """Combine title + company + location into one text field per posting.

    The title carries most of the signal; company and location are extra
    context (e.g. a company name that appears mostly in marketing roles).
    """
    return (
        df["title"].fillna("") + " | "
        + df["company"].fillna("") + " | "
        + df["location"].fillna("")
    )


def build_model() -> Pipeline:
    """TF-IDF -> Logistic Regression pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),      # single words and word pairs
            min_df=2,                # ignore words seen only once
            sublinear_tf=True,       # dampen very frequent words
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",  # Support-IT is much smaller; don't ignore it
        )),
    ])


def main():
    df = pd.read_csv(DATA_PATH)
    print(f"Rows: {len(df)}")
    print("Lane counts:")
    print(df["lane"].value_counts().to_string())

    X = make_text(df)
    y = df["lane"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)} rows, Test: {len(X_test)} rows (stratified 80/20)")

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy on held-out test set: {acc:.4f}")

    print("\nPer-class precision / recall / F1:")
    print(classification_report(y_test, y_pred, labels=LANES, digits=3))

    print("Confusion matrix (rows = true lane, columns = predicted lane):")
    print(f"Labels order: {LANES}")
    print(confusion_matrix(y_test, y_pred, labels=LANES))

    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
