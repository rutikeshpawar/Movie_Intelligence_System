"""Optional clean experiment: no validation/test samples in fit or threshold tuning.

The shipped artifact is not overwritten. New run artifacts go to runs/<name>.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_recall_curve

from .config import GENRES, PREPROCESSING_VERSION, ROOT, SEED
from .dataset import load_movies, original_split
from .evaluation import metrics, reports


def tune_thresholds(y, scores):
    """Maximize classwise F1 on validation; disable absent-positive labels."""
    thresholds = []
    for i in range(y.shape[1]):
        if y[:, i].sum() == 0:
            thresholds.append(np.inf)
            continue
        p, r, t = precision_recall_curve(y[:, i], scores[:, i])
        f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
        thresholds.append(float(t[np.argmax(f1)]))
    return np.asarray(thresholds)


def run(out, include_dnn=False, epochs=30):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    movies = load_movies()
    train, test, y_train, y_test = original_split(movies)
    fit, val, y_fit, y_val = train_test_split(train, y_train, test_size=.2, random_state=SEED)
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=.95, sublinear_tf=True)
    X_fit = tfidf.fit_transform(fit.combined_text)
    X_val = tfidf.transform(val.combined_text)
    X_test = tfidf.transform(test.combined_text)
    assert set(fit.id).isdisjoint(val.id) and set(fit.id).isdisjoint(test.id) and set(val.id).isdisjoint(test.id)
    results = []
    candidates = [
        ("Genre-specific Logistic Regression", OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=SEED)), "predict_proba"),
        ("Linear SVM", OneVsRestClassifier(LinearSVC(max_iter=5000, random_state=SEED)), "decision_function"),
    ]
    for name, model, score_method in candidates:
        model.fit(X_fit, y_fit)
        score = getattr(model, score_method)
        threshold = tune_thresholds(y_val, score(X_val))
        # For probability models, finite nextafter(1, 2) would fail the runtime contract;
        # instead keep an explicit disabled mask in the experiment and do not deploy.
        pred = (score(X_test) >= threshold).astype(int)
        results.append({"Model": name, **metrics(y_test, pred)})
        slug = "logistic" if score_method == "predict_proba" else "svm"
        report, errors = reports(y_test, pred)
        report.to_csv(out/f"{slug}_report.csv")
        errors.to_csv(out/f"{slug}_errors.csv", index=False)
        pd.DataFrame({"Genre": GENRES, "Threshold": threshold}).to_csv(out/f"{slug}_thresholds.csv", index=False)
        # Always persist experiment artifacts separately, including disabled-label thresholds.
        joblib.dump({"model": model, "vectorizer": tfidf, "thresholds": threshold,
                     "genre_names": list(GENRES), "preprocessing_version": PREPROCESSING_VERSION,
                     "score_method": score_method}, out/f"{slug}_experiment.pkl", compress=3)
    if include_dnn:
        from .dnn import run_dnn
        results.extend(run_dnn(X_fit, X_val, X_test, y_fit, y_val, y_test, out, epochs))
    pd.DataFrame(results).sort_values("Micro F1", ascending=False).to_csv(out/"comparison.csv", index=False)
    (out/"split.json").write_text(json.dumps({"seed": SEED, "fit": fit.id.tolist(), "validation": val.id.tolist(),
                                               "test": test.id.tolist()}, indent=2), encoding="utf-8")
    return pd.DataFrame(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT/"runs"/"fresh_experiment")
    p.add_argument("--include-dnn", action="store_true")
    p.add_argument("--epochs", type=int, default=30)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")
    print(run(args.out, args.include_dnn, args.epochs).to_string(index=False))


if __name__ == "__main__":
    main()
