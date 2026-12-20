"""Genre inference using a persisted model and fitted vectorizer."""
import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import GENRES, PIPELINE_PATH, PREPROCESSING_VERSION
from .preprocessing import as_text, combine_text, normalize_keywords


def load_pipeline(path=PIPELINE_PATH):
    # Joblib is safe only for the trusted project artifacts supplied with this ZIP.
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError(f"Model requires scikit-learn 1.7.2; installed {sklearn.__version__}. "
                           "Install requirements.txt in a fresh Python 3.12 environment.")
    bundle = joblib.load(path)
    validate_bundle(bundle)
    return bundle


def validate_bundle(bundle):
    if tuple(bundle["genre_names"]) != GENRES:
        raise ValueError("Invalid genre column order.")
    if bundle.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise ValueError("Unsupported or missing preprocessing version.")
    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
    thresholds = np.asarray(bundle["thresholds"])
    if thresholds.shape != (len(GENRES),) or not np.all(np.isfinite(thresholds)) or np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("Invalid genre thresholds.")
    if len(model.estimators_) != len(GENRES) or model.n_features_in_ != len(vectorizer.vocabulary_):
        raise ValueError("Model/vectorizer dimensions do not match.")
    if not np.array_equal(model.classes_, np.arange(len(GENRES))):
        raise ValueError("Unexpected model output indices.")


def predict_prepared(texts, bundle):
    X = bundle["vectorizer"].transform(texts)
    probs = bundle["model"].predict_proba(X)
    if probs.shape != (len(texts), len(GENRES)) or not np.isfinite(probs).all():
        raise ValueError("Unexpected probability matrix.")
    return probs, (probs >= bundle["thresholds"]).astype(int)


def predict_movie_genres(description, keywords="", bundle=None):
    """Return all 20 scores and decisions; no forced prediction below threshold."""
    if not as_text(description).strip() and not normalize_keywords(keywords):
        raise ValueError("Enter a movie description or keywords.")
    bundle = load_pipeline() if bundle is None else bundle
    prepared = combine_text(description, keywords)
    if not prepared.strip():
        raise ValueError("No usable text remains after preprocessing.")
    if bundle["vectorizer"].transform([prepared]).nnz == 0:
        raise ValueError("No input terms match the model vocabulary. Try a more descriptive plot or keywords.")
    probs, decisions = predict_prepared([prepared], bundle)
    return pd.DataFrame({"Genre": GENRES, "Probability": probs[0],
                         "Threshold": bundle["thresholds"], "Predicted": decisions[0].astype(bool)}
                        ).sort_values("Probability", ascending=False, kind="stable").reset_index(drop=True)
