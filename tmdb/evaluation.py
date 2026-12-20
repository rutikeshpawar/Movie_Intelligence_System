from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, hamming_loss, accuracy_score, precision_score, recall_score, f1_score

from .config import GENRES
from .dataset import load_movies, original_split
from .predictor import load_pipeline, predict_prepared


def metrics(y, pred):
    return {"Hamming Loss": hamming_loss(y, pred), "Subset Accuracy": accuracy_score(y, pred),
            "Micro Precision": precision_score(y, pred, average="micro", zero_division=0),
            "Micro Recall": recall_score(y, pred, average="micro", zero_division=0),
            "Micro F1": f1_score(y, pred, average="micro", zero_division=0),
            "Macro F1": f1_score(y, pred, average="macro", zero_division=0)}


def reports(y, pred):
    report = pd.DataFrame(classification_report(y, pred, target_names=GENRES,
                                               output_dict=True, zero_division=0)).T
    report = report.loc[list(GENRES)].rename_axis("Genre")
    report["support"] = report.support.astype(int)
    tp = np.sum((y == 1) & (pred == 1), axis=0)
    fp = np.sum((y == 0) & (pred == 1), axis=0)
    fn = np.sum((y == 1) & (pred == 0), axis=0)
    errors = pd.DataFrame({"Genre": GENRES, "True Positives": tp, "False Positives": fp,
                           "False Negatives": fn, "Total Errors": fp + fn})
    return report, errors.sort_values("Total Errors", ascending=False, kind="stable")


def evaluate_saved(movies=None, bundle=None, out=None):
    movies = load_movies() if movies is None else movies
    bundle = load_pipeline() if bundle is None else bundle
    train, test, y_train, y_test = original_split(movies)
    probs, predictions = predict_prepared(test.combined_text.tolist(), bundle)
    report, errors = reports(y_test, predictions)
    summary = pd.DataFrame([{"Model": "Genre-specific Model", **metrics(y_test, predictions)}])
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out/"saved_model_metrics.csv", index=False)
        report.to_csv(out/"genre_classification_report.csv")
        errors.to_csv(out/"genre_error_analysis.csv", index=False)
        pd.DataFrame({"Genre": GENRES, "Threshold": bundle["thresholds"]}).to_csv(out/"genre_thresholds.csv", index=False)
        pd.DataFrame({"movie_id": test.id, **{f"actual_{g}": y_test[:,i] for i,g in enumerate(GENRES)},
                      **{f"prob_{g}": probs[:,i] for i,g in enumerate(GENRES)},
                      **{f"pred_{g}": predictions[:,i] for i,g in enumerate(GENRES)}}).to_csv(out/"test_predictions.csv", index=False)
    return summary, report, errors


if __name__ == "__main__":
    from .config import DATA
    summary, report, errors = evaluate_saved(out=DATA)
    print(summary.to_string(index=False))
    print(report.to_string())
