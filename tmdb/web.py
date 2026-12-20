"""TMDB Movie Intelligence — local Flask application and JSON API."""
import argparse
import os
import logging
from collections import Counter
from threading import RLock
from functools import lru_cache
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file
from waitress import serve

from tmdb.config import ROOT, DATA, GENRES
from tmdb.dataset import load_movies
from tmdb.predictor import load_pipeline, predict_movie_genres
from tmdb.recommender import MovieRecommender
from tmdb.preprocessing import require_resources

app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
app.config.update(MAX_CONTENT_LENGTH=32_768, SEND_FILE_MAX_AGE_DEFAULT=0)
nlp_lock = RLock()


@app.after_request
def local_assets(response):
    # The local dashboard is small. Avoid stale JS or CSS after project updates.
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@lru_cache(maxsize=1)
def catalog():
    return load_movies(preprocess=False)


@lru_cache(maxsize=1)
def pipeline():
    return load_pipeline()


@lru_cache(maxsize=1)
def recommender():
    return MovieRecommender()


def records(df):
    """Serialize dates, NA and native numeric types consistently."""
    import json
    return json.loads(df.to_json(orient="records"))


def error(message, status=400):
    return jsonify({"error": message}), status


def payload():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Request must contain a JSON object.")
    return data


def get_text(data, name, maximum=6000):
    value = data.get(name, "")
    if not isinstance(value, str) or len(value) > maximum:
        raise ValueError(f"{name.capitalize()} must be text of at most {maximum:,} characters.")
    return value


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/ping")
def ping():
    """Lightweight liveness endpoint, independent of models and data loading."""
    return jsonify({"status": "ok", "pid": os.getpid()})


@app.get("/api/health")
def health():
    try:
        require_resources()
        bundle = pipeline()
        return jsonify({"status": "ready", "features": bundle["model"].n_features_in_, "genres": len(GENRES)})
    except (RuntimeError, ValueError, OSError, KeyError) as exc:
        return error(str(exc), 503)


@app.get("/api/dashboard")
def dashboard():
    movies = catalog()
    counts = Counter(g.strip() for text in movies.genre for g in text.split(",") if g.strip())
    years = movies.release_year.dropna().astype(int)
    decade_counts = years.floordiv(10).mul(10).value_counts().sort_index()
    summary = pd.read_csv(DATA / "saved_model_metrics.csv").iloc[0].to_dict()
    top = movies.sort_values("vote_count", ascending=False).head(6)
    return jsonify({
        "movie_count": int(len(movies)), "labeled_count": int(movies.genre.ne("").sum()), "genre_count": len(GENRES),
        "feature_count": 10000, "test_count": int(pd.read_csv(DATA / "test_predictions.csv", usecols=["movie_id"]).shape[0]),
        "metrics": summary,
        "genres": [{"genre": g, "count": int(n)} for g, n in counts.most_common()],
        "decades": [{"decade": f"{int(x)}s", "count": int(y)} for x, y in decade_counts.items()],
        "popular": records(top[["id", "name", "release_year", "genre", "vote_average", "vote_count"]]),
    })


@app.get("/api/search")
def search():
    q = request.args.get("q", "").strip()[:160]
    genre = request.args.get("genre", "").strip().lower()
    movies = catalog()
    matching = movies
    if q:
        matching = matching[matching.name.str.contains(q, case=False, regex=False, na=False)]
    if genre:
        if genre not in GENRES:
            return error("Unknown genre.")
        matching = matching[matching.genre.str.split(", ").map(lambda labels: genre in labels)]
    matching = matching.sort_values("vote_count", ascending=False).head(30)
    return jsonify(records(matching[["id", "name", "release_year", "genre", "vote_average", "vote_count", "description"]]))


@app.post("/api/predict")
def predict():
    try:
        data = payload()
        description = get_text(data, "description")
        keywords = get_text(data, "keywords", 1500)
        with nlp_lock:
            result = predict_movie_genres(description, keywords, pipeline())
        return jsonify({"results": records(result)})
    except (ValueError, RuntimeError, LookupError, OSError) as exc:
        return error(str(exc))


@app.post("/api/recommend")
def recommend():
    try:
        data = payload()
        movie_id = data.get("movie_id")
        top_n = data.get("top_n", 10)
        weight = data.get("similarity_weight", .8)
        if type(movie_id) is not int:
            raise ValueError("Select a movie from the catalog.")
        if type(top_n) is not int or not 1 <= top_n <= 30:
            raise ValueError("Choose between 1 and 30 results.")
        if type(weight) not in (int, float) or not 0 <= weight <= 1:
            raise ValueError("Similarity weight must be between zero and one.")
        movies = catalog()
        match = movies[movies.id == movie_id]
        if match.empty:
            raise ValueError("Movie not found.")
        selected = match.iloc[0]
        with nlp_lock:
            result = recommender().recommend(selected["name"], movie_id=movie_id, top_n=top_n, similarity_weight=weight)
        result = result.merge(movies[["id", "description"]], on="id", how="left")
        return jsonify({"selected": records(match[["id", "name", "release_year", "genre", "vote_average", "description"]])[0],
                        "results": records(result)})
    except (ValueError, RuntimeError, LookupError, OSError) as exc:
        return error(str(exc))


@app.get("/api/evaluation")
def evaluation():
    report = pd.read_csv(DATA / "genre_classification_report.csv")
    errors = pd.read_csv(DATA / "genre_error_analysis.csv")
    metrics = pd.read_csv(DATA / "saved_model_metrics.csv")
    comparison = pd.read_csv(DATA / "historical" / "final_model_comparison.csv")
    return jsonify({"metrics": records(metrics)[0], "report": records(report),
                    "errors": records(errors), "comparison": records(comparison)})


REPORT_FILES = {
    "genre-report": DATA / "genre_classification_report.csv",
    "metrics": DATA / "saved_model_metrics.csv",
    "errors": DATA / "genre_error_analysis.csv",
    "comparison": DATA / "historical" / "final_model_comparison.csv",
    "predictions": DATA / "test_predictions.csv",
}

@app.get("/download/<name>")
def download(name):
    path = REPORT_FILES.get(name)
    if path is None or not path.is_file():
        return error("Report not found.", 404)
    return send_file(path, as_attachment=True, download_name=path.name)


@app.errorhandler(413)
def too_large(_):
    return error("Request is too large.", 413)


def main():
    parser = argparse.ArgumentParser(description="Start TMDB Movie Intelligence on the local computer.")
    parser.add_argument("--port", type=int, default=8502)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    print(f"Server process {os.getpid()} starting on http://127.0.0.1:{args.port}", flush=True)
    serve(app, host="127.0.0.1", port=args.port, threads=4)
    print("Server loop ended.", flush=True)


if __name__ == "__main__":
    main()
