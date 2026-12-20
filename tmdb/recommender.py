"""Content-based similarity with weighted features and Bayesian rating."""
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .dataset import load_movies


class MovieRecommender:
    def __init__(self, movies=None):
        self.movies = (load_movies() if movies is None else movies.copy()).reset_index(drop=True)
        matrices = []
        for field, kwargs, weight in [
            ("genre", {}, 2.0), ("keywords", {"ngram_range": (1, 2)}, 2.0),
            ("lemmatized_text", {"ngram_range": (1, 2), "max_features": 5000}, 1.0),
        ]:
            matrices.append(TfidfVectorizer(**kwargs).fit_transform(self.movies[field].fillna("")) * weight)
        self.matrix = hstack(matrices).tocsr()
        votes = pd.to_numeric(self.movies.vote_count, errors="coerce").fillna(0).clip(lower=0)
        rating = pd.to_numeric(self.movies.vote_average, errors="coerce").fillna(0).clip(0, 10)
        mean, m = float(rating.mean()), max(float(votes.quantile(.7)), 1.)
        self.movies["bayesian_rating"] = (votes * rating + m * mean) / (votes + m)

    def recommend(self, title, year=None, top_n=10, similarity_weight=.8, movie_id=None):
        if not isinstance(top_n, int) or not 1 <= top_n <= 100:
            raise ValueError("top_n must be an integer from 1 to 100.")
        if not 0 <= similarity_weight <= 1:
            raise ValueError("similarity_weight must be between 0 and 1.")
        matches = self.movies[self.movies.name.str.casefold() == title.strip().casefold()]
        if year is not None:
            matches = matches[matches.release_year == year]
        if movie_id is not None:
            matches = matches[matches.id == movie_id]
        if matches.empty:
            raise ValueError("Movie not found. Check the title and year.")
        if len(matches) != 1:
            raise ValueError("Ambiguous movie title. Choose a release year or movie ID: " +
                             ", ".join(f"{r.name} ({r.release_year}) ID={r.id}" for r in matches.itertuples()))
        idx = matches.index[0]
        similarity = cosine_similarity(self.matrix[idx], self.matrix).ravel()
        final = similarity_weight * similarity + (1 - similarity_weight) * self.movies.bayesian_rating.to_numpy() / 10
        order = np.argsort(-final, kind="stable")
        order = order[order != idx][:top_n]
        result = self.movies.iloc[order][["id", "name", "release_year", "genre", "vote_average", "vote_count", "bayesian_rating"]].copy()
        result["similarity_score"] = similarity[order]
        result["final_score"] = final[order]
        return result.reset_index(drop=True)
