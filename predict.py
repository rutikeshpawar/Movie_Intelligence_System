import argparse
from tmdb.predictor import predict_movie_genres

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Predict TMDB genres from a movie overview and optional keywords.")
    p.add_argument("description")
    p.add_argument("--keywords", default="")
    a = p.parse_args()
    try:
        result = predict_movie_genres(a.description, a.keywords)
        print(result.round(4).to_string(index=False))
        selected = result.loc[result.Predicted, "Genre"].tolist()
        print("\nPredicted genres:", ", ".join(selected) if selected else "None meet their thresholds.")
    except (ValueError, RuntimeError) as exc:
        p.exit(2, f"Error: {exc}\n")
