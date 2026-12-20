import argparse
from tmdb.recommender import MovieRecommender

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Recommend similar movies from the TMDB 5000 dataset.")
    p.add_argument("title")
    p.add_argument("--year", type=int)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--movie-id", type=int)
    a = p.parse_args()
    try:
        print(MovieRecommender().recommend(a.title, a.year, a.top_n, movie_id=a.movie_id).round(4).to_string(index=False))
    except (ValueError, RuntimeError) as exc:
        p.exit(2, f"Error: {exc}\n")
