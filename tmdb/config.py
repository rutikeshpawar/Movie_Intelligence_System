from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MOVIES_CSV = ROOT / "tmdb_5000_movies.csv"
PIPELINE_PATH = ROOT / "movie_genre_complete_pipeline.pkl"
MODEL_PATH = ROOT / "movie_genre_final_model.pkl"
SEED = 42
# Ordered MultiLabelBinarizer output classes.
GENRES = (
    "action", "adventure", "animation", "comedy", "crime", "documentary",
    "drama", "family", "fantasy", "foreign", "history", "horror", "music",
    "mystery", "romance", "science fiction", "thriller", "tv movie", "war", "western",
)
PREPROCESSING_VERSION = "keywords+pos-lemma-v1"
