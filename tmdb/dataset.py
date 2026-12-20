from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import pandas as pd

from .config import MOVIES_CSV, GENRES, SEED
from .preprocessing import extract_names, normalize_keywords, preprocess_movie_text


def load_movies(path=MOVIES_CSV, preprocess=True):
    df = pd.read_csv(path)
    required = {"id", "title", "overview", "genres", "keywords", "release_date", "vote_average", "vote_count"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing movie columns: {sorted(required - set(df.columns))}")
    if df.id.duplicated().any():
        raise ValueError("Duplicate movie IDs: resolve before evaluation.")
    df = df.reset_index(drop=True).rename(columns={"title": "name", "overview": "description"}).copy()
    df = df.assign(
        description=df["description"].fillna(""),
        genre=df["genres"].map(extract_names).map(normalize_keywords),
        keywords=df["keywords"].map(extract_names).map(normalize_keywords),
        release_year=pd.to_datetime(df["release_date"], errors="coerce").dt.year.astype("Int64"),
    )
    if preprocess:
        df = df.assign(lemmatized_text=df["description"].map(
            lambda x: preprocess_movie_text(x)["lemmatized_text"].lower().strip()))
        df = df.assign(combined_text=df["keywords"] + " " + df["lemmatized_text"])
    return df


def classification_data(movies):
    genres = movies["genre"].map(lambda x: [g.strip() for g in x.split(",") if g.strip()])
    unknown = set(g for row in genres for g in row) - set(GENRES)
    if unknown:
        raise ValueError(f"Unexpected genre labels: {sorted(unknown)}")
    valid = genres.map(bool)
    df = movies.loc[valid].reset_index(drop=True)
    mlb = MultiLabelBinarizer(classes=GENRES)
    y = mlb.fit_transform(genres.loc[valid])
    return df, y


def original_split(movies):
    """Create the reproducible 80/20 split by row position, seed 42."""
    df, y = classification_data(movies)
    train, test = train_test_split(range(len(df)), test_size=0.2, random_state=SEED)
    return df.iloc[train].reset_index(drop=True), df.iloc[test].reset_index(drop=True), y[train], y[test]
