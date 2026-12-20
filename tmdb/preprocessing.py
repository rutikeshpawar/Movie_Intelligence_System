"""Reproduce the final training text: normalized keywords + POS-lemmatized overview."""
import json
import re
from functools import lru_cache

import emoji
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from .config import ROOT

LOCAL_NLTK = ROOT / ".nltk_data"
nltk.data.path.insert(0, str(LOCAL_NLTK))
RESOURCES = {
    "stopwords": "corpora/stopwords",
    "punkt_tab": "tokenizers/punkt_tab/english/",
    "wordnet": "corpora/wordnet",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng/",
}
CHAT_WORDS = {
    "u": "you", "ur": "your", "gr8": "great", "btw": "by the way",
    "lol": "laughing out loud", "omg": "oh my god", "pls": "please",
    "thx": "thanks", "gonna": "going to", "wanna": "want to",
}


def missing_resources():
    missing = []
    for name, path in RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            if name == "wordnet":
                try:
                    nltk.data.find("corpora/wordnet.zip")
                    continue
                except LookupError:
                    pass
            missing.append(name)
    return missing


def setup_resources():
    """Explicit download command (not executed on module import or prediction)."""
    LOCAL_NLTK.mkdir(exist_ok=True)
    for name in missing_resources():
        if not nltk.download(name, download_dir=str(LOCAL_NLTK), quiet=False, raise_on_error=True):
            raise RuntimeError(f"Unable to download NLTK resource: {name}")
    require_resources()


def require_resources():
    missing = missing_resources()
    if missing:
        raise RuntimeError("Missing NLTK data: " + ", ".join(missing) +
                           ". Run: python -m tmdb.preprocessing")


@lru_cache(maxsize=1)
def _nlp():
    require_resources()
    return set(stopwords.words("english")) - {"not", "no", "nor", "never"}, WordNetLemmatizer()


def as_text(value):
    if value is None or (not isinstance(value, (str, list, dict, tuple)) and pd.isna(value)):
        return ""
    return str(value)


def extract_names(value):
    """TMDB JSON array -> exactly the comma-separated names used in training."""
    try:
        items = json.loads(value) if isinstance(value, str) else value
    except (ValueError, TypeError):
        return ""
    if not isinstance(items, list):
        return ""
    return ", ".join(str(item["name"]) for item in items
                     if isinstance(item, dict) and item.get("name") is not None)


def normalize_keywords(value):
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value)
    return as_text(value).lower().strip()


def preprocess_movie_text(text):
    # Keep inference preprocessing consistent with the training text.
    stop_words, lemmatizer = _nlp()
    text = as_text(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = emoji.replace_emoji(text, replace="")
    text = re.sub(r"[^\w\s]", " ", text)
    words = [CHAT_WORDS.get(word, word) for word in text.split()]
    tokens = [word for word in word_tokenize(" ".join(words)) if word not in stop_words]
    tags = nltk.pos_tag(tokens)
    lemmas = [lemmatizer.lemmatize(word, {"J": "a", "V": "v", "N": "n", "R": "r"}.get(tag[:1], "n"))
              for word, tag in tags]
    return {"cleaned_text": " ".join(tokens), "tokens": tokens, "pos_tags": tags,
            "lemmatized_text": " ".join(lemmas), "lemmatized_tokens": lemmas}


def combine_text(description, keywords=""):
    lemma = preprocess_movie_text(description)["lemmatized_text"].lower().strip()
    return normalize_keywords(keywords) + " " + lemma


if __name__ == "__main__":
    setup_resources()
    print("NLTK resources are ready.")
