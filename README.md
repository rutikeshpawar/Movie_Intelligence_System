<div align="center">

# TMDB Movie Intelligence

**Explore films · Classify genres · Discover similar movies**

An end-to-end NLP and machine learning application that turns movie descriptions
and metadata into multilabel predictions, explainable recommendations, and
an interactive analytics dashboard.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20API-111827?style=flat-square&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-NLTK-0F766E?style=flat-square)
![GitHub last commit](https://img.shields.io/github/last-commit/rutikeshpawar/Movie_Intelligence_System?style=flat-square)

[Interface](#interface) · [Features](#features) · [Architecture](#architecture) · [Results](#model-performance) · [Installation](#getting-started) · [API](#api-reference)

</div>

---

## Interface

<details open>
<summary><b>01 · Overview — catalog analytics</b></summary>

<br>

[![Overview dashboard showing dataset KPIs, genre distribution and release decade charts](docs/screenshots/overview.png)](docs/screenshots/overview.png)

Explore 4,803 movies, genre frequencies, release decades and frequently rated titles.
The overview also presents the classifier's holdout Micro F1 score.

</details>

<details>
<summary><b>02 · Genre prediction — multilabel NLP inference</b></summary>

<br>

[![Genre prediction with a science fiction plot, genre scores and thresholds](docs/screenshots/genre-prediction.png)](docs/screenshots/genre-prediction.png)

Enter a plot description and optional keywords, or select a preset example.
Inspect the predicted labels, probability bars and individual decision thresholds.

</details>

<details>
<summary><b>03 · Movie discovery — content-based recommendations</b></summary>

<br>

[![Movie discovery showing ranked results for Interstellar](docs/screenshots/movie-discovery.png)](docs/screenshots/movie-discovery.png)

Search by title or genre, choose a movie, adjust the similarity weight and
number of results, and explore the ranked recommendations.

</details>

<details>
<summary><b>04 · Model evaluation — metrics and error analysis</b></summary>

<br>

[![Model evaluation view displaying classification metrics and experimental model comparison](docs/screenshots/model-evaluation.png)](docs/screenshots/model-evaluation.png)

Review overall metrics, per-genre F1 scores, recorded experimental results
and detailed error reports. Export the evaluation reports as CSV.

</details>

> Click on an image to open the full-size capture. The repository uses static
> screenshots of the running application; the functional dashboard runs locally.
> A public demo link can be added here after deployment.

## Features

| Workspace | Capabilities |
| --- | --- |
| **Overview** | Catalog KPIs, genre distribution, release decades and frequently voted movies |
| **Genre prediction** | Plot and keyword inference across 20 labels, per-label thresholds, sample inputs and probability charts |
| **Movie discovery** | Catalog search, genre filtering, adjustable ranking weights, cosine similarity and Bayesian rating |
| **Model evaluation** | Holdout metrics, label-level reports, experimental comparisons and CSV downloads |

The frontend is built with responsive HTML, CSS and JavaScript. The backend
serves a Flask JSON API with Waitress for local execution. No GPU or external
API key is required.

## Dataset

The application uses the **TMDB 5000 Movie Dataset**, with movie metadata and
credits distributed as CSV files.

| Catalog size | Labeled movies | Training | Test | Genres | TF-IDF features |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,803 | 4,775 | 3,820 | 955 | 20 | 10,000 |

The classification split is 80/20 with a random seed of 42. Movies without
a known genre are excluded from classification but retained in the discovery catalog.

<details>
<summary><b>View all 20 genre labels</b></summary>

Action, Adventure, Animation, Comedy, Crime, Documentary, Drama, Family, Fantasy,
Foreign, History, Horror, Music, Mystery, Romance, Science Fiction, Thriller,
TV Movie, War and Western.

</details>

## Architecture

```mermaid
flowchart TD
    UI["Responsive web dashboard"]
    API["Flask JSON API"]
    DATA["TMDB movie catalog"]
    UI <--> API
    API --> P["Genre prediction"]
    API --> R["Movie discovery"]
    API --> E["Evaluation and analytics"]
    DATA --> R
    DATA --> E
    P --> NLP["Text cleaning and POS lemmatization"]
    NLP --> V["Fitted TF-IDF vectorizer"]
    V --> LR["One-vs-rest Logistic Regression"]
    LR --> T["Per-genre thresholds"]
    T --> G["Multiple genre predictions"]
    R --> W["Weighted genre, keyword and plot vectors"]
    W --> C["Cosine similarity and Bayesian rating"]
    C --> S["Ranked recommendations"]
    E --> M["Metrics and CSV reports"]
```

<details>
<summary><b>Explore the NLP classification workflow</b></summary>

1. Parse JSON-like metadata and fill missing overview text.
2. Lowercase and remove HTML, URLs, emoji and punctuation.
3. Expand informal words, tokenize and remove stopwords while retaining negation.
4. Use POS tags for WordNet lemmatization.
5. Combine normalized keywords and processed movie descriptions.
6. Apply the saved TF-IDF vocabulary of 10,000 unigram and bigram features.
7. Estimate independent genre probabilities using one-vs-rest Logistic Regression.
8. Apply a separate decision threshold for each genre.

The genre labels are targets, not input features of the classifier.
Because the model is multilabel, a movie can belong to several genres or none.

</details>

<details>
<summary><b>Explore the recommendation algorithm</b></summary>

- Fit separate TF-IDF representations for genres, keywords and lemmatized plots.
- Scale feature groups by **2 : 2 : 1** respectively.
- Compute cosine similarity and exclude the selected movie from the ranking.
- Combine similarity and normalized Bayesian-adjusted vote ratings.

Default ranking:

```math
score(m) = 0.8\,cosine(m,q) + 0.2\,\frac{BayesianRating(m)}{10}
```

The dashboard exposes the content-similarity weight and the number of results.
Movie IDs distinguish titles that have identical names.

</details>

## Technology stack

| Layer | Technologies |
| --- | --- |
| Programming | Python 3.12 |
| Data processing | pandas, NumPy, SciPy |
| Natural language processing | NLTK, WordNet, emoji |
| Feature extraction | TF-IDF, unigram and bigram features |
| Machine learning | scikit-learn, Logistic Regression, One-vs-Rest classification |
| Recommendation | Cosine similarity, Bayesian rating |
| Web | Flask, Waitress, HTML5, CSS3, JavaScript |
| Experiments | Linear SVM, PyTorch DNN variants, Jupyter |
| Persistence | Joblib, CSV |

## Model performance

The deployed Logistic Regression artifact was evaluated on **955 held-out movies**.

| Metric | Holdout score |
| --- | ---: |
| **Micro F1** | **0.6532** |
| Macro F1 | 0.4927 |
| Micro Precision | 0.5875 |
| Micro Recall | 0.7354 |
| Hamming Loss | 0.1007 |
| Subset Accuracy | 0.1026 |

Micro F1 summarizes label-level prediction performance. Subset accuracy is
stricter: every genre in a movie's predicted label set must match the true set.
Hamming loss is the fraction of incorrect individual label decisions (lower is better).

<details>
<summary><b>Compare the recorded training experiments</b></summary>

| Model | Micro F1 | Macro F1 | Hamming loss |
| --- | ---: | ---: | ---: |
| **Genre-specific Logistic Regression** | **0.6532** | 0.4927 | **0.1007** |
| Linear SVM | 0.5979 | **0.5286** | 0.1249 |
| Weighted DNN | 0.5836 | 0.4850 | 0.1293 |
| DNN | 0.4831 | 0.4152 | 0.1926 |
| Capped-Weight DNN | 0.4484 | 0.3861 | 0.2165 |

The Logistic Regression artifact has the strongest recorded Micro F1, while
Linear SVM has the strongest recorded Macro F1. The SVM and DNN entries are
historical experiment results; only the fitted Logistic Regression model is
included for deployment. Fresh training results can differ.

</details>

[Model metrics](data/saved_model_metrics.csv) ·
[Genre classification report](data/genre_classification_report.csv) ·
[Error analysis](data/genre_error_analysis.csv) ·
[Test predictions](data/test_predictions.csv) ·
[Experiment comparison](data/historical/final_model_comparison.csv)

## Getting started

### 1. Clone

```bash
git clone https://github.com/rutikeshpawar/Movie_Intelligence_System.git
cd Movie_Intelligence_System
```

### 2. Install dependencies

Use Python **3.12** to reproduce the saved-model environment.

```bash
conda create -n tmdb_intelligence python=3.12 -y
conda activate tmdb_intelligence
python -m pip install -r requirements.txt
python -m tmdb.preprocessing
```

The last command explicitly downloads the required NLTK resources. An
internet connection is required for initial dependency and NLTK setup.

### 3. Run

```bash
python app.py
```

Visit [http://127.0.0.1:8502](http://127.0.0.1:8502).

Keep the terminal running. Press Ctrl+C to stop the application. An alternative
port can be selected using `python app.py --port 8503`.
On Windows, `run.bat` launches the configured Conda environment.

The local launcher monitors its server worker and supports bounded restart
recovery with rotating logs in `logs/server.log`. It is not a system service.

<details>
<summary><b>Notebook, command-line examples and tests</b></summary>

Run the Jupyter notebook:

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab
```

Open [main.ipynb](main.ipynb) for dataset exploration, transformations,
feature representations, recommendation, evaluation and inference.

Predict movie genres or find similar movies from the command line:

```bash
python predict.py "Astronauts search for a distant planet." --keywords "space, alien, astronaut"
python recommend.py "Batman" --year 1989 --top-n 5
python -m tmdb.evaluation
python -m unittest discover -s tests -v
```

</details>

<details>
<summary><b>Train and compare new models</b></summary>

The optional training workflow writes new experiment artifacts into a separate
directory without overwriting the deployed model.

```bash
python -m tmdb.train --out runs/ml_experiment
```

To include optional CPU-friendly deep learning experiments:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dnn.txt
python -m tmdb.train --out runs/all_models --include-dnn --epochs 30
```

Fresh training fits TF-IDF on the inner training partition and selects
thresholds on validation data before test evaluation.

</details>

## Project structure

```text
Movie_Intelligence_System/
├── app.py                               # Application launcher
├── main.ipynb                           # Analysis and experiments
├── predict.py                           # CLI inference
├── recommend.py                         # CLI recommendation
├── requirements.txt                     # Runtime dependencies
├── movie_genre_complete_pipeline.pkl    # Fitted classification pipeline
├── movie_genre_final_model.pkl          # Model-only artifact
├── tmdb_5000_movies.csv
├── tmdb_5000_credits.csv
├── tmdb/
│   ├── preprocessing.py                 # NLP transformations
│   ├── dataset.py                       # Loading, targets, split
│   ├── predictor.py                      # Multilabel inference
│   ├── recommender.py                    # Similarity ranking
│   ├── evaluation.py                     # Performance reports
│   ├── train.py                          # Training experiments
│   ├── dnn.py                            # Optional neural network
│   ├── web.py                            # Flask backend
│   └── launcher.py                       # Local server monitoring
├── templates/                           # Dashboard HTML
├── static/                              # Local CSS and JavaScript
├── data/                                # Metrics and reports
├── tests/                               # Regression tests
└── docs/
    ├── capture_screenshots.py
    └── screenshots/                     # UI captures for this README
```

## API reference

<details open>
<summary><b>Flask JSON endpoints</b></summary>

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Dashboard |
| GET | `/api/ping` | Server liveness |
| GET | `/api/health` | Model and NLP readiness |
| GET | `/api/dashboard` | Catalog and metric summary |
| GET | `/api/search?q=interstellar` | Catalog search |
| POST | `/api/predict` | Genre predictions |
| POST | `/api/recommend` | Ranked similar movies |
| GET | `/api/evaluation` | Classification metrics and reports |
| GET | `/download/genre-report` | Genre CSV export |

Example prediction payload:

```json
{
  "description": "A group of astronauts travels across the universe to save humanity.",
  "keywords": "space, astronaut, survival"
}
```

</details>

## Limitations and future work

- The dataset mostly covers older films and the NLP pipeline is English-focused.
- Rare labels have limited support. TV Movie has no positive test samples;
  Foreign and Documentary recorded zero F1 on this holdout.
- Prediction probabilities are not calibrated confidence guarantees.
- Recommendation scores represent ranking signals, not accuracy.
- A new independent holdout is needed to evaluate future improvements.
- Future opportunities include semantic embeddings, richer metadata,
  calibrated probabilities and cloud deployment.

<details>
<summary><b>Troubleshooting</b></summary>

- Missing modules: activate the dedicated environment and reinstall `requirements.txt`.
- Missing language resources: run `python -m tmdb.preprocessing`.
- Model incompatibility: use Python 3.12 and the pinned scikit-learn version.
- Page unavailable: keep the application terminal running and verify its URL.
- First recommendation: allow extra time for building the sparse catalog vectors.
- Unexpected server exit: inspect `logs/server.log`; the launcher applies bounded recovery.

Only load serialized Joblib artifacts from sources you trust.

</details>

<details>
<summary><b>Regenerate the README screenshots</b></summary>

After completing local setup:

```bash
python -m pip install playwright
python -m playwright install chromium
python docs/capture_screenshots.py
```

The script launches a temporary instance of the actual app on an available
local port and saves the four captures under `docs/screenshots/`.
Commit the generated PNGs along with this README.

</details>

---

<div align="center">

**TMDB Movie Intelligence**

Natural Language Processing · Machine Learning · Movie Discovery

[Repository](https://github.com/rutikeshpawar/Movie_Intelligence_System) · [Back to top](#tmdb-movie-intelligence)

</div>
