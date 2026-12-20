# TMDB Movie Intelligence

A movie analytics platform combining Natural Language Processing, multilabel genre classification and content-based recommendations. It uses the TMDB 5000 Movie Dataset with a local Python backend and responsive web dashboard.

## Overview

The platform has four workspaces:

- **Overview:** movie catalog statistics, genre distribution, release decades and most-voted titles.
- **Genre prediction:** estimate up to 20 movie genres from a plot and optional keywords using per-label probability thresholds.
- **Movie discovery:** search the catalog and rank similar movies by content similarity and Bayesian ratings.
- **Model evaluation:** view classification metrics, genre-level performance, comparative training experiments, error analysis and downloadable CSV reports.

The frontend uses local HTML, CSS and JavaScript and the backend uses Flask and Waitress. No browser frameworks, external CDN, API key or GPU are required.

## Getting started

### 1. Set up a dedicated Python environment

Python **3.12** is recommended for reproducible package compatibility and saved-model loading. In Anaconda PowerShell Prompt or VS Code with Conda available, open the directory containing `app.py`.

```powershell
conda create -n tmdb_intelligence python=3.12 -y
conda activate tmdb_intelligence
python -m pip install -r requirements.txt
python -m tmdb.preprocessing
```

The final command downloads four NLTK language resources. An internet connection is needed for initial dependency and language-resource setup.

### 2. Launch the web application

```powershell
python app.py
```

Open **http://127.0.0.1:8502** in a browser. The launcher monitors its server process and restarts it after an unexpected exit or sustained unresponsiveness. Keep the launcher terminal open; press Ctrl+C for an intentional shutdown. A rolling diagnostic log is available at `logs/server.log`.

If port 8502 is occupied:

```powershell
python app.py --port 8503
```

Alternatively, run the included `run.bat` after completing setup. It launches the application using the dedicated Conda environment.

### 3. Run the notebook (optional)

```powershell
python -m pip install -r requirements-notebook.txt
jupyter lab
```

Open `main.ipynb` and run cells from top to bottom. The notebook covers data quality, preprocessing, EDA, feature representation, recommendation, classification, metrics and example inference. It loads the saved fitted artifacts for evaluation and does not retrain them.

### 4. Command-line tools and tests

```powershell
python predict.py "Astronauts journey to a distant planet to save humanity." --keywords "space, astronaut, alien, survival"
python recommend.py "Batman" --year 1989 --top-n 5
python -m tmdb.evaluation
python -m unittest discover -s tests -v
```

## Architecture

```text
Local web dashboard (HTML / CSS / JavaScript)
                  |
            Flask JSON API
                  |
    +-------------+----------------+
    |                              |
Genre classification       Movie recommendation
    |                              |
Keywords + plot             Genre + keywords + plot
    |                              |
NLP preprocessing           Weighted TF-IDF vectors
    |                              |
Fitted TF-IDF               Cosine similarity
    |                              |
One-vs-Rest Logistic         Bayesian rating adjustment
Regression + thresholds      Ranked similar movies
    |
Multiple genre labels
```

## Project structure

| Component | Purpose |
|---|---|
| `app.py`, `tmdb/launcher.py` | Local launch, liveness monitoring, recovery and diagnostic logging |
| `tmdb/web.py` | Flask routes, JSON API and local Waitress server |
| `templates/index.html`, `static/` | Responsive dashboard and locally served frontend assets |
| `main.ipynb` | Complete exploratory and evaluation workflow |
| `tmdb/preprocessing.py` | Text cleaning, tokenization, POS tagging and lemmatization |
| `tmdb/dataset.py` | Dataset loading, label preparation and reproducible split |
| `tmdb/predictor.py` | Saved-model inference and per-genre thresholds |
| `tmdb/recommender.py` | Content-based movie similarity and Bayesian ranking |
| `tmdb/evaluation.py` | Evaluation metrics and per-genre reports |
| `tmdb/train.py`, `tmdb/dnn.py` | Optional Logistic Regression, SVM and DNN training experiments |
| `movie_genre_complete_pipeline.pkl` | Model, vectorizer, thresholds, preprocessing metadata and genre labels |
| `movie_genre_final_model.pkl` | Model-only artifact |
| `data/` | Metrics, classification reports, error analysis, recorded model experiments and test predictions |
| `tests/` | Model, preprocessing, recommendation and web API regression tests |
| `tmdb_5000_movies.csv`, `tmdb_5000_credits.csv` | TMDB movie and credits datasets |

## Classification pipeline

1. Parse JSON metadata and fill missing overview text.
2. Lowercase the overview; remove HTML tags, URLs, emoji and punctuation.
3. Expand informal terms, tokenize, and remove stopwords while retaining negation.
4. Apply POS-based WordNet lemmatization.
5. Normalize keywords separately. Combine keywords with the lemmatized plot.
6. Transform text using the fitted TF-IDF vectorizer (10,000 features, word unigrams and bigrams).
7. Generate independent one-vs-rest logistic probabilities across 20 genres.
8. Compare probabilities with their corresponding thresholds.

The genre columns follow the alphabetical MultiLabelBinarizer class order. The classifier does not receive movie genres as input features. Entering keywords is recommended because training uses both keywords and plots.

## Dataset and performance

| Dataset measure | Value |
|---|---:|
| Movie catalog | 4,803 |
| Movies with at least one genre | 4,775 |
| Training movies | 3,820 |
| Test movies | 955 |
| Genre outputs | 20 |
| TF-IDF features | 10,000 |

The 80/20 train/test split uses random seed 42.

### Logistic Regression holdout evaluation

| Metric | Score |
|---|---:|
| Micro F1 | 0.6532 |
| Macro F1 | 0.4927 |
| Micro Precision | 0.5875 |
| Micro Recall | 0.7354 |
| Hamming Loss | 0.1007 |
| Subset Accuracy | 0.1026 |

The model is evaluated using the persisted vectorizer and all 955 test samples. All 10,000 fitted IDF values can be reconstructed with the training data and vocabulary held constant. Unconstrained fresh vocabulary selection may vary with dependency versions; the persisted vectorizer is used for inference.

### Training experiments

Recorded evaluations include Logistic Regression, Linear SVM, DNN, Weighted DNN and Capped-Weight DNN. The Logistic Regression model has the highest recorded Micro F1; Linear SVM has the highest recorded Macro F1. Only the Logistic Regression fitted artifact is included for deployment, so the other recorded results are not independent reruns.

For fresh training:

```powershell
python -m tmdb.train --out runs/ml_experiment
```

For all five experiments using CPU-friendly PyTorch:

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dnn.txt
python -m tmdb.train --out runs/all_models --include-dnn --epochs 30
```

Use a new output directory per run. Fresh experiments fit TF-IDF only on the inner training subset, select thresholds against validation data, then evaluate on test data. Their results may differ from the recorded experiments. No experiment overwrites the deployment artifacts.

## Recommendation approach

- Create separate TF-IDF matrices for known genres, keywords and lemmatized descriptions.
- Scale the three feature groups by 2:2:1.
- Compute cosine similarity with the selected movie and exclude the selected title.
- Rank using 80% similarity and 20% Bayesian-adjusted vote rating by default.
- Distinguish movies with duplicate titles by ID or release year.

The dashboard supports adjusting the similarity weight and number of results.

## API endpoints

| Method | Endpoint | Function |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/api/ping` | Server liveness and process identity |
| GET | `/api/health` | Model and NLP resource readiness |
| GET | `/api/dashboard` | Catalog and performance summary |
| GET | `/api/search?q=interstellar` | Movie search |
| POST | `/api/predict` | Genre prediction |
| POST | `/api/recommend` | Content-based ranking |
| GET | `/api/evaluation` | Metrics and reports |
| GET | `/download/genre-report` | CSV export |

Example prediction request:

```json
{"description":"A detective searches for a missing person in a corrupt city.","keywords":"detective,mystery,crime"}
```

## Limitations

- Test performance applies to this dataset and partition, not all future films.
- Class imbalance affects rare genres. TV Movie has no positive samples in the held-out test set; Documentary and Foreign have zero F1.
- The dataset contains mostly older movie releases and preprocessing is optimized for English.
- Model probabilities should not be interpreted as calibrated certainty.
- Recommendation scores are ranking signals, not percent accuracy. Genre overlap is not an independent recommendation-quality measure.
- The recorded holdout has been examined. A fresh external holdout is needed for an unbiased assessment of future model changes.
- Joblib files should be loaded only from trusted sources.

## Troubleshooting

- **Missing package:** activate `tmdb_intelligence` and run `python -m pip install -r requirements.txt`.
- **Missing NLTK resource:** run `python -m tmdb.preprocessing`.
- **Model version:** use scikit-learn 1.7.2 and the recommended Python 3.12 environment.
- **Page not reachable:** keep the Python terminal running, use the URL printed there, or choose another port.
- **First recommendation:** the catalog's sparse TF-IDF representation is computed on the first request; later requests reuse it.

The web interface runs entirely on the local machine and serves all styling and browser scripts from the project folder.

### Server availability

The launcher runs one server worker at a time. It captures stdout, stderr, exit codes and native Python crash output. Unexpected exits, including exit code zero, trigger automatic recovery. The browser checks the connection every five seconds and reconnects when a new worker becomes available. Five unexpected exits within two minutes pause recovery to avoid an endless crash loop. The log retains the current file and up to three rotated copies.

To inspect the reason for an unexpected exit:

```powershell
Get-Content .\logs\server.log -Tail 60
```

For a single diagnostic run without recovery, use `python app.py --no-restart`.

The visible launcher is not a system service: closing its terminal, signing out, shutting down, or sleeping the computer can make the dashboard unavailable. No startup service or scheduled task is installed.

## Quality assurance

The included 17 regression tests cover dataset preparation, saved-model alignment, inference, evaluation, recommendations, JSON endpoints, static assets and CSV exports. The web interface was also exercised in a live Chromium browser at desktop and mobile viewport sizes, including the four navigation views and the prediction, search and recommendation workflow. Local server availability tests verified recovery from both a silent exit and forced worker termination, plus an intentional shutdown. Full 30-epoch DNN retraining is optional; one-epoch DNN runs serve as workflow smoke tests.
"# Movie_Intelligence_System" 
