# Movie Recommendation System

An AI-powered movie recommendation system built on the MovieLens dataset, using a
**matrix factorization** deep-dive, developed test-first (TDD), and served via a
real FastAPI service.

## Table of contents

- [Dataset & assumptions](#dataset--assumptions)
- [Approach](#approach)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Training & evaluation](#training--evaluation)
- [Running the API](#running-the-api)
- [Running the tests](#running-the-tests)
- [API architecture](#api-architecture)
- [Backend questions](#backend-questions)
- [Limitations & future work](#limitations--future-work)

## Dataset & assumptions

- **Source**: [MovieLens 20M on Kaggle](https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset)
  (`ratings.csv`, `movies.csv`, `tags.csv`, `links.csv`). Only MovieLens data is used —
  no additional datasets.
- **Assumption — schema**: the loader (`recsys/data/loader.py`) expects the original
  GroupLens column names: `ratings.csv` has `userId,movieId,rating,timestamp`, `movies.csv`
  has `movieId,title,genres`. Some Kaggle mirrors ship singular file names (`rating.csv`,
  `movie.csv`) instead — the loader falls back to those automatically when the plural
  name isn't found in `data/raw/`, so no manual renaming is required either way.
- **Assumption — explicit feedback**: ratings are treated as explicit feedback (0.5–5.0
  stars in 0.5 increments), not implicit signals like watches or clicks. The loader
  rejects anything outside that range as invalid data.
- **Assumption — dev vs. full-scale runs**: the full 20M-row file is heavy for
  interactive TDD, so the automated test suite runs entirely against a small,
  deterministic fixture (`tests/fixtures/tiny_ratings.csv`, 29 ratings across 5 users
  and 8 movies) instead of the real dataset. `RECSYS_SAMPLE_FRACTION` lets
  `cli/train.py` and `evaluation/evaluate.py` subsample the real dataset for faster
  local iteration; set it to `1.0` for a full training/evaluation run.

## Approach

**Matrix factorization** (biased SVD / regularized SGD, Funk-SVD style) was chosen as
the implemented approach, as a deep-dive:

```
predicted_rating(u, i) = global_bias + user_bias[u] + item_bias[i] + user_factors[u] . item_factors[i]
```

Trained by stochastic gradient descent over observed (user, item, rating) triples, with
L2 regularization on all learned parameters (`src/recsys/models/matrix_factorization.py`).
This directly optimizes rating prediction error and naturally produces ranked
recommendations from the learned factors, without needing a separate similarity index.

**Alternatives considered, not implemented** (per agreed scope for this exercise):

- **Collaborative filtering (neighborhood-based)** — user-user or item-item similarity
  (e.g. cosine/Pearson over the rating matrix). Simple and interpretable, but scales
  poorly (an O(users²) or O(items²) similarity computation) and tends to underperform
  factorization approaches on sparse data; matrix factorization can be viewed as a
  compressed, regularized generalization of this idea.
- **Content-based filtering** — using `movies.csv` genres/tags to recommend similar
  items. Handles cold-start items well (no interactions needed) but only captures
  surface-level similarity and misses the collaborative signal ("users like you also
  liked...") that drives most of the accuracy gain in practice.
- **Neural approaches** (e.g. Neural Collaborative Filtering, two-tower models) — can
  capture non-linear user/item interactions and incorporate side features, but need
  materially more data and tuning to outperform a well-regularized MF baseline, and add
  training/serving complexity that isn't justified for this exercise's scope.

## Project structure

```
src/recsys/
  config.py               # env-driven settings (paths, hyperparameters, cache TTL)
  data/
    loader.py              # CSV loading + schema/range validation
    preprocessing.py       # id remapping, per-user time-based train/test split
  models/
    base.py                 # Recommender interface (fit/predict/recommend)
    matrix_factorization.py # BiasedMFRecommender (SGD, Funk-SVD style)
  evaluation/
    metrics.py               # RMSE, MAE, precision/recall/NDCG@k
    evaluate.py               # CLI: held-out evaluation report
  serving/
    api.py                    # FastAPI app + routes
    schemas.py                  # request/response models
    cache.py                     # TTL cache abstraction
    dependencies.py               # model context loading + DI
  cli/
    train.py                      # CLI: train and serialize a model artifact
tests/
  unit/                            # data, metrics, model, cache, CLI tests
  integration/                     # FastAPI TestClient tests
  fixtures/                        # tiny deterministic MovieLens-shaped CSVs
```

## Setup

Requires **Python 3.10+**. All commands below assume a project-local virtual
environment — never install dependencies globally.

```bash
python3 -m venv .venv
source .venv/bin/activate       # .venv\Scripts\activate on Windows
pip install -e ".[dev]"
cp .env.example .env            # adjust values if needed
```

Download the dataset from Kaggle (either the CLI, with an API token configured at
`~/.kaggle/kaggle.json`, or a manual download from the browser) and place the CSVs
under `data/raw/`:

```bash
kaggle datasets download -d grouplens/movielens-20m-dataset -p data/raw --unzip
```

## Training & evaluation

Train a model and serialize it for serving:

```bash
python -m recsys.cli.train \
  --ratings-path data/raw/ratings.csv \
  --output-path data/processed/model.joblib \
  --sample-fraction 1.0
```

All hyperparameters (`--n-factors`, `--n-epochs`, `--learning-rate`, `--regularization`,
`--seed`) default to the values in `.env`/`config.py` and can be overridden per run.

Evaluate on a held-out, per-user, time-based split (a separate model is trained on the
train split only, so the reported metrics reflect held-out performance, not the
production artifact trained on all data):

```bash
python -m recsys.evaluation.evaluate --ratings-path data/raw/ratings.csv --k 10
```

This prints RMSE/MAE (rating prediction) and precision/recall/NDCG@k (top-k ranking
quality). Example output against the tiny fixture (illustrative only — run against the
real dataset for meaningful numbers):

```
Evaluation results:
  rmse: 0.5838
  mae: 0.4602
  precision_at_3: 0.4000
  recall_at_3: 0.8000
  ndcg_at_3: 0.6000
  n_test_ratings: 6
  n_eval_users: 5
```

## Running the API

Requires a trained artifact at `data/processed/model.joblib` (see above).

```bash
uvicorn recsys.serving.api:app --reload
```

```bash
curl http://127.0.0.1:8000/health
curl "http://127.0.0.1:8000/users/1/recommendations?n=10"
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "movie_id": 6}'
```

## Running the tests

```bash
pytest -q
```

Tests are written test-first throughout (data pipeline, evaluation metrics, model
fit/predict behavior, the cache layer, and all API endpoints) and run entirely against
the small fixture dataset — no Kaggle download or credentials required for CI.

## API architecture

Request flow, performance, caching, and scalability for `serving/` are written up in
[`API_ARCHITECTURE.md`](API_ARCHITECTURE.md).

**Authentication & authorization are not implemented** — every endpoint is open, with
no caller identity or access control. This was a deliberate scope cut for time, not an
oversight, and shouldn't ship to a real deployment as-is. See
[`API_ARCHITECTURE.md`'s auth section](API_ARCHITECTURE.md#authentication--authorization-not-implemented)
for why, plus a concrete proposal — a suggested JWT-based auth flow and a
roles/permissions table — for how it would be added.

## Backend questions

Answers to the separate SQL optimization and JSONB-vs-normalized-model questions are in
[`BACKEND_ANSWERS.md`](BACKEND_ANSWERS.md).

## Limitations & future work

- **Cold-start**: users/items with no ratings get only the global/bias-level prediction
  (no learned factors) — out of scope for this MF deep-dive. A popularity-based fallback
  for brand-new users/items would be the natural next step.
- **Explicit feedback only**: no implicit signals (watches, clicks, dwell time) are used.
- **No automated retraining pipeline**: retraining is a manual `cli/train.py` run, not a
  scheduled job.
