# Madden vs Reality

**Do Madden ratings know something the box score doesn't?** This project links four Madden releases
(2020–2025) to nflverse play data, models each player's on-field impact for the *next* stretch of games,
and measures how much the Madden rating adds beyond public stats. The answers are served through an API
and a Streamlit app: player forecasts with uncertainty, "overrated / underrated" boards, and contract value.

[![CI](https://github.com/thompgt/madden-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/thompgt/madden-analysis/actions/workflows/ci.yml)

## Tech stack

![Python](https://img.shields.io/badge/Python_3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)
![Apache Parquet](https://img.shields.io/badge/Parquet-50ABF1?style=for-the-badge&logo=apacheparquet&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Polars](https://img.shields.io/badge/Polars-CD792C?style=for-the-badge&logo=polars&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge&logo=microsoft&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

| Layer | Tools |
|---|---|
| Environment & packaging | **uv** (lockfile, `uv sync`), hatchling, `src/` layout, Typer CLI (`madden …`) |
| Ingestion | **nflreadpy** (nflverse), Kaggle API, sha256 provenance manifest |
| Storage | Partitioned zstd **Parquet** (raw) → **DuckDB** warehouse (`staging` → `core` → `marts`) |
| Data quality | **pandera** contracts (ranges, uniqueness, per-team match coverage), rapidfuzz identity resolution |
| Features | pandas / NumPy / SciPy, empirical-Bayes shrinkage, SQL feature marts |
| Modelling | scikit-learn (Ridge, isotonic, pipelines), **LightGBM**, **SHAP**, split-conformal intervals |
| Experiment tracking | **MLflow** (SQLite backend, logged params, metrics, model artifacts) |
| Serving | **FastAPI** + Pydantic v2 (OpenAPI docs), **Streamlit** + Plotly front end |
| Quality | **ruff** (lint + format), **mypy** (strict-ish, pandas-stubs), **pytest** + coverage, pre-commit |
| Delivery | **Docker** (multi-stage, non-root), Docker Compose, **GitHub Actions** CI |
| Analysis | Jupyter notebooks, statsmodels, seaborn / matplotlib |

## Quickstart

```bash
uv sync                      # Python 3.12 env from uv.lock
uv run madden all            # ingest -> build warehouse -> train & score
uv run madden api            # http://localhost:8000/docs
uv run madden app            # http://localhost:8501
```

Kaggle credentials (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY`) are needed once, to
download the Madden ratings. nflverse data is public. Settings can be overridden with `MADDEN_*`
environment variables (see `src/madden/config.py`), e.g. `MADDEN_DATA_DIR`.

| Command | What it does |
|---|---|
| `madden ingest [--refresh] [--skip-kaggle]` | Pull nflverse tables (2018–2025) to Parquet and the Madden CSVs from Kaggle; idempotent |
| `madden build` | Build the DuckDB warehouse: staging SQL, identity resolution, validation, impact targets, features |
| `madden train` | Rolling-origin evaluation of the model zoo, MLflow logging, final model, out-of-time predictions |
| `madden all` | All three of the above |
| `madden api` / `madden app` | Serve the FastAPI service / Streamlit app |
| `madden notebooks` | Re-execute every notebook so outputs match the current data |

### Docker

```bash
docker compose --profile batch run --rm pipeline   # builds ./data inside the container
docker compose up api app
```

One image runs all three roles. Data lives on the mounted `./data` volume, so the image itself is stateless.

## Architecture

```
 Kaggle (4 Madden releases)        nflverse (stats, snaps, PFR, contracts, rosters, schedules)
            │                                         │
            ▼                                         ▼
  data/raw/kaggle/<dataset>/*.csv     data/raw/nflverse/<table>/season=YYYY.parquet   + _manifest.json
            │                                         │
            └──────────────────┬──────────────────────┘
                               ▼
               DuckDB  data/warehouse/madden.duckdb
   raw (views over Parquet) → staging (typed, REG-season, ID-mapped)
   → core (madden_ratings, player_match, contract_season) → marts (player_snapshot,
     players_merged, impact, features, predictions, teams)
                               │
               ┌───────────────┼──────────────────┐
               ▼               ▼                  ▼
        LightGBM / Ridge   MLflow runs        notebooks 01–06
        (data/models)      (mlflow.db)
               │
               ▼
      marts.predictions ──► FastAPI ──► Streamlit
```

## Data sources

| Source | Content |
|---|---|
| [`daniel0x5000/madden-21-player-ratings`](https://www.kaggle.com/datasets/daniel0x5000/madden-21-player-ratings) | Madden 21 launch ratings (2020 season) |
| [`austinreese/madden-23-player-ratings`](https://www.kaggle.com/datasets/austinreese/madden-23-player-ratings) | Madden 23 launch ratings (2022) |
| [`daniel0x5000/madden-24-player-ratings`](https://www.kaggle.com/datasets/daniel0x5000/madden-24-player-ratings) | Madden 24 in-season update (2023, through Week 13) |
| [`flynn28/madden-26-week-15-player-ratings`](https://www.kaggle.com/datasets/flynn28/madden-26-week-15-player-ratings) | Madden 26 "Week 15" update (2025, through Week 14) |
| [nflverse](https://github.com/nflverse/nflverse-data) via [`nflreadpy`](https://github.com/nflverse/nflreadpy) | Weekly player and team stats, snap counts, PFR advanced passing and defense, players, draft picks, schedules, and Over The Cap contracts |

Each Madden release is pinned to its point on the NFL calendar (`SNAPSHOTS` in `config.py`): a launch
release can only see prior seasons, an in-season release has seen weeks 1..`cutoff_week`. Everything
downstream respects that cutoff. Check each dataset's page for its licence before redistributing data.

## Methodology

**Identity resolution.** There is no shared player ID. Madden rows are linked to nflverse `gsis_id`s in
tiers: exact normalised name + birth date, name + birth date within a few days (data-entry slips), fuzzy
name + birth date, then fuzzy name + team + position family. Assignment is greedy one-to-one, so no NFL
player is claimed twice. pandera contracts fail the build if overall coverage drops below 95% or any
team falls below 85%. A Giants/Jets team-mapping bug was caught this way and is now a regression test.

| Release | Players | Matched | Match rate | With contract |
|---|---:|---:|---:|---:|
| Madden 21 launch | 2,293 | 2,248 | 98.0% | 2,158 |
| Madden 23 launch | 2,368 | 2,318 | 97.9% | 2,217 |
| Madden 24 Wk 13 | 2,368 | 2,300 | 97.1% | 2,267 |
| Madden 26 Wk 15 | 2,015 | 2,004 | 99.5% | 1,982 |

**Impact target.** The target is what a player does *after* the rating was published (weeks
`cutoff+1`..end), measured as efficiency per opportunity rather than volume:

| Family | Positions | Unit |
|---|---|---|
| QB | QB | EPA per dropback |
| RB | RB / FB | EPA per rush + target opportunity |
| REC | WR / TE | Receiving EPA per team dropback on the field (a yards-per-route-run analogue) |
| FRONT | DL / EDGE | Weighted defensive events per 60 snaps (sacks, pressures, TFLs, turnovers, …) |
| LB / DB | LB, CB, S | Same event value, plus coverage yards and TDs allowed vs league expectation per target |

Defensive event weights (`DEF_EVENT_VALUE` in `features/impact.py`) are fixed, hand-set values on an
approximate EPA scale. Play-level public data doesn't credit individual defenders reliably enough to
learn them.

Raw rates are shrunk with **empirical Bayes**. The stabilisation point k = σ²/τ² is estimated from
week-to-week variance: about 200 dropbacks for QBs, 250 snaps for pass rushers, 400 for receivers, and
over 2,000 for running backs and coverage players. The model is trained on z-scores weighted by
reliability, so noisy small-sample seasons count for little. OL and specialists aren't modelled because
there is no credible public per-player impact metric for them.

**Features (82, all point-in-time).** Madden ratings and archetype composites (pass rush =
max(power, finesse) moves; coverage, separation, etc.) are z-scored within release × position group,
alongside depth-chart rank. Bio features: age curve, draft-capital value (`exp(-0.0165·(pick-1))`,
decaying with years in the league), BMI, size-adjusted speed. Production comes from the prior season and
the pre-cutoff window, shrunk and blended. Usage covers snap share, routes, carries and target share.
Team context covers offensive and defensive EPA and pass rate. Market: cap share of APY.

**Evaluation.** Rolling-origin, out-of-time: train on 2020 → score 2022; 2020+2022 → 2023;
2020–2023 → 2025. Metrics are reliability-weighted Pearson r and RMSE, with bootstrap CIs, and all runs
are logged to MLflow. Mean out-of-time r by model:

| Model | 2022 | 2023 | 2025 | Mean |
|---|---:|---:|---:|---:|
| Family mean (baseline) | 0.000 | 0.000 | 0.000 | 0.000 |
| Madden rating only | 0.328 | 0.180 | 0.246 | 0.251 |
| Ridge, all features | 0.391 | 0.289 | 0.175 | 0.285 |
| Production only | 0.344 | 0.236 | 0.314 | 0.298 |
| Madden rating + production | 0.371 | 0.263 | 0.322 | 0.319 |
| LightGBM, all features | 0.386 | 0.287 | 0.293 | 0.322 |
| LightGBM, no Madden features | 0.374 | 0.301 | 0.304 | 0.326 |

**Serving outputs** (`marts.predictions`): forecast impact z with an 80% split-conformal interval. The
**Madden gap** is the impact the rating alone implies minus the full-model forecast (positive =
overrated). **Fair cap share** comes from an isotonic curve of veteran cap share vs forecast impact, and
**cap surplus** is fair share minus actual APY share. Each prediction carries its top SHAP factors.

## Key findings

- **Madden's real edge is preseason.** Launch ratings add significant information beyond the previous
  season's production for QBs, pass rushers and receivers. In season, ratings mostly restate the box
  score: they correlate r = 0.35 with past weeks vs 0.17 with future weeks.
- **As a model input, Madden is close to redundant** once production, usage, draft capital and contract
  data are present (LightGBM 0.322 with vs 0.326 without). On its own it gets about 80% of the way to a
  production-only model.
- **The naive "QB rating vs EPA r = 0.75" is leakage.** The forward-looking equivalent ranges from 0.29
  to 0.58 by season.
- **Measurement limits dominate some positions.** Running back efficiency and coverage stats barely
  stabilise within a season, so any rating "validation" there says more about the metric than about Madden.

## Limitations

- Three scored seasons is a small number of folds, so fold-to-fold variance is large. Treat model
  rankings within about ±0.03 r as ties.
- Two releases are launch snapshots and two are in-season, so the folds mix regimes.
- Impact metrics are box-score/EPA based and don't credit scheme, blocking or coverage that leaves no
  trace in public data.
- Contract value uses APY only (no guarantees or structure), and "fair" is relative to the veteran
  market, so rookie contracts top the surplus board by construction.

## Project layout

```
src/madden/
  config.py           settings (pydantic-settings) + Madden snapshot registry
  ingest/             nflverse + Kaggle download, Madden CSV normalisation, provenance manifest
  names.py            name normalisation, nickname-aware similarity
  matching.py         tiered one-to-one identity resolution
  schemas.py          pandera data contracts
  warehouse.py        DuckDB connection + SQL runner;  sql/  staging, contracts, marts
  pipeline.py         `madden build` orchestration
  features/           impact targets (EB shrinkage) and the feature mart
  models/             estimators, rolling-origin evaluation, MLflow, scoring
  api/                FastAPI service + Pydantic response schemas
  app/                Streamlit front end
  cli.py              Typer CLI
notebooks/            01 demographics · 02 rating validation · 03 position deep dives
                      04 draft & development · 05 roster value · 06 forward validation
tests/                unit, SQL, contract, API and (warehouse-gated) integration tests
```

## Development

```bash
uv sync                       # includes dev group
uv run pre-commit install
uv run ruff check src tests && uv run ruff format --check src tests
uv run mypy
uv run pytest                 # integration tests auto-skip without a built warehouse
```

CI (GitHub Actions) runs lint, format, type checks and tests, and builds the Docker image on every push
and pull request.
