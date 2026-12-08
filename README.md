# Madden vs Reality

**Do Madden ratings know something the box score doesn't?** This project links four Madden releases
(2020–2025) to nflverse play data, models each player's on-field impact for the *next* stretch of games,
and measures how much the Madden rating adds beyond public stats. The answers are served through an API
and a web app: player forecasts with uncertainty, "overrated / underrated" boards, and contract value.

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
![FLAML](https://img.shields.io/badge/FLAML_AutoML-0078D4?style=for-the-badge&logo=microsoft&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-13ADC7?style=for-the-badge&logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![htmx](https://img.shields.io/badge/htmx-3366CC?style=for-the-badge&logo=htmx&logoColor=white)
![Alpine.js](https://img.shields.io/badge/Alpine.js-8BC0D0?style=for-the-badge&logo=alpinedotjs&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

| Layer | Tools |
|---|---|
| Environment & packaging | **uv** (lockfile, `uv sync`), hatchling, `src/` layout, Typer CLI (`madden …`) |
| Ingestion | **nflreadpy** (nflverse), Kaggle API, sha256 provenance manifest |
| Storage | Partitioned zstd **Parquet** (raw) → **DuckDB** warehouse (`staging` → `core` → `marts`) |
| Data quality | **pandera** contracts (ranges, uniqueness, per-team match coverage), rapidfuzz identity resolution |
| Features | pandas / NumPy / SciPy, empirical-Bayes shrinkage, SQL feature marts |
| Modelling | scikit-learn (Ridge, isotonic, pipelines), **LightGBM**, **XGBoost**, random forest / extra trees, **SHAP**, split-conformal intervals |
| AutoML | **FLAML**: picks the learner and its hyperparameters per training window, optimising out-of-time ranking |
| Experiment tracking | **MLflow**: nested runs per stage, dataset inputs, **Model Registry** with a `champion` alias (SQLite backend locally) |
| MLOps | Paired-bootstrap model tests, out-of-time interval calibration, PSI drift gate, data/feature fingerprints, **DVC** for raw data |
| Serving | **FastAPI** + Pydantic v2 (OpenAPI docs), server-rendered web UI with **Jinja2** + **htmx** + **Alpine.js** (no JS build step) |
| Quality | **ruff** (lint + format), **mypy** (strict-ish, pandas-stubs), **pytest** + coverage, pre-commit, GitHub Actions merge gate (ruff + tests) |
| Delivery | **Docker** (multi-stage, non-root), Docker Compose |
| Analysis | Jupyter notebooks, statsmodels, seaborn / matplotlib |

## Quickstart

```bash
uv sync                      # Python 3.12 env from uv.lock
uv run madden up --open      # one command: runs any missing stages, then serves the web UI
```

`madden up` checks what's on disk and runs only what's missing (ingest if raw data is absent, build
if there's no warehouse, train if there are no predictions), then serves on port 8000, or the next
free port if 8000 is taken, and prints the URL. `--rebuild` forces build and train. The stages can
also be run one at a time: `madden all` then `madden api`.

Kaggle credentials (`~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY`) are needed once, to
download the Madden ratings. nflverse data is public. Settings can be overridden with `MADDEN_*`
environment variables or a `.env` file (see `src/madden/config.py`), e.g. `MADDEN_DATA_DIR`.

Logs are readable text by default. `MADDEN_LOG_FORMAT=json` (or `madden --log-format json ...`) writes
one JSON object per line, uvicorn's included. Every HTTP request gets one `madden.access` line with
method, path, status and `duration_ms`, plus a request id. The id is taken from an incoming
`X-Request-ID` header or generated, returned in the response's `X-Request-ID`, and attached to every
log line written while serving that request.

| Command | What it does |
|---|---|
| `madden ingest [--refresh] [--skip-kaggle]` | Pull nflverse tables (2018–2025) to Parquet and the Madden CSVs from Kaggle; idempotent |
| `madden build` | Build the DuckDB warehouse: staging SQL, identity resolution, validation, impact targets, features |
| `madden train [--time-budget S] [--allow-drift]` | Drift gate, rolling-origin evaluation of the model zoo + AutoML, model selection, MLflow Registry promotion, out-of-time predictions |
| `madden all` | All three of the above |
| `madden api` | Serve the FastAPI service and the web UI |
| `madden up [--open] [--rebuild] [--skip-kaggle]` | Run whichever stages are missing, then serve on the first free port from 8000 |
| `madden notebooks` | Re-execute every notebook so outputs match the current data |

### Docker

```bash
docker compose --profile batch run --rm pipeline   # builds ./data inside the container
docker compose up api                              # http://localhost:8000
```

One image runs both roles (API + web UI, or the batch pipeline). Data lives on the mounted `./data` volume, so the image itself is stateless.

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
      marts.predictions ──► FastAPI ──► web UI (/ui)
```

## Web UI

`madden api` also serves the front end at `/ui` (`/` redirects there). Pages are rendered on the server
with Jinja2 by calling the same route functions as the JSON API, so the two can't disagree.
[htmx](https://htmx.org) swaps in HTML fragments (live player search, leaderboard filters, the
lazily loaded similar-players table) and [Alpine.js](https://alpinejs.dev) handles small in-browser
behaviour (sortable tables, the mobile menu). Both are vendored, pinned files in
`src/madden/web/static/` (htmx 2.0.11, Alpine 3.17.6): no Node toolchain and no build step.

| Tab | URL | What it shows |
|---|---|---|
| Scout a player | `/ui/player?q=…&id=…` | Verdict (overrated / underrated / about right) with a field graphic of Madden vs model; quick picks when empty. Forecast, 80% interval, SHAP factors, realised outcome, contract, attributes, similar players |
| Hot takes | `/ui/gap` | Largest Madden gaps by direction, family and minimum overall |
| Bargains | `/ui/contract` | Contract surplus against the veteran market's price for the forecast |
| Track record | `/ui/model` | Out-of-time Pearson r and RMSE per model and fold |

Every view's state is in its URL, so links can be shared and the back button works.

Hot takes and Bargains have a **Download CSV** link, `/ui/gap.csv` and `/ui/contract.csv`, which takes
the same query parameters as the page and returns up to 100 rows for the current filters.

Read endpoints (leaderboards, players, snapshots, model summaries) are cached in-process
(`madden.api.cache`). Entries are keyed on their arguments plus the size and modification time of
the warehouse and training outputs, so `madden build` or `madden train` invalidates them all: there
are no TTLs and no stale reads.

## Data sources

| Source | Content |
|---|---|
| [`daniel0x5000/madden-21-player-ratings`](https://www.kaggle.com/datasets/daniel0x5000/madden-21-player-ratings) | Madden 21 launch ratings (2020 season) |
| [`austinreese/madden-23-player-ratings`](https://www.kaggle.com/datasets/austinreese/madden-23-player-ratings) | Madden 23 launch ratings (2022) |
| [`daniel0x5000/madden-24-player-ratings`](https://www.kaggle.com/datasets/daniel0x5000/madden-24-player-ratings) | Madden 24 in-season update (2023, through Week 13) |
| [`flynn28/madden-26-week-15-player-ratings`](https://www.kaggle.com/datasets/flynn28/madden-26-week-15-player-ratings) | Madden 26 "Week 15" update (2025, through Week 14) |
| [nflverse](https://github.com/nflverse/nflverse-data) via [`nflreadpy`](https://github.com/nflverse/nflreadpy) | Weekly player and team stats, play-by-play, per-play participation (who was on the field, pressure, time to throw), snap counts, PFR advanced passing, receiving and defense, players, draft picks, schedules, and Over The Cap contracts |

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
| WR | WR | Receiving EPA per offensive play on the field (a yards-per-route-run analogue) |
| TE | TE | Receiving EPA + run-blocking + pass-protection credit per play on the field |
| OL | T / G / C | Pass-protection credit (expected points saved on pressures and sacks) per dropback on the field |
| FRONT | DL / EDGE | Weighted defensive events per 60 snaps (sacks, pressures, TFLs, solo tackles, turnovers, …) |
| LB / DB | LB, CB, S | Same event value, plus coverage yards and TDs allowed vs league expectation per target |

Defensive event weights (`DEF_EVENT_VALUE` in `features/impact.py`) are fixed, hand-set values on an
approximate EPA scale. Play-level public data doesn't credit individual defenders reliably enough to
learn them.

**Blocking credit** (`features/blocking.py`). No public source says which lineman allowed a pressure,
but nflverse participation says who was on the field for every play. A ridge regression of each
play's outcome on every offensive player on the field plus the opposing defense separates a player
from his linemates, his QB and his opponent: pass protection uses `-(1.8·sack + 0.35·pressure without
a sack)` on charted dropbacks, and run blocking uses clipped EPA on designed runs (the ball carrier is
in the model, so his talent isn't credited to the line). A player's per-play credit is his
coefficient plus the play's unexplained residual, which then goes through the same empirical-Bayes
shrinkage as every other target. Which blocking goes into a *target* was decided by measured
stability: it makes the TE target far more stable (stabilisation point ~1,200 → ~250 plays), adds noise
for WRs, and OL run-blocking credit can need over 4,000 runs to stabilise. So WR targets are
receiving-only, OL targets are pass protection only, and run-blocking credit is a feature for both.

Raw rates are shrunk with **empirical Bayes**. The stabilisation point k = σ²/τ² is estimated from
week-to-week variance: about 200 dropbacks for QBs, 250 snaps for pass rushers, 400 for receivers, and
over 2,000 for running backs and coverage players; OL pass protection needs roughly 600–1,100
dropbacks. The model is trained on z-scores weighted by reliability, so noisy small-sample seasons count
for little. Specialists aren't modelled because there is no credible public per-player metric for them.

**Features (147, all point-in-time).** Madden ratings and archetype composites (pass rush =
max(power, finesse) moves; coverage, pass and run blocking, pocket presence, etc.) are z-scored within release × position group,
alongside depth-chart rank. Bio features: age curve, draft-capital value (`exp(-0.0165·(pick-1))`,
decaying with years in the league), BMI, size-adjusted speed. Production comes from the prior season and
the pre-cutoff window, shrunk and blended. Usage covers snap share, routes, carries and target share.
Position-specific rates, each for the prior season and the season to date:

- **QB:** CPOE and bad-throw rate (accuracy), TD and INT rates, red-zone EPA and TD rate, and pocket
  play: pressure faced, sacks per pressure, EPA and scramble rate under pressure, time to throw, aDOT.
  Sacks per pressure separates the QB's share of a sack from the line's.
- **WR / TE:** targets per dropback on the field, catch rate, EPA and yards per target, aDOT, YAC per
  catch, TD and first-down rates, red-zone target rate, drop rate, broken tackles, blocking credit.
- **Defense:** pressure, sack, QB-hit, TFL and solo-tackle rates per snap, coverage, missed tackles.
- **OL:** pass-protection and run-blocking credit and plays blocked.

Team context covers offensive EPA, QB and OL ratings, **QB weapons** (the top pass catchers' and top
RB's Madden ratings, and the top three pass catchers' production), the **line's blocking credit** (for
QBs and RBs), and for linemen their **linemates' rating and pass protection** (the starting five minus
the player). Market: cap share of APY.

**Evaluation.** Rolling-origin, out-of-time: train on 2020 → score 2022; 2020+2022 → 2023;
2020–2023 → 2025. Metrics are reliability-weighted Pearson r and RMSE, with bootstrap CIs, and all runs
are logged to MLflow. Mean out-of-time r by model:

| Model | 2022 | 2023 | 2025 | Mean |
|---|---:|---:|---:|---:|
| Family mean (baseline) | 0.000 | 0.000 | 0.000 | 0.000 |
| Madden rating only | 0.304 | 0.172 | 0.223 | 0.233 |
| Production only | 0.294 | 0.208 | 0.287 | 0.263 |
| Ridge, all features | 0.322 | 0.221 | 0.249 | 0.264 |
| Madden rating + production | 0.330 | 0.237 | 0.292 | 0.286 |
| LightGBM, all features | 0.349 | 0.235 | 0.295 | 0.293 |
| LightGBM, no Madden features | 0.343 | 0.250 | 0.292 | 0.295 |

These are over eight families including OL, so they aren't comparable with the six-family numbers
from before OL was modelled. On identical targets, the position-specific features raise LightGBM from
0.288 to 0.293 overall. The gains are concentrated where expected: QB 0.454 → 0.463 (0.496 without
Madden), WR 0.314 → 0.328, TE 0.110 → 0.132.

**Serving outputs** (`marts.predictions`): forecast impact z from the selected public-data model (see
[AutoML and MLflow](#automl-and-mlflow)) with an 80% split-conformal interval for the shrunk outcome. The **Madden gap** is the
impact the rating alone implies minus that public-data forecast (positive = overrated), so it measures
Madden against what public data expects. **Fair cap share** comes from an isotonic curve of veteran cap share vs forecast impact, and
**cap surplus** is fair share minus actual APY share. Each prediction carries its top SHAP factors.

## AutoML and MLflow

`madden train` is one reproducible, audited step: check the data, evaluate everything out of time,
pick a model with a statistical test, and promote it only if it earns it.

**Feature policy for the serving model.** The model behind the player card and the boards uses only
public data: production, usage, position-specific rates, team context (including teammates' Madden
ratings, which describe the situation rather than the player) and age and size. It never sees the
player's own Madden ratings, contract or draft slot. Otherwise the Madden gap would partly compare
Madden with itself, and contract value would partly price the contract with itself.

**AutoML ([FLAML](https://github.com/microsoft/FLAML)).** Within each training window FLAML searches
LightGBM, XGBoost (two variants), random forest and extra trees, and their hyperparameters, for
`--time-budget` seconds (default 60, `MADDEN_AUTOML_TIME_BUDGET`). It maximises reliability-weighted
Pearson r, because the app ranks players. Validation respects time: the newest release in the window
is the holdout, never a random split across seasons. FLAML's own MLflow autologging is off; the
training run logs one record per window instead.

**Model selection.** Three public-data candidates go through the same rolling folds as the ablation
models: per-family ridge, a fixed LightGBM, and the AutoML model. The best mean out-of-time r wins
unless a **paired bootstrap** (same players, resampled within each fold) can't separate it from a
simpler candidate, in which case the simpler one is served. Latest run:

| Candidate | 2022 | 2023 | 2025 | Mean r |
|---|---:|---:|---:|---:|
| Ridge, public data | 0.296 | 0.221 | 0.241 | 0.253 |
| AutoML (FLAML), public data | 0.241 | 0.243 | 0.240 | 0.241 |
| **LightGBM, public data (served)** | 0.327 | 0.245 | 0.295 | **0.289** |

LightGBM beat ridge by +0.036 r (95% CI +0.012 to +0.061, p = 0.006). AutoML chose random forest
for the first window and extra trees for the later two. It wins its own validation release but
generalises worse to the next one: with three windows of about 1,000 to 2,800 noisy labels, a
hand-regularised LightGBM is the more robust choice. The selection step makes that call from data,
not by hand.

**MLflow layout.** Each `madden train` is one parent run (`train`) tagged with the data fingerprints,
the selected and served model and the registry version, with nested runs:

| Nested run | Logs |
|---|---|
| `data` | Training dataset as an MLflow input, fingerprints, drift report (`drift.csv`), drift share per release |
| `evaluate` | Every model x fold: RMSE, R², Pearson, Spearman; `metrics.csv` |
| `automl` | Learner and config FLAML chose per window, validation r of every learner tried |
| `selection` | Paired-bootstrap comparisons, out-of-time predictions (`oof.parquet`), interval calibration |

**Model Registry and promotion.** The served bundle (model, intervals, fair-value curves,
fingerprints) is registered as a pyfunc model version of `madden-impact` (`MADDEN_REGISTERED_MODEL`).
It takes the `champion` alias only if there is no champion yet, if the feature set changed, or if it
beats the champion's out-of-time predictions in a paired bootstrap with p < 0.05
(`MADDEN_PROMOTION_ALPHA`). Otherwise it stays registered as a `challenger` and the champion's model
keeps serving. The latest decision, AutoML picks, coverage and drift are at `GET /model/pipeline`.

Browse runs and the registry with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```

`MADDEN_MLFLOW_TRACKING_URI` can point training at any MLflow tracking server instead of the local
SQLite file.

**Drift gate.** Before scoring, each release's features are compared with the training releases of
the same kind (launch vs in-season) using the Population Stability Index, plus jumps in missingness.
If more than 35% of features shift majorly (PSI > 0.25; `MADDEN_DRIFT_MAX_SHARE`), `madden train`
stops with exit code 2. That usually means a broken feed or join, not football. `--allow-drift`
overrides it. The real releases sit at 13–29%, mostly from team-level features, which have only 32
distinct values per release.

**Interval calibration.** Coverage is measured honestly: fold k's 80% interval uses only the residuals
of folds before k. Intervals cover the **noise-filtered (empirical-Bayes shrunk) outcome**, the number
the player card shows as "actually delivered". Each family's width is its median error times one pooled
quantile, so small families don't get erratic widths. Out of time they cover **84%** of outcomes, and
the worst family 76–78%.

The first version covered the raw outcome and reached only 71% (52–55% for the worst families). Raw
error is dominated by how many snaps a player happens to get in the window: the 80th-percentile error
is 4.1 for the least reliable quarter of outcomes vs 1.5 for the most reliable. In-season releases
also leave only a few weeks to judge. Neither is known at forecast time, so the interval targets the
quantity the app actually compares against.

**Versioning.** `data/raw` is tracked by **DVC** (`data/raw.dvc`); add a remote with
`uv run dvc remote add -d storage <path-or-url>` and `uv run dvc push` to share it. The warehouse and
models are rebuilt from the raw data, and each run records three hashes: raw data (from the
provenance manifest), the training frame's content, and the feature list. Matching hashes mean
matching inputs, and the promotion gate refuses to compare models trained on different feature sets.

**CI.** GitHub Actions runs `ruff check`, `ruff format --check` and the unit tests on every pull
request into `master`/`main`. Integration tests need the real warehouse, so they're skipped there.

## Key findings

- **Madden's real edge is preseason.** Launch ratings add significant information beyond the previous
  season's production for QBs, pass rushers and receivers. In season, ratings mostly restate the box
  score: they correlate r = 0.35 with past weeks vs 0.17 with future weeks.
- **As a model input, Madden is close to redundant** once production, usage, draft capital and contract
  data are present (LightGBM 0.293 with vs 0.295 without). On its own it gets about 80% of the way to a
  production-only model.
- **The naive "QB rating vs EPA r = 0.75" is leakage.** The forward-looking equivalent ranges from 0.29
  to 0.58 by season.
- **Offensive line is where Madden adds the most, from a low base.** With public data reduced to
  on-field plus-minus, LightGBM reaches r 0.12 with Madden ratings vs 0.10 without, and the rating alone
  (0.11) beats production alone (0.07).
- **Measurement limits dominate some positions.** Running back efficiency and coverage stats barely
  stabilise within a season, so any rating "validation" there says more about the metric than about Madden.

## Limitations

- Three scored seasons is a small number of folds, so fold-to-fold variance is large. Treat model
  rankings within about ±0.03 r as ties.
- Two releases are launch snapshots and two are in-season, so the folds mix regimes.
- Impact metrics are box-score/EPA based and don't credit scheme, blocking or coverage that leaves no
  trace in public data.
- Intervals describe the noise-filtered outcome. A player's raw per-play rate over a short window can land well outside them.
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
  models/             estimators, AutoML (FLAML), rolling-origin evaluation, selection tests,
                      drift, versioning, MLflow tracking + registry, scoring
  api/                FastAPI service + Pydantic response schemas
  web/                web UI: Jinja2 templates, htmx fragments, Alpine.js, vendored static assets
  cli.py              Typer CLI
notebooks/            01 demographics · 02 rating validation · 03 position deep dives
                      04 draft & development · 05 roster value · 06 forward validation
tests/                unit, SQL, contract, API, web UI and (warehouse-gated) integration tests
```

## Development

```bash
uv sync                       # includes dev group
uv run pre-commit install
uv run ruff check src tests && uv run ruff format --check src tests
uv run mypy
uv run pytest                 # integration tests auto-skip without a built warehouse
```
