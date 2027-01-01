# Box Office Oracle

![License](https://img.shields.io/github/license/adamthuvesen/box-office-oracle) ![Python](https://img.shields.io/badge/python-3.14%2B-blue)

Box Office Oracle estimates a film’s worldwide box-office gross before it opens. How much does knowing the genre, cast or history of a franchise add to a prediction based on production budget alone?

The project takes that question from movie data to a working prediction service. A Prefect pipeline trains and evaluates an XGBoost model, registers it in SageMaker and makes approved versions available to AWS Lambda. A local Next.js app lets you explore past releases, compare predictions with actual grosses and try a film of your own.

## Local research forecast

For commercial sequels with unknown runtime, run `make forecast-early` with the [early forecast inputs](docs/screened-forecast.md#before-runtime-is-known).

Run `make forecast` with the private snapshot to reproduce the **screened four-week forecast**. Use `make forecast-check` to verify every prediction. [Inputs and limits](docs/screened-forecast.md) explain the archived base estimates and evidence rules. The registry and web service follow the separate v9 path below.

## How the pipeline works

Data collection runs separately from training. Once the source table is in Snowflake, [Prefect](box_office/orchestration/flows/ml_pipeline.py) coordinates staging, training and registration. [Terraform](infrastructure/terraform/) manages the AWS infrastructure.

1. **Build the catalog.** The [TMDB backfill](box_office/ingestion/tmdb_rich_backfill.py) collects film metadata, budgets and worldwide grosses. A [budget lookup](box_office/ingestion/wikipedia_budget_fill.py) uses IMDb IDs to find Wikipedia articles through Wikidata and fill gaps.
2. **Prepare the training data.** The loader writes to Snowflake’s `RAW` schema. [dbt](transformations/) builds `STAGING.STG_BOX_OFFICE`. The pipeline separates the confirmation years and uploads training rows and log-transformed revenue to S3.
3. **Train and evaluate.** SageMaker runs year-by-year validation in a custom training image. The final model records a fingerprint of its training data, including the row count, latest release date and content hash.
4. **Register and promote.** New packages enter SageMaker Model Registry pending approval. The registry phase checks the configured R² threshold (0.55 by default) before promoting a model.
5. **Serve predictions.** Lambda loads the latest approved package. The [loader](box_office/inference/app/model_loader.py) checks the schema version and verifies the artifact’s SHA-256 digest against registry metadata before deserialization. FastAPI and Mangum expose `POST /predict` for dollar estimates and `GET /model/info` for model details.

## What the model knows before release

Training and serving share a [scikit-learn pipeline](box_office/ml/feature_pipeline/) and a [versioned set of inputs](box_office/ml/feature_pipeline/constants.py). The pipeline selects 13 of 52 engineered features for the v9 model. They draw on three kinds of information.

- **Film and release details** include budget, runtime, release year, genre and budget interactions with horror and comedy.
- **Industry history** measures how often the lead actor and production company appear in the training data.
- **Franchise history** includes the film’s IP tier, whether it follows an earlier release and the logged gross of earlier films in the same TMDB collection.

The film’s own gross, ratings, votes and popularity stay out of the inputs. A [leakage test](tests/ml/test_feature_leakage_guard.py) checks for forbidden field names and near-perfect correlations with the target on synthetic data. A [parity test](tests/inference/test_train_serve_parity.py) checks that the training and serving paths agree.

## How forecasts are evaluated

The [backtest](box_office/ml/backtest.py) compares XGBoost with a regression on log budget. Each fold fits preprocessing and the model on earlier releases, then scores the next year. For example, the 2019 fold trains through 2018.

- **Comparison.** The [annual report](box_office/ml/backtest_report.py) compares R² on log revenue and in dollars, plus rank correlation. Median absolute percentage error shows the typical size of a model miss.
- **Time window.** The nine folds from 2015 through 2023 informed model selection. The [2024 and 2025 confirmation years](box_office/eval_windows.py) have already been used and are excluded from routine tuning.
- **Coverage.** The default TMDB backfill excludes films grossing less than $5 million worldwide. Performance on that sample cannot establish accuracy for smaller releases. The repository includes the evaluation code but omits the private dataset and run reports.

## Quick start

Run the training and serving paths on synthetic movies without AWS, Snowflake or TMDB credentials. From the repository root, use Python 3.14, uv, Node 24.22.3, pnpm and Make.

```bash
make web-install
make verify ARGS=all
```

The verifier installs the locked Python dependencies and works in a temporary copy. It checks local training, FastAPI predictions, web data export, forecast tracking and refusal of unapproved operations. It substitutes a local model for the registry download and leaves no catalog or model in your checkout.

- **For development**, run `make install-dev` and `make hooks` once per clone. Run `make check` for lint, types, import rules, fast tests and web checks.
- **For the full suite**, run `make slow` to include infrastructure checks, dbt parsing and the web build.

## Explore the web app

Run `pnpm --dir web dev --hostname 127.0.0.1` after `make web-install` to open the [overview](http://127.0.0.1:3000). Explore release charts, franchises, campaigns, the worldwide archive and the 2027 forecast dossiers. Each section uses an independent [local export](web/README.md#edition-data).

The screening room at `/screening-room` combines a WebGL view of budget versus gross, a searchable poster catalog, box-office statistics and a model report card. Open a movie to compare its estimate with its actual gross, or try the prediction form at `/predict`.

Follow the [web setup guide](web/README.md) to prepare the local catalog and trained artifacts. With those files and the web dependencies in place, run the following from the repository root.

```bash
make web-data
pnpm --dir web dev --hostname 127.0.0.1
```

Visit the [screening room](http://127.0.0.1:3000/screening-room). The form uses mock predictions unless both `INFERENCE_API_URL` and `INFERENCE_API_KEY` are set in `web/.env.local`.

## Run with private services

The cloud pipeline needs Snowflake key-pair authentication, AWS access, an S3 bucket and a [SageMaker training image](docs/training-image.md). Start with [the environment template](.env.example). TMDB collection also needs an API token.

- **Warehouse access.** Use `BOX_OFFICE_LOADER` for RAW loads and `DBT_RUNNER` for staging and the pipeline. Reserve `ACCOUNTADMIN` for administration.
- **Training.** The entry point is `uv run box-office-pipeline --environment dev`. Paid steps and production writes require explicit approval, even with the development environment selected.
- **Local API.** With access to an approved registry package and its S3 artifacts, start FastAPI with `uv run uvicorn box_office.inference.app.main:app --reload`.

## Data sources

[The Movie Database (TMDB)](https://www.themoviedb.org/) supplies movie metadata and revenue for the backfill. The [data quality rules](box_office/movie_data_quality.py) also reference public Box Office Mojo figures.

This product uses the TMDB API but is not endorsed or certified by TMDB.

## Documentation

- [Architecture](docs/architecture.md) traces the data flow, feature transformations, registry checks and scaling limits.
- [Agent guide](AGENTS.md) maps commands and enforced rules. [Forward forecasts](docs/forward.md) explains offline replay and reviewed updates.
- [Development guide](docs/development.md) covers local checks, Snowflake roles and approval requirements.
- [Script guide](scripts/README.md) explains how to prepare a training frame, fit locally and score the catalog.
- [Web app](web/README.md) walks through the screening room, data snapshots and live prediction setup.
- [Decision log](docs/adr/) records the reasoning behind key engineering choices.
