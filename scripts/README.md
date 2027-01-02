# scripts/

Entry points invoked as `uv run python scripts/<name>.py`. They stay flat because tests import them as the `scripts` package; this table says what each one is for.

## Local research

`make forecast-early` fits an early franchise forecast. Both that command and `make forecast` run [screened_forecast.py](screened_forecast.py) offline. [Input contract](../docs/screened-forecast.md) · [Decision](../docs/adr/0004-screened-research-forecast.md)

Run research commands from the repository root with `uv run --no-sync python -m scripts.<module>`. Keep source files and reported metrics in `docs/internal/`.

| Module | Purpose |
| --- | --- |
| `franchise_forecast.py` | Rebuild [reviewed histories](../docs/adr/0006-reviewed-franchise-retention.md) and compare early estimates |
| `strength_forecast.py` | Compare [series, brand and umbrella estimates](../docs/adr/0007-commercial-strength.md) against that replay |
| `demand_forecast.py` | Replay [current-film attention](../docs/adr/0008-audience-demand.md) against frozen research forecasts |
| `search_replay.py` | Compare [web and YouTube search](../docs/adr/0009-search-interest.md) against fixed research forecasts |
| `anchor_forecast.py` | Replay [anchored follow-up estimates](../docs/adr/0010-anchored-forecasts.md) separately from four-week updates |
| `track_releases.py` | Preserve a [release snapshot](../docs/adr/0015-release-snapshots.md) from dated local sources |
| `screen_worldwide.py` | Screen worldwide totals for conflicting evidence |
| `rolling_forecast.py` | [Replay eight forecast dates](../docs/rolling-forecast.md) with mature histories |
| `public_evidence.py` | [Rehearse public-only collection and offline verification](../docs/public-evidence.md) in an isolated directory |
| `capture_slate.py` | [Capture dated evidence](../docs/capture-slate.md) for active films before opening |
| `forward.py` | [Replay the forecast ledger](../docs/forward.md), capture a reviewed checkpoint or record a verified outcome |
| `release_calendar.py` | [Discover 2027 releases and issue early estimates](../docs/release-calendar.md) outside the featured slate |
| `stages.py` | [Record and replay current forecasts](../docs/forecast-stages.md) using reviewed financial revisions, readership and domestic tracking |
| `forecast_checkpoints.py` | Calculate independent readership trials from dated local evidence |
| `forecast_ledger.py` | Enforce issue windows, preserve original entries and validate reviewed outcomes |

Use [shared paired metrics](../box_office/ml/research_metrics.py) for brand or lineage comparisons. See [retired experiments](../docs/adr/0019-retiring-experiments.md) for historical replays.

## Dataset pipeline (local canonical dataset → training frame)

Roughly in dependency order. Commands that spend money or write to production refuse without the approval flag; see [docs/development.md](../docs/development.md).

| Script                        | Purpose                                                          |
| ----------------------------- | ---------------------------------------------------------------- |
| `clean_movie_source_data.py`  | Apply curated source-data cleanup to the generated local dataset |
| `refetch_collections.py`      | Refetch TMDB collection links for the cleaned source             |
| `materialize_collections.py`  | Add collection id/name columns to the canonical dataset          |
| `classify_ip.py`              | CLI wrapper for movie IP classification                          |
| `prepare_training_frame.py`   | Build the local training frame from the rich backfill            |

## Training, evaluation, registry

| Script                        | Purpose                                                             |
| ----------------------------- | ------------------------------------------------------------------- |
| `train_local.py`              | Local training driver (offline CV + final fit)                      |
| `evaluate_local_retrain.py`   | Leakage-free CV evaluation of the local retrain                     |
| `register_local_model.py`     | Register the locally-trained model in the SageMaker Model Registry  |

## Snowflake administration (sanctioned write path)

| Script                       | Purpose                                                          |
| ---------------------------- | ---------------------------------------------------------------- |
| `load_dataset_to_snowflake.py` | Replace the production RAW dataset with the local parquet      |
| `apply_snowflake_grants.py`  | Apply `snowflake_role_grants.sql` as ACCOUNTADMIN (idempotent)   |
| `snowflake_role_grants.sql`  | Role/permission reconciliation SQL, applied by the script above  |

## Web app data

| Script               | Purpose                                              |
| -------------------- | ---------------------------------------------------- |
| `score_all_movies.py` | Predict every movie in the dataset for the web app  |
| `export_web_data.py` | Write JSON snapshots to `web/data/` (gitignored)     |

Both run via `make web-data`.

## Contract and tooling

| Script                      | Purpose                                                                   |
| --------------------------- | ------------------------------------------------------------------------- |
| `generate_web_contract.py`  | Write the web predict contract from the Python models (`make fix` runs it) |
| `check.sh`                  | The fast gate behind `make check`                                         |
| `slow.sh`                   | The slow lanes behind `make slow`                                         |
| `check_boundaries.sh`       | Run the import contracts                                                  |
| `lint_infra.sh`             | Run the pinned actionlint and checkov policies                            |
| `build_training_image.sh`   | Build and push the SageMaker training image (refuses without approval; [docs/training-image.md](../docs/training-image.md)) |
| `no_emoji_in_logs.py`       | Pre-commit hook: reject emoji in `logger.*` / `print()`                   |
