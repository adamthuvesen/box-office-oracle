# Screened four-week forecast

Run from the repo root after `make install-dev`. The inputs live in the private, ignored `docs/internal/screened/` directory. A fresh clone has synthetic tests only.

| Command | Effect |
|---|---|
| `make forecast` | Read `inputs.csv` and write `predictions.csv` with film ID, year and nominal worldwide USD. |
| `make forecast-check` | Recompute, compare ordered IDs, years and log estimates with `reference.csv`, then replace the output only on success. |
| `uv run --no-sync pytest tests/ml/test_screened.py` | Exercise both adjustments, timing, missingness and parity on synthetic films. |
| `make clean` | Clear local Python build outputs and caches while retaining private research and datasets. |

## Input contract

Each row represents one film. [The schema](../box_office/ml/screened.py) rejects extra fields, duplicate IDs and dates beyond the development window. Earlier rows warm up the campaign fit. The private preparation script records file hashes.

- `qid`, `release`, `mature` identify a film and its earliest recorded release and conservative date for historical eligibility. Dates are ISO calendar dates. Both fits use a strict cutoff 208 days before January 1 of the prediction year, allowing 28 days of lead time and 180 days for gross reporting.
- `anchor` and `static` are frozen out-of-year log forecasts. Campaign calibration uses the former. Predictions start from the latter, which incorporates cost, history and crew. `gross_usd` supplies earlier outcomes for calibration. It never selects which films receive predictions.
- `screened` authorizes dated evidence. `campaign` additionally requires complete context and promotion fields. Robust regressions with and without the promotion block isolate the campaign adjustment. Both stages give 2020 and 2021 a quarter of the usual weight.
- `traffic` is median log(1 + daily visits) from 84 through 32 days out. Leave it empty when unavailable. The peer fit weights earlier films by predicted scale, recency, English language (`eng`) and previous installments (`series`). Only deviations of at least a factor of two in visits plus one move the forecast.

The command replays historical folds. A new film needs its own upstream estimate and dated evidence. Reusing an old prediction for a new ID would invalidate the forecast. This local workflow leaves the approved registry and service unchanged.

## Forward inputs

For private scenarios call `forecast(history, upcoming=films)` with a separate frame. It must contain only rows dated after 2026 and must omit `gross_usd`, `anchor` and `mature`. Supply a new upstream `static` prediction per scenario. The function refuses IDs seen in history and never trains on other scenarios. If neither evidence block is available, set both flags to false, leave traffic and unused promotion fields empty, and supply the peer flags. The result is the base estimate converted to USD. It has a longer lead time than the four-week research comparisons.

## Before runtime is known

For a commercial franchise scenario, run `make forecast-early` after `make install-dev`. It refits locally, without network access, and writes `docs/internal/early/predictions.csv` with scenario ID and worldwide gross in nominal USD. The four-week replay and its outputs remain separate.

Supply three private CSV files under `docs/internal/early/`. The [exact column lists](../box_office/ml/early.py) are `HISTORY`, `SCENARIOS` and `PREVIOUS`. Neither the fit nor the prediction accepts runtime columns.

| File | One row per | Contents |
|---|---|---|
| `history.csv` | Historical film | Unique `qid`, engineered historical inputs through 2023, positive worldwide `gross_usd` and out-of-year log `anchor` for calibration. Leave the anchor blank for warm-up rows. Preserve the frozen training order for deterministic tree subsampling. |
| `films.csv` | Future scenario | Unique `qid`, `as_of`, `release` after 2026, `budget_usd` of at least $10M, genre, language, market and adaptation flags. Choose `proxy_qid` from the linked historical films to supply collaborator features. |
| `predecessors.csv` | Scenario and earlier installment | Scenario `qid`, distinct `prior_id`, release date through the scenario date, optionally `budget_usd` and `worldwide_usd`. Use blanks for unknown amounts. At least one earlier film needs a scoped worldwide gross. After 2023 only dates and identifiers are allowed. |

Use ISO calendar dates. Supply only information available at the scenario date. A calendar entry changes the installment count and time gap even if its financial fields are blank. Gross history then uses the latest available worldwide value. For a cost sensitivity analysis, give each scenario its own ID and repeat its predecessor links.

The estimate is conditional on the supplied budget and collaborator proxy. It omits the four-week campaign and readership adjustments. A fresh clone can run `uv run --no-sync pytest tests/ml/test_early.py` with synthetic fixtures.

## Reviewed franchise comparison

Run `python -m scripts.franchise_forecast` in the locked training environment. This separate local research command reads the early files above and the existing early predictions for a parity check. It requires the following additional private inputs in `docs/internal/franchise/`.

| File | Review contract |
|---|---|
| `lineage.csv` | One row per historical `qid` with `first_date` and a reviewed `lineage_id`. Leave the latter blank for films without a supported connection. Never omit a film. |
| `routing.csv` | One row per forward scenario with `qid`, `lineage_id` and `basis`. Use `series` for direct histories or `proxy` for explicitly borrowed histories. |
| `supplements.csv` | Approved forward-only additions with `lineage_id`, `prior_id`, `release`, `budget_usd` and `worldwide_usd`. Leave both financial fields blank beyond the development window. Every scenario must supply exactly the reviewed historical members plus the matching additions. |
| `folds.csv` | Archived annual fits with `year`, exclusive `before` date, `train` row count, `trees` and `kernel` penalty. Use the original release order and the full development window. |

Review identity independently of box office. Studio, anthology, shared characters and release order alone do not establish a connection. Split independent adaptations, reboots and spin-offs. Document a borrowed history when no direct series is available. Post-window releases may establish chronology but cannot contribute receipts. Re-review new films instead of joining on names.

The command writes `link-audit.csv`, `scenarios.csv`, `replay.csv`, `metrics.csv` and `INPUTS.sha256` in the franchise directory. Verify the input fingerprint from `docs/internal/`. The comparison preserves the original and corrected general estimates alongside the specialist. In the replay, `unseen` removes the test lineage from specialist fitting while retaining its pre-existing receipts as inputs. `last_usd` repeats the latest measured gross. The signed log RMSE comparison bounds resample whole lineages and describe the error difference between methods. They do not describe the range of likely ticket sales for a film.

See [the research decision](adr/0006-reviewed-franchise-retention.md) for exclusions and timing. Run `pytest tests/ml/test_franchise.py tests/ml/test_early.py` on synthetic data without the private files.

## Commercial strength comparison

Run `python -m scripts.strength_forecast` after the reviewed franchise comparison in the same environment. Preserve the earlier reference outputs. The comparison verifies the reconstructed retention predictions before scoring the two variants. It reads four additional local files from `docs/internal/strength/`.

* Supply `catalog.csv`, `upcoming.csv` and `additional.csv` with columns `qid,series,brand,umbrella`. Include every historical ID, every scenario ID and every measured forward-only supplemental ID respectively. Leave all three labels blank for an unsupported historical row. See the [hierarchy and index rules](adr/0007-commercial-strength.md).
* Supply `signals.csv` with one row per historical film and columns `qid,us_tag,traffic`. Use a scoped positive US-tagged receipt up to the worldwide figure and previously screened log article traffic for that earlier film. Leave missing values blank.

Open `docs/internal/strength/index.html` locally. Its searchable views include overall brand ratings and disjoint scenario evidence. The command writes ratings by issue year, inputs by film, paired predictions, scenario estimates, metrics and input fingerprints alongside it. The comparison columns for lower and upper bounds describe the resampled change in log RMSE relative to each comparator. They do not measure forecast uncertainty for an individual title. Run `pytest tests/ml/test_strength.py` for synthetic checks.
