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
