# Replay a forecast at each release date

Use this offline replay to compare historical training windows on the same films. Keep the [forward trial](forward.md) unchanged. [Capture prospective evidence](capture-slate.md) separately.

```sh
uv run --no-sync python -m scripts.rolling_forecast --out docs/internal/origins/replay
make verify ARGS=rolling
```

The command requires a fresh output directory. By default it reads three reviewed CSVs in `docs/internal`. Use `--root` for another local archive.

- `early/history.csv` supplies unique qid, year, gross_usd, missing, logb, animation, new_imdb_animation and eng. Optional known_on delays financial availability. The historical budget uses the existing log ratio to $40M.
- `franchise/lineage.csv` supplies qid, first_date and lineage_id. Blank lineages remain unlinked.
- `strength/catalog.csv` supplies qid and brand for grouped comparisons.

All amounts are nominal worldwide theatrical USD. Record scope exceptions in the private audit. Only use sources approved for research.

## Timing

Issue at 00:00 UTC 365, 182, 91, 56, 28, 14, 7 and 2 days before the earliest recorded opening. Require financial outcomes to have cleared 180 days and any later known_on date strictly before issue. Rebuild each training example's predecessors at its own lead. A date may represent a premiere or a year-only placeholder. The January 1 exclusion tests sensitivity. The replay simulates financial availability and assumes the reviewed links and static descriptors were known. It cannot certify exact preview times or reconstruct past data revisions.

Keep history through 2023. Score ordinary 2015–19 and 2022–23 releases together and separately. Report disruption years 2020–21 apart and weight their mature training observations by 0.25.

Optional `--recent panel.csv` adds retrospective scoring only. Supply qid, opening, brand, cohort (core or supplemental), gross_usd, prior_date, last_usd, previous_cost, cost, gap, observations, typical, growth and animation. Verify the complete donor history privately. Use a fixed prior, with cost equal to the historical budget proxy. Keep all 2026 labels provisional. None of these rows enter a fit or model selection.

## Reading the files

- `inputs.sha256` records source digests. `coverage.csv` includes exclusions by year and lead.
- `market.csv` benchmarks every archive target against the mature market median and a median matched by English language and animation. Below 20 matches it uses the market median.
- `predictions.csv` records predecessor dates, training counts and commercial follow-up forecasts. Fit the existing retention model on reported historical and previous budgets of at least $10M. At issue require a $10M median of up to three prior reported budgets. Never use the target budget. Compare expanding history, trailing 10 and 15 years, an eight-year half-life and an equal log-scale blend of expanding history with the previous gross. A fit with fewer than 20 examples falls back to the previous gross.
- `scores.csv` reports log RMSE and paired differences against the previous gross. The 95% limits resample whole brands 5,000 times. Also check median absolute percentage error, median signed bias, dollar MAE in millions, share within 25%, same-year ordering excluding ties and mean squared log loss differences after removing the three largest gains and losses. Use the matched slice for comparisons across dates. Repeated predictions for one film are dependent.

These comparisons carry no automatic promotion. An improvement after a data correction can come from changing the scoring labels alone. Measure that separately before fitting on any repaired archive.

## Comparing challengers

For earlier out-of-time examples call `evaluate(..., history_from=2000)`. These rows have cohort `history`. Fit any corrections from earlier, mature predictions at the same lead. Preserve the existing development population, even if a rule declines to adjust a film.

Use `box_office.ml.research_metrics.review` on a single development lead. Pass the original eligible ID set as `expected` before joining any evidence. Keep one gross per film across arms. Run separate comparisons against the frozen baseline, the previous research model and the model without each proposed input. Use `paired` separately for disruption and previously seen recent panels.

The screen requires at least 3% lower log RMSE, a negative upper bound on the paired brand bootstrap difference, no increase in mean absolute dollar error, and lower log RMSE after removing the three largest gains. Neither ordinary era may regress by more than 5%. These are research decision thresholds. Passing supports a prospective trial only. Keep the dated estimates and verify future outcomes independently before considering a public change.
