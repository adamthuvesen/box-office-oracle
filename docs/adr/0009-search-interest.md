# 0009 · Separate search interest from gross estimates

Use public Google Trends comparison CSVs offline. Search measures relative interest in a term, with no evidence about sentiment, trailer views or ticket purchases. Each chart has a separate scale. Compare windows within a chart. Never pool raw levels across properties, batches or films. Label YouTube Search explicitly.

## Protocol

Freeze the queries and dates before collecting historical charts. Each worldwide, all-category comparison has up to four terms plus “movie trailers” as a reference. Download Web Search and YouTube Search separately, checking property at collection because CSV headers omit it. Reject incomplete dates, swapped query order, changed files and mismatched cohorts. The 42 days end 32 to 88 days before the first recorded release. This leaves at least four days before a four-week forecast. Current-film charts are descriptive only. Historical Trends samples were retrieved retrospectively and can change.

Map censored values under one to 0.5. Divide the median of the final 14 days by the median of the previous 28. Abstain if either median is below two. Scale each log ratio by 0.12 and cap at ±0.12. Average the two shifts only if both are measurable. Compare single properties, the paired change and a same-direction requirement. Apply to fixed out-of-year predictions. Missing evidence leaves the baseline unchanged. The secondary annual ridge check uses at least eight mature earlier observations, a penalty of eight, capped log ratios and no intercept. Bound its total adjustment identically.

Use the [audience study](0008-audience-demand.md) non-pandemic iteration panel, with paired forecasts and re-sampling by brand. Preserve all fallback rows. Check each release era, fresher data, large budgets, animation, later worldwide references and symmetric trimming of the three largest gains and losses. Treat secondary comparisons as exploratory. No serving changes.

## Reproduction

Run `python -m scripts.search_replay FOLDER CASES OUTPUT` with private paths and a new output directory.

* FOLDER holds PROTOCOL.md and plan.json, pinned by lock.sha256. Each plan group has start and end dates, a live flag, ordered items (name and search term pairs), and web and youtube comparison URLs. Pin exports/{zero-based group}-{web or youtube}.csv in downloads.sha256.
* CASES is the paired audience CSV with qid, name, year, release, mature, brand, cost, animated, rated, gross_usd, optional later values in worldwide and USD forecasts in candidate, repeat_pool, promo and benchmark. Only rated historical titles receive searches.
* OUTPUT contains a descriptive interest.json for the slate, paired.csv and results.csv. Keep all three in ignored local storage.
