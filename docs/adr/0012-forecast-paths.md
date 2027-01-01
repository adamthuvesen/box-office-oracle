# 0012 · Compare forecast paths four weeks before opening

## Decision

Use an offline router to compare experts at a common horizon. Every input forecast must be for the same film, cutoff and nominal worldwide theatrical target. Preserve the [screened model](0004-screened-research-forecast.md) as the reference and fallback. Keep early scenarios and live forecasts separate.

## Evidence order

1. With an eligible measured predecessor and a [series forecast](0011-franchise-carryover.md), blend that forecast with the screened estimate on the shared log scale. Direct strength has priority over parent brand and umbrella. More measured releases and a newer reference increase the specialist weight.
2. With only related history or an unavailable direct expert, use the general campaign forecast adjusted for sustained readership and growth. A shared brand does not transfer a sibling film’s gross.
3. For other films with an unknown budget, average the screened and unknown-cost tree estimates on the log scale. The tree emphasizes earlier films with missing budgets and retains the screened forecast’s adjustment to its upstream anchor. Missing cost is a distinct state. If the tree is unavailable, preserve the screened forecast.
4. For other known budgets, start with the general readership estimate. Taper it continuously below $10M with a bounded log deduction. If no general estimate is available, retain the screened forecast.

## Evaluation

Use only earlier measured evidence for routing. Future series creation must not label a first entry at prediction time. Use annual out-of-year predictions, the 208-day embargo for the new expert and a separate disruption stress slice. A retrospective cost may be missing or revised at forecast time. This limits conclusions about live routing. Evaluate all films including unknown costs and extreme misses, compare each route with a simpler fallback and report performance by release cohort. No automatic promotion.
