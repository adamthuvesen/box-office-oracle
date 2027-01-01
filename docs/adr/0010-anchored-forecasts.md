# 0010 · Test the age of a franchise reference

## Decision

Keep a separate offline experiment for series follow-ups. A previous film's gross is a strong starting estimate. Its relevance can change with the time since that gross was measured. Sparse worldwide histories can make a recently active series look dormant. Missing installments and side stories make this especially risky.

## Method

The [retention](0006-reviewed-franchise-retention.md) and [commercial strength](0007-commercial-strength.md) studies supply frozen annual predictions, using only eligible earlier installments. Work in the shared log target scale. Give the previous measured worldwide gross half the weight, the retention model one quarter and the hierarchy one quarter. Compare this blend with and without a reference-age adjustment. Also test the adjustment alone and an equal blend of retention and the last gross.

Measure age in release years. Apply no age shift through year four. For each additional year subtract 0.15 log units, capped at 0.25, tapering this deduction to zero between years eight and ten. Add 0.08 log units per year after ten, capped at one. This is an exploratory curve chosen after examining development films. It does not establish a causal effect of a hiatus or account for inflation directly.

For the separate [four-week study](0008-audience-demand.md), change only the half-weight previous gross in the readership blend. The primary test adds half the age shift. Secondary tests substitute the entire new early forecast for the previous gross, either universally or only when the reference is older than four years.

## Checks and boundaries

Run `python -m scripts.anchor_forecast STRENGTH DEMAND OUTPUT` with the strength study directory containing its original checksums, the demand directory containing history.csv and windows.csv, and a fresh private destination. The replay verifies the frozen exports and regenerates the four-week reference. Annual tests use the development window only. Pair each method on the same IDs and distinguish the proxy budget from reported production spending. Inspect the recent slice, larger proxy budgets, animation, disruption years, age groups, removal of the three largest improvements and symmetric trimming. Resampling whole brands describes sampling variability conditional on the chosen recipe. It cannot correct for experimentation.

Forward scenarios preserve the saved cost grid and the latest eligible worldwide reference. They have no calibrated probability. Keep forecasts, results and study notes under ignored local storage. Neither the served model nor the default early slate changes.
