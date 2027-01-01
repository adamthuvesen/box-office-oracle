# 0013 · Test specialist adjustments with fixed routing

Archived. See [the retirement decision and replay instructions](0019-retiring-experiments.md).

## Decision

Keep these adjustments in an offline comparison alongside the [previous router](0012-forecast-paths.md). Use one forecast per film and the same issue date and nominal worldwide theatrical target for every candidate. A frozen formula means the choice was recorded before running that particular comparison on newer releases. The archive has already been used for model selection.

## Inputs by path

Use the previous router's path and point estimate as policy, plus the screened benchmark. All expert estimates must be generated out of year. Match by film ID and reject duplicates before combining. Use the existing shared log target transform.

- **Direct.** Start with the unblended four-week era estimate. If the sole measured film earned more than five times its budget, discount part of the excess. For references under a decade old also use prior growth, distance below the historical peak and installment count. This is a hypothesis about persistence of demand. A gross-to-budget ratio does not measure profit.
- **Linked.** Use the English readership index and the log-one-plus count of language links at the issue date. Missing signals abstain. A language edition cannot establish a theatrical booking.
- **General.** The upstream channel estimate includes a regional correction from earlier errors and a reduction for corroborated streaming and digital release evidence. Adjust it for director and studio scale relative to actors and production cost. A missing series history does not prove original intellectual property.
- **Low budget.** Pool two robust regressions on earlier films, one for gross relative to cost and one for the residual of an archived estimate. Only raise the pool for simultaneously strong readership and language coverage. Budget is a scale proxy and does not establish independent ownership.
- **Unknown budget.** The upstream blend uses three trial production costs from a historical tree ensemble. Keep the missingness flag. Test an additional readership and language-coverage adjustment. Artificially hidden budgets provide a separate diagnostic.

## Follow-up controls

Compare a bounded half-step with a gradual transition to the full adjustments between $60M and $120M. Below this range the latter uses the bounded step for series and related films, the screened reference for general non-adaptations, a half step for adaptations, only partial attention for missing costs, and the previous low-budget forecast. Above the range it uses the full proposal. The transition is an exploratory test chosen after reviewing newer outcomes. It is not a probability of model correctness.

Preserve absent measurements, timing restrictions and fallback rows. Retrospective cost and credit availability, changing film coverage and delayed receipts can shift results. Require prospective tests with dated inputs before adoption.
