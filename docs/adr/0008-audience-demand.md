# Estimate current-film attention four weeks before release

Accepted for offline comparison only.

The [commercial strength index](0007-commercial-strength.md) characterizes a franchise using earlier films. An audience demand index describes the specific upcoming film at a fixed point in its campaign. It measures relative article readership. It cannot measure sentiment, purchases, market share or the probability of reaching a gross.

## Evidence contract

Start from the [screened forecast](0004-screened-research-forecast.md) without its previous readership adjustment. Use one reviewed identifier per title, with a pre-issue article link for each edition. Screen earlier exposure upstream. Require a complete English window and only use additional complete, matched windows. Each row represents one edition of a film. The 53 daily counts run from 84 through 32 days before first recorded release, allowing four days for publication ahead of the four-week issue. Missing counts invalidate the entire window. Language editions can overlap geographically.

Use only history from the development window. Each annual comparison uses films whose maturity precedes January 1 less 208 days. A future scoring batch contains only unlabelled features and never supplies peers. The caller must establish the issue date, frozen promotional forecast, screened article identities, campaign availability and predecessor eligibility. The offline module does not retrieve or certify them.

## Calculation

For each edition require 15 prior eligible films. Fit ridge regressions of log-one-plus median daily views, over the whole window and over its last 14 days. Center log forecast scale, year, English-language and follow-up indicators, animation, family, superhero and horror flags. Penalize the year coefficient by 32, genre indicators by 4 and other coefficients by 6. Compare each residual with earlier fitted residuals using midpoint percentiles. Average the two ranks per edition and take the median across supported editions. Require English support. An unscored film retains the baseline exactly. Report recent growth against the previous 28 days separately.

Compare the promotion forecast with a version giving equal log weight to the most recent eligible worldwide installment where available. Apply a fixed log adjustment of 0.005 per index point above or below 50. Compare both versions against controls without the adjustment and the existing screened model. Inspect errors on all titles, including fallbacks. Separate the contribution of the franchise baseline from that of attention. A quieter campaign can reflect a different audience mix. Require prospective validation before any change to serving or early estimates.

## Replay

Run `python -m scripts.demand_forecast INPUTS REFERENCE OUTPUT` with private files and a new private output directory. INPUTS contains the following files.

* `history.csv` contains the columns in `box_office.ml.demand.FILMS`, plus year, gross_usd and benchmark. The promo and benchmark columns are annual out-of-year USD forecasts before and after the existing traffic adjustment.
* `windows.csv` uses `WINDOWS`, with identification and window start dates, an edition code and complete daily counts.

REFERENCE is the frozen strength replay CSV with proxy cases. Keep real inputs, paired predictions, scores and run notes under ignored local storage.
