# Test commercial strength at three levels

Status: accepted for offline comparison

Earlier worldwide receipts already influence the [retention model](0006-reviewed-franchise-retention.md). To measure incremental predictive value, hold its historical cases, estimator, penalty, budget assumptions and financial eligibility fixed. First add prior series strength. Then add prior momentum, strength of other runs of the brand, strength of other brands in the umbrella, and an indicator for a new run with measured sibling history.

## Identity

Assign one primary story path per covered film. Separate reboots, spin-offs and format changes from direct sequels. An umbrella means shared IP and can span continuities. Assign a crossover to one reviewed path. Titles, production companies, matching credits and broad source tags alone cannot establish one. Explicitly leave unsupported rows blank. Require coverage for every previously reviewed lineage member and every new scenario. The comparison retains the earlier model's cost and gross proxies, including explicit borrowed histories. A lack of measured history in one run does not imply lack of audience awareness.

For each historical prediction limit every level, including the comparison population, to releases before January 1 less 208 days. A standalone rating describes the whole group. When assembling predictors, remove the direct series from the brand and remove that entire brand from its umbrella. The direct score can correlate with earlier gross terms in the retention model. A separate ablation measures its incremental value.

## Index

Within the archive, rank each release against eligible observations in its own release year and preceding six years. Require at least five observations for each rank. Use midpoint percentiles on a 0–100 scale. This adjusts for changes in the covered sample without claiming to measure inflation or global market share.

| Component | Weight | Measure |
|---|---:|---|
| Power | 30% | Mean worldwide gross percentile |
| Consistency | 15% | 100 less twice the population standard deviation of gross percentiles |
| Momentum | 15% | 50 plus the average of up to two latest changes in percentile points |
| Prior attention | 15% | Mean rank of archived article traffic before earlier releases |
| Longevity | 10% | Ten points per year separating first and latest measured release |
| Reach | 10% | Mean rank of worldwide gross divided by US-tagged gross where both are eligible |
| Resilience | 5% | 100 less the largest decline in gross percentile points |

Clip components to 0–100. Shrink each toward 50 with weight n / (n + 0.5), using observed counts for power, attention and reach, available changes for momentum and release count minus one for the other components. Absent components contribute 50. Entirely unmeasured groups remain unrated and receive neutral model inputs. A US-tagged amount can differ from a domestic box office total. Prior traffic cannot measure current interest. The index is descriptive. Its fixed weights are hypotheses and the regression learns predictive coefficients separately in every training fold.

## Decision rule

Compare paired log RMSE and median absolute percentage error against both retention and repeat-last on the original proxy cohort. Resample whole brands together. Exclude each test brand from regression fitting as an additional diagnostic while retaining measured history in the inputs. Keep the experiment offline pending stronger validation on both metrics. No automatic changes to the slate or service.
