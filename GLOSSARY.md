# Box Office Oracle

Predicts worldwide box-office revenue for movies before release. This file fixes the names the code, the Snowflake tables, the Lambda API, and the web app share.

## Language

**Movie**:
One film in the dataset, keyed by `tmdb_id`. A row of the cleaned 1980-2026 parquet and of `STAGING.STG_BOX_OFFICE`.
_Avoid_: Film, title

**Release**:
The theatrical release of a movie, dated `RELEASE_DATE` (`RELEASE_YEAR` is the year). A movie has one release for the model. Time order of releases decides every train and test split.
_Avoid_: Premiere, launch

**Target**:
Worldwide gross in USD on the log scale, `log1p(gross)`. `to_log_target` and `from_log_target` in `box_office/ml/target.py` are the only converters.
_Avoid_: Label, revenue (as a model column)

**Prediction**:
The model's worldwide gross in USD for one movie, after `from_log_target`. The API returns it as a `PredictionResponse`.
_Avoid_: Forecast, estimate

## Model

**Feature contract**:
The 13 pre-release inputs the model reads, listed in `SELECTED_FEATURES` and versioned by `CURRENT_FEATURE_SCHEMA_VERSION` (now `"9"`, "v9"). The runtime refuses a model with another version. A feature change bumps the version and needs a retrain.
_Avoid_: Schema, feature set

**Model package**:
One registered model in SageMaker Model Registry: the artifact tarball, its SHA256 manifest, and the metadata (feature contract version, data fingerprint). Lambda loads the latest approved package.
_Avoid_: Model artifact, build

**Model version**:
The integer the registry assigns to a model package. `model_version` in the API response reports it. It is not the feature contract version.

**Data fingerprint**:
Row count, latest release date, and a content hash of the training frame (`DataFingerprint`). Stored in the model package metadata and returned by `/model/info`.
_Avoid_: Data version, snapshot

## Evaluation

**Iteration window**:
Eval years 2015-2023 (`START_EVAL_YEAR` to `ITERATION_END_YEAR` in `box_office/eval_windows.py`). All tuning, model selection, and CV score only these years, on the local and the cloud path.
_Avoid_: Dev set, validation set

**Confirmation set**:
Release years 2024-2025 (`CONFIRMATION_YEARS`). It is spent: no tuning or CV scores it, and the cloud split keeps it out of training. Only a deliberate holdout-burning run may touch it.
_Avoid_: Test set, holdout (the code uses "holdout" only for the burning flag)

## Features

**IP tier**:
`IP_TIER`, an ordinal 1-5 for how pre-sold the property was on the release date. 5 means no pre-sold IP and 4 means a nominal one. Built only from facts known before release (`box_office/ip_classification.py`).
_Avoid_: IP score, franchise score

**Collection**:
A TMDB collection: the group of movies TMDB links by `collection_id`. The code uses it as the franchise. `PRIOR_FRANCHISE_GROSS_LOG` and `IS_FRANCHISE_FOLLOWUP` count only strictly earlier releases in the collection.
_Avoid_: Series, franchise (use "franchise" only in feature names)

**Genre vocabulary**:
The 15 genres in `GENRE_VOCABULARY` (`box_office/ml/feature_pipeline/constants.py`). The web once listed 17 (it added History and Music); the web now reads the genres from the generated predict contract.

**Super-genre**:
A named combination of genres, such as `SciFi_Blockbuster`, from `_SUPER_GENRE_RULES`. The model reads it as `SUPER_GENRE_ENCODED`.
_Avoid_: Genre group

**Early franchise forecast**
A local estimate of worldwide theatrical gross for a sequel with a budget scenario and an unknown runtime. The fit ignores duration and uses only available predecessor receipts. See [the decision](docs/adr/0005-early-franchise-forecast.md).

**Screened four-week forecast**
The local worldwide forecast that adjusts a historical base estimate using eligible campaign evidence and readership relative to earlier comparable films. See [the input contract](docs/screened-forecast.md).

## Name drift (code not renamed)

- Gross: `worldwide_gross` (lowercase) and `WORLDWIDE_GROSS` (training frame) name the same quantity. `gross_usd` is the same quantity as a parameter in `target.py`.
- Version: `feature_schema_version` and `FeatureSchemaVersionMismatch` mean the feature contract version. `model_version` means the registry version.

**Reviewed lineage**
An explicitly approved group of related releases in the offline early comparison. Each historical film has one group or an explicit blank. Forward scenarios flag borrowed histories.

**Franchise retention**
The change in log worldwide theatrical gross relative to the most recent eligible measured installment. The [local comparison](docs/adr/0006-reviewed-franchise-retention.md) estimates this change across reviewed lineages.

**Commercial strength index**
A 0–100 summary of earlier box office, stability, attention and geographic evidence for a reviewed group. The index varies by issue date and shrinks toward 50 for sparse data. See [the comparison](docs/adr/0007-commercial-strength.md).

**Series, brand and umbrella**
In the offline strength study the series identifies a specific narrative run, the brand connects related runs and the optional umbrella groups broader intellectual property. A film has one primary path. A shared production studio does not establish a connection.

**Audience demand index**
The [four-week research score](docs/adr/0008-audience-demand.md) for a film's sustained article readership relative to earlier releases after accounting for forecast scale, year, language, sequel status and genre. The scale runs from 0 to 100. Insufficient evidence leaves it unrated.

**Search interest**
The [within-chart comparison](docs/adr/0009-search-interest.md) of daily Google Trends medians for the latest two weeks and preceding four weeks. Web and YouTube searches use separate scales. Low readings leave the change unreported.

**Reference age**
The difference in release years between a follow-up and its latest eligible measured worldwide gross. [Anchored forecasts](docs/adr/0010-anchored-forecasts.md) test whether this age changes the weight of historical evidence. Some intervening releases have no eligible gross.

**Predecessor readership**
The [four-week study](docs/adr/0011-franchise-carryover.md) measures sustained attention to the last eligible film before the next release. It uses early daily English Wikipedia article views relative to the predecessor's gross. Missing readings provide no evidence for a discount.

**Forecast path**
The [four-week research router](docs/adr/0012-forecast-paths.md) selects or blends estimates using available series history, strength and budget evidence. Each row retains the chosen path and the weight given to the direct specialist.

**Specialist adjustment**
An [archived four-week comparison](docs/adr/0013-four-week-specialists.md) that refines the estimate within a film’s existing forecast path. The full proposal, bounded step and gradual budget weighting are separate experimental forecasts.

**Four-week signal pool**
An [archived comparison](docs/adr/0014-four-week-signals.md) of adjustments for release plans, audience interest, franchise links and production cost or promotion evidence. The pool averages active corrections to the same forecast on the log scale. Unobserved and neutral adjustments abstain.

**Release snapshot**
A [dated research record](docs/adr/0015-release-snapshots.md) of what was observed for upcoming films. Each source retains its own measurement date. The time of collection is the earliest time the snapshot can be used in a prospective test.

**Release relationship**
The [offline review](docs/adr/0016-release-relationships.md) of how one release follows another. Its primary label is direct sequel, spin-off, reboot, legacy sequel, crossover or live-action adaptation. Secondary labels preserve overlap. An origin or unresolved title receives no adjustment. A relationship alone does not establish an eligible financial comparison.

**Direct momentum**
A [research adjustment](docs/adr/0017-continuation-comparisons.md) based on the change in worldwide theatrical gross between two earlier releases. Both the upcoming film and its predecessor require a verified direct link. A gap in that chain leaves this adjustment inactive.

**Breakout and collapse**
[Research outcomes](docs/adr/0018-forecast-tails.md) relative to an early worldwide forecast. A breakout earns at least 1.5 times the forecast. A collapse earns at most two thirds. Neither term indicates profitability.

## Edition

**Reported revenue** is the local TMDB catalog amount in nominal USD for a listed movie. The release charts group that amount by release year. Its geographic scope is unconfirmed.

**Worldwide archive** uses only recorded historical totals with explicit worldwide scope in nominal USD. Rankings and franchise sums in Edition cover listed movies only.

**Genre charts** rank genres by the median receipts of listed titles in one archive and selected release years. Each film contributes once to every genre listed for it. These groupings use archive labels independently of the model vocabulary.

**Early challenger** is the saved pre-release research run that excludes runtime and holds the reference team fixed as the budget varies. The **original research** snapshot preserves the original 2027 research with its original runtime treatment and team scenarios. Both omit the screened four-week adjustments.

**Scenario span** covers the minimum and maximum nominal worldwide grosses across the saved assumptions for one movie in one snapshot. It carries no probability. Budget choices leave the current forecast and its rank unchanged.

**Release calendar**
The broader set of dated releases in Edition. A [calendar estimate](docs/adr/0023-release-calendar.md) is an early worldwide estimate. A listing may remain unranked until its identity, theatrical date and supporting evidence are adequate.

**Forecast stage**
The [current worldwide estimate](docs/adr/0022-forecast-stages.md) starts with Early financial evidence. Campaign adds sustained attention and Final can incorporate revisions to opening projections. With comparable opening projections, the final model uses the original financial estimate plus tracking and readership. Otherwise the franchise specialist remains active where supported. The latest issued estimate determines the research preview rank. Default rankings retain the saved snapshot. Each issue remains available for evaluation.

**Relative readership**
The ratio of median daily English Wikipedia user views for two films at the same lead before their respective first tracked openings. See [the edition data boundaries](docs/adr/0020-edition-evidence.md).

**Close race**
Two unrounded central worldwide estimates less than 25% apart, measured from the smaller estimate. This descriptive comparison is pairwise. It conveys no probability of a win.

**Readership trial**
A separately recorded experimental estimate using sustained English Wikipedia readership before the first monitored opening. It leaves the early forecast and the screened four-week model unchanged.

**Rolling origin**
A [historical forecast date](docs/adr/0021-rolling-origins.md) set a fixed number of days before each film's recorded opening. The eligible history can grow between releases in the same year.
