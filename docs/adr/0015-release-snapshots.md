# Keep dated release observations separate from forecasts

Accepted for offline research.

Release plans, ticket counts and attention change throughout a campaign. Reconstructing earlier expectations from a final opening footprint, current video counter or revised schedule would leak future information. Keep a separate local archive. Never use a later capture for an earlier issue.

Run `python -m scripts.track_releases ROOT` from the repository. This offline step creates a new UTC-stamped file in `ROOT/snapshots/`. Supply reviewed inputs in the ignored research area. Keep previous files and their source manifests. The writer takes the actual collection clock. It neither refreshes sources nor schedules work.

* Use one Wikidata film ID (`wiki`) per row in `watch.csv` and every summary, including explicit unknowns. Record title, English article, earliest opening, reference ID and article, prior opening and relationship. Review premiere and market differences before accepting a new clock.
* In `rollout/plans.csv` give each market its own date, evidence and source. An international announcement without a country may set a cutoff but contributes no country. In `rollout/summary.csv` keep the number of named markets separate from the number confirmed. A date does not establish an exclusive theatrical window.
* In `tickets/summary.csv` record presold tickets, capacity, shows and cinemas from a single source, footprint and instant per film. A second market can use `tickets/imported.csv`. Compute sell-through separately for each. Leave absent counts empty. Never infer purchases from blocked seats or presale share.
* In `attention/summary.csv` keep search indices, dated video readings and reported launch totals separate. Retain source and asof for every summary. A refreshed file may still contain older measurements.
* In `franchise/cache/` key English Wikimedia daily user pageviews by the SHA-256 of the request URL. Retain url, when, response sha and YYYYMMDD counts. Compare complete 42-day windows ending four days before capture and at equal distance from the reference opening. Prior median zero or incomplete coverage leaves the ratio unknown. Review page moves and broader franchise comparisons separately.

Historical research requires separately screened inputs available by issue time and the existing evaluation exclusions. Preserve the baseline on uncovered films. No change to serving, training features or the early slate follows from recording a snapshot.
