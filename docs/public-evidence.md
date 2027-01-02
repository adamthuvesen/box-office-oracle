# Public collection rehearsal

The [shadow collector](../scripts/public_evidence.py) runs separately from official observations. It can neither issue a forecast nor create a missed observation. There is no scheduled invocation or cloud integration. Keep the existing jobs and [frozen trial](forward.md) independent.

## Minimum bundle

Allow only `scripts/public_evidence.py`, `box_office/__init__.py`, `box_office/ingestion/__init__.py`, `box_office/ingestion/calendar_2027.py` and `box_office/ingestion/wikimedia_pageviews.py`. Use Python 3.14, the locked requests and Pydantic dependency trees and system timezone data. Pin the reviewed code and dependency hashes before packaging. Use a separate empty working directory, without repository secrets, netrc, model artifacts, private files or sibling checkouts. Retain the identifying Wikimedia user agent, request pacing and source revisions. Respect [Wikimedia API policy](https://foundation.wikimedia.org/wiki/Policy:Wikimedia_Foundation_API_Usage_Guidelines) and source licenses.

For daily and stage slots only, independently prepare a reviewed list of public facts. Never export a ledger, a watch file or forecast configuration. Obtain approval before transferring even a curated list of article pairs. This synthetic shape illustrates the contract.

```json
{"Q1":{"opening":"2027-05-10","articles":{"en":"Example","es":"Ejemplo"},"reference":"Earlier example","prior_opening":"2023-05-01"}}
```

Use a distinct film QID per item. Include the earliest reviewed theatrical opening, English article, optional es/fr/ja/zh article titles and the earlier English title and opening. Where the earliest exact Wikidata statement falls later than the reviewed opening, supply its reviewed date as `listed`. Changed links, earlier releases, missing dates and possible postponement require review. The calendar slot requires no roster.

## One command, separate observation times

Run offline tests from the complete checkout.

```sh
.venv/bin/python -m pytest -q tests/scripts/test_public_evidence.py tests/ingestion/test_calendar_2027.py
```

The portable CLI accepts two modes. For an unscheduled public sample specify `--slot preflight`. This uses daily windows and records a null target in its own directory. A scheduled run should specify its intended UTC date with `--on YYYY-MM-DD` to reject a delayed execution on another day. Only explicit collection uses the network. Substitute an isolated output directory and approved roster. For verification, specify the UTC day of an existing receipt.

```sh
python -m scripts.public_evidence --root "$OUT" --roster "$PUBLIC_ROSTER" --slot daily --collect
python -m scripts.public_evidence --root "$OUT" --roster "$PUBLIC_ROSTER" --slot daily --verify "$UTC_DAY"
```

An eventual dispatcher can invoke this command in three short runs in Europe/Stockholm. Retain each original start and end date. Omitting `--slot` checks every opened slot on that UTC day, so a later run can retry missing receipts. Do not use one late invocation as a substitute for the original observation times.

| Slot | Eligible observations | Work that stays local |
| --- | --- | --- |
| daily at 18:00 | Wikidata identity and exact dates. English readership through the capture day minus four days. Match the predecessor at equal distance from opening. | Private watch and release feeds, French screenings and identity crosswalk, change review, baseline, ratios and final prospective snapshot |
| calendar at 19:30 | Dated national listings and normalized film metadata from Wikipedia and Wikidata | [Reviewed additions](release-calendar.md), prior journal, all historical inputs, scoring, ranking and app exports |
| stage at 21:00 | Fresh identity and multilingual readership only on the UTC day immediately before a 28, 14, 7 or 2 day deadline | [Tracking review](forecast-stages.md), financial revisions, peer ranks, model decisions, events and app publication |

The 28-day stage window ends **three** days before the observation day. Other stage windows end four days before it. Each requires 42 daily user counts. Daily checkpoint flags cover 365, 182, 91, 56, 28, 14, 7 and 2 days. Never share a cached receipt across slots. A reference before archive coverage has no request. A valid partial series or HTTP 404 records a terminal unknown for that window. Its counts are null. Transport errors remain retryable. Absence never means zero.

## Recovery

Each slot owns `public-evidence-v2/YYYY-MM-DD/SLOT/`. Daily, preflight and stage slots pin the requested cohort in `manifest.json`. Each active QID has an independent directory. Calendar has one directory for all listings. Each receipt binds its key, UTC time, roster digest and normalized evidence. A local atomic create prevents overwrite. Each `complete.json` pins the expected receipts, missing reasons, status and checkpoint flags for its unit. Verify the marker and receipts together. A marker with `status` of `unknown` attests to a missing measurement. It cannot supply a usable reading. A failed film leaves no valid completion for that film. Other films can finish independently, and the command returns nonzero until every unit validates. Verification uses the original roster and checks the evidence offline. Do not derive readiness from a file count.

If a film fails, the remaining films and other slots may finish. Retry only on that UTC day. Completed receipts are reused, damaged or conflicting inputs fail closed, and a sealed slot with a missing file requires restoration. Preserve all genuine issue times. No live importer exists. In particular the frozen Delta trial has its own three-day windows before leads 182, 91, 56 and 28 and its own rules, receipts and outcomes. Keep that collector running separately.
