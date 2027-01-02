# Refresh the 2027 calendar

The calendar is visible only with `ORACLE_RESEARCH_PREVIEW=1` on a local server. Run from the local checkout with the private research archives available. The [calendar model](adr/0023-release-calendar.md) reads the featured IDs from `docs/internal/forward/start.json`, reviewed history under `docs/internal/{early,franchise,strength}`, the worldwide export, and checksummed credits under `../box-office-oracle-gate-zero/docs/internal/atlas` (override with `--atlas`).

```sh
.venv/bin/python -m scripts.release_calendar --collect
.venv/bin/python -m scripts.release_calendar
```

The first command reads dated opening tables on English Wikipedia and enriches article matches with Wikidata and film articles. National lists may be incomplete and may include streaming titles. Market indicates the calendar used, not necessarily the earliest worldwide opening. Production country is a separate input. The second command replays the last successful journal entry offline. Both write the private `web/data/calendar-2027.json` atomically. Reload `/forecasts` and check global search. The featured view is at `/forecasts?view=featured`.

## Review a listing

Use `docs/internal/calendar/` for all work below. Keep it private. Read `sources/discovered.json` and compare the latest `journal/` entry with its predecessor. Inspect missing dates, major releases with no amount, changed identities, platform releases and conflicting dates. Check international calendars and official distributor announcements for omissions. Ambiguous changes require review. Keep unknown fields empty.

Maintain `reviewed.json` as a JSON list. For an enrichment, copy the full discovered record, retain its ID and attach the supporting evidence. Remove obsolete enrichments. They are used only while that ID remains listed. A separately verified addition needs `standalone: true`, a stable ID (prefer the Wikidata QID), title, ISO date, market, production country where known, genres and a public HTTPS source. Recheck standalone dates weekly. A conflicting observed date suspends issuance.

- Use `scope` of `scheduled` only for confirmed theatrical releases. Use `conflict` or `streaming-review` for holds.
- For a verified direct sequel supply `kind` of `sequel`, a `comparable` object with title, year and positive integer worldwide nominal USD value, plus `comparableSource` (HTTPS). Include ISO `opening` and `known_on` inside the object if verified. Otherwise the maturity check uses year end and the standard reporting delay.
- Include `budget` only for a documented single-film production cost in whole USD with an HTTPS `budgetSource`. Omit marketing costs, rumors and multi-film totals.
- After review, rerun `--collect` or use `--source docs/internal/calendar/sources/discovered.json` with that day's successful collection. The issue time is always the current time. Never edit a journal file or overwrite the featured ledger.

A production country with at least five eligible historical peers and some evidence beyond that country are required. No incoming gross enters training. Only featured releases use the separate [campaign and final review](forecast-stages.md). Track the new estimates prospectively and report sparse coverage alongside error.
