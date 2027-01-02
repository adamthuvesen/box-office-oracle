# Update a 2027 forecast locally

Only a local research preview started with `ORACLE_RESEARCH_PREVIEW=1` reads `web/data/stages.json` on request. The update command operates on private local data. Run it from the repository root with the project environment active. The command itself is event driven. The scheduled review uses the checks below. Reload the page after a successful issue.

## Prepare once

Use the reviewed [forward ledger](forward.md) in `docs/internal/forward` and matching slate and watch exports. Prepare `docs/internal/origins/stages/config.json` using the `Plan` schema in [scripts/stages.py](../scripts/stages.py).

- `films` maps each ledger QID to the reviewed brand, animation flag and Wikipedia article titles by language. The English title must match the ledger. Optional editions are es, fr, ja and zh.
- `peers` contains one row per eligible historical film and lead. Record its unique key, brand, release year, evidence readiness date, financial estimate in USD, animation flag, lead in days and median views by language. Use the same observation window as the target. Exclude 2020–21 and all years after 2023.

Run `python -m scripts.stages --init` once. The versioned plan in `plan-v2.json` pins the inputs and scoring code. Initialize v2 only on an empty event directory. Retain the prior plan for audit. Preserve the plan and all issues. Use `python -m scripts.stages` without arguments for offline replay and export. If the release schedule or inputs change, suspend collection and review the plan before starting a new version. Never overwrite an earlier issue.

## Optional specialist comparison in a separate research ledger

Skip this step for the active ledger. Only in an isolated research copy, run `python -m scripts.stages --promote docs/internal/origins/competition/forward.csv` once after initialization. The financial competition export must match its adjacent SHA-256 manifest and every ledger entry. Only central estimates with a verified direct predecessor can change. Preserve the six unchanged originals and every budget case. A second identical promotion is idempotent. Never use promotion to replace later issues.

## Scheduled review

Run `python -m scripts.stages --due` from the Mac checkout. It replays the ledger without writing, listing films in the 49-day tracking window, previously recorded publications and any readership capture due today. Check the latest prospective [daily observation](capture-slate.md) for identity and date issues, then verify the earliest tracked theatrical date against a free studio or distributor listing. Hold any conflict for review. The daily observation and original forward trial stay independent.

For active titles, look for dated three-day domestic opening forecasts in public trade reports. Compare the same film and weekend at the same outlet. Look for confirmed financial input revisions across the slate. Record changes only with a reviewed financial model output. Use the commands below for qualifying evidence. On a capture day, submit the readership check even without a new report. A projection pair can inform the final stage on its own. Check the exported history and the current estimate at `/forecasts`. Only the local private forecast can change.

## Record new evidence

Confirm the earliest monitored theatrical opening across markets before each issue. Use the actual QID and ISO date from the reviewed ledger. These commands illustrate three independent actions.

```sh
python -m scripts.stages --film "$QID" --opening "$OPENING" --anchor financial.json
python -m scripts.stages --film "$QID" --opening "$OPENING" --report projection.json
python -m scripts.stages --film "$QID" --opening "$OPENING" --capture
```

- A financial revision needs an integer worldwide USD `value` from the reviewed financial model and a short public-facing `reason`. Keep supporting calculations locally. Exclude readership and tracking adjustments from this input to avoid counting them twice.
- A projection needs ISO dates `published` and `domestic`, integer USD endpoints `low` and `high`, an HTTPS `source` and the literal `market` value `US-CA-FSS-USD`. Verify the title, Friday–Sunday period and outlet manually. Use a single outlet and domestic date per film. Each report must have a distinct URL and publication date within 49 days of the first tracked opening. A lone report stays as evidence only.
- Only `--capture` contacts Wikimedia. Run on the UTC day before each 28, 14, 7 or 2 day deadline, when 29, 15, 8 or 3 days remain. Counts end 32, 19, 12 or 7 days before opening respectively. Missed observations stay missing. A previously recorded pair of reports can enter the final calculation even without a new reading.

Financial and projection updates remain possible through the day before opening, even after the last readership checkpoint. All issues close at 00:00 UTC on the first tracked opening date. See the [decision and scoring rule](adr/0022-forecast-stages.md).
