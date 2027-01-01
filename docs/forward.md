# Forward forecasts

From the repository root, run `make verify ARGS=forward` to exercise a synthetic release through the real CLI. This works without research data or credentials. The [fixture](../tests/forecast_fixture.py) shows the file format.

Run `uv run --no-sync python -m scripts.forward` for the private schedule and paired dollar errors. The default directory is `docs/internal/forward`. Pass `--root PATH` for another reviewed snapshot. Copy the complete directory, including dated issues, outcomes and cache, when moving machines. Keep an independent backup. Never regenerate a missing vintage from later results.

- `start.json` holds the UTC creation time, original rule hashes and [typed releases](../scripts/forward.py). The baseline is the only starting point. Risk and continuity estimates remain separate.
- `pools.json` holds frozen pairs of early gross and log median readership by lead. `peers.json` preserves the original per-lead digests. `inputs.sha256` lists the three files in start, peers, pools order. A checksum detects accidental changes. It cannot certify provenance.
- After confirming the opening and article, add `--capture QID` during the three UTC days before a checkpoint. Only this option can request daily public Wikimedia counts. An incomplete response can be retried before the deadline. Proxies and missed windows stay unissued.
- After 180 days, independently verify closure, original worldwide theatrical scope and agreement between two independent sources. Add `--reviewed-closed-worldwide-original-run QID YYYY-MM-DD WHOLE_USD URL1 URL2` with the original opening date. Distinct hosts alone cannot establish independence.

Issue and outcome files are append-only. The runner rebuilds only `schedule.csv` and `scores.csv`. A changed calendar, source or rule requires separate review and a new vintage. This workflow cannot promote a model or change app forecasts.
