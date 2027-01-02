# Capture the upcoming slate

Record dated evidence alongside the frozen [forward baseline](forward.md). These observations support prospective evaluation. The command never issues forecasts, records outcomes or changes the app.

Run from the repository root with a reviewed private feed.

```sh
uv run --no-sync python -m scripts.capture_slate
uv run --no-sync python -m scripts.capture_slate --collect
```

The first command validates local sources and shows the next deadline for each active film. Only the second contacts Wikimedia and writes files. Use `--ledger` to change the frozen input directory from `docs/internal/forward`, or `--root` to change the evidence archive from `docs/internal/origins/capture`.

## Prepare each UTC day

Supply `feeds/YYYY-MM-DD/` inside the archive following the [release snapshot contract](adr/0015-release-snapshots.md). Use one row for every ID in each summary, including explicit unknowns. Keep delivery dates and source timestamps separate.

- In `watch.csv` include `wiki,title,article,opening,reference_id,reference,prior_opening,relationship`. Review article moves and the earliest known theatrical date across markets. Use `series` for direct comparisons and `related` for wider brand context.
- Include `rollout/plans.csv`, `rollout/summary.csv`, `tickets/summary.csv` and `attention/summary.csv`. The command reads these files locally. A new snapshot preserves older source timestamps. Screenings alone convey no ticket sales.
- The first collection pins the roster and baseline digest in `identity.json`. A changed calendar, revised match or earlier screening requires review. Preserve the old archive and open a separate vintage for a changed baseline.

## Read the archive

Run daily, including between checkpoints. Each collection appends a UTC-stamped file in `snapshots/`. Keep its feed and `franchise/cache/` receipts. A same-day retry reuses complete receipts and can fill missing ones in a new snapshot.

Each row lists remaining deadlines at 365, 182, 91, 56, 28, 14, 7 and 2 days before opening. Use the latest snapshot strictly before 00:00 UTC on the issue date. Only the preceding UTC day's row marks that lead in `next_lead`. A missed observation stays missing. The final collection day is three days before opening.

Readership uses the median of 42 daily English Wikipedia user counts through capture day minus four days. The earlier film uses the same distance from release. Incomplete windows, dates before archive coverage, a zero reference median, proxies and wider brand matches leave the ratio unknown. Keep the frozen baseline regardless of coverage.
