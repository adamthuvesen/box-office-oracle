# Box Office Oracle — Web

Edition opens on a research overview with dated snapshots. Browse reported box office, compare film series, inspect historical worldwide results and open 2027 dossiers with budget scenarios. The masthead switches between light and dark. It follows the device preference until you choose a theme, then remembers the choice and shortlist in local browser storage.

![The screening room opening scene with a field of films plotted by budget and gross](../docs/assets/hero.jpg)

The opening scene shows an earlier catalog snapshot. The film count and total gross change with the local export.

## Pages

- `/` — overview of release charts, 2027 estimates, campaigns and brands. Legacy chart query links still work.
- `/franchises` — search and compare brand strength. Open a brand to inspect eligible grosses or filter its series.
- `/anticipation` — compare campaign evidence at matched leads and inspect dated sources.
- `/accuracy` — historical replays by horizon, with sample definitions.
- `/forecasts/compare` — independently change assumptions for a pair of early estimates. The URL keeps both scenarios.
- `/box-office` — release charts from the local TMDB catalog, with direct links such as `/box-office?year=2025`. Search spans all years. Press `/` to focus the search field. Sort by receipts, production budget, year or title. The rank always reflects receipts within the filtered results.
- `/box-office?compare=` — select up to four films with the plus buttons or search within the comparison. The open comparison URL preserves the selected IDs. Closing it keeps a working selection for the current archive. Each film’s rank in the comparison is relative to all listed releases of that year.
- `/box-office?view=genres` — genre medians for the catalog or a selected year. Open a row to inspect the listed films. Each multi-genre film counts once per genre.
- `/box-office?view=years` — annual leaders, movie counts and median reported revenue.
- `/box-office?view=franchises` — collections ranked by the sum of listed releases.
- `/worldwide` — a separate research archive with explicit worldwide totals and historical four-week replays when available. `/worldwide?replay=1` filters to replay titles. Comparisons and genre charts stay within this archive.
- `/forecasts` — the 2027 slate. Open a dossier from a row or the featured movie. The URL preserves the movie and selected research snapshot.

### Research tools

Open **Explore → Research tools** for the separate screening room export and model tools. Missing exports link back to release charts and replays. The prediction form labels demo results when live inference is unconfigured.

- `/screening-room` — the Constellation: ~6,100 movies (1980–2026) as WebGL particles in a
  budget×gross field, walked through a five-scene scroll narrative
- `/movies` — poster explorer (search, genre/decade filters, grid ⇄ table)
- `/movies/[id]` — title card, facts, actual vs the model's blind guess
- `/stats` — box-office statistics (seasonality film strip, genre economics,
  budget vs gross, hit factory)
- `/model` — the backtest report card (model vs baseline, blind guesses vs
  reality, live model info)
- `/predict` — the Oracle: form → Lambda `/predict` → animated reveal

## Edition data

These three base exports are independent. Keep the app on loopback because viewers can read the snapshots. Run the exporter with the project Python environment from the repository root. Supply only the options for sources you have. All input paths may point to other worktrees.

```bash
PYTHONPATH=. python web/scripts/export_box_office.py \
  --catalog data/generated/tmdb/expanded_1980_2026/tmdb_expanded_flat_5m_1980_2026.parquet \
  --atlas docs/internal/atlas --screened docs/internal/screened
```

- The catalog uses local TMDB records of theatrical releases running at least 60 minutes with reported revenue of at least $5M. It excludes the separate public mirror. Figures are nominal USD with unconfirmed geographic coverage. The most recent year is provisional. The site omits budgets below $10K because some entries appear to use other units. This export writes `web/data/box-office.json` for personal display only and never feeds the model. This product uses the TMDB API but is not endorsed or certified by TMDB.
- The worldwide archive uses only the historical atlas’s `world_named` view. Optional `--screened` pairs historical replays by identifier, year and target amount, checking parity with the frozen reference. The exporter writes `web/data/worldwide.json`. Both web snapshots remain outside Git. The archive and release charts can differ for the same movie because they have different sources, vintages and selection criteria.

### Forecast dossiers

From the repository root, with the local research outputs available, run

```bash
python3 web/scripts/export_slate.py docs/internal docs/internal/atlas/film-research.sqlite \
  --retention docs/internal/strength --interest docs/internal/demand/search/run/interest.json
```

The paths may point to different worktrees. The exporter checks the manifests under `early/` and `slate-2027/`, reads historical names from the local atlas, and atomically writes the private, ignored `web/data/slate-2027.json`. The app reads that file at request time. Missing or invalid input shows an explanatory message.

With `--retention`, the verified franchise model supplies the starting estimates. Edition keeps the saved franchise rankings by default. Only a local server started with `ORACLE_RESEARCH_PREVIEW=1` includes the expanded calendar and uses the latest [reviewed stage updates](../docs/forecast-stages.md) from the private `web/data/stages.json` and matching watch export. Its reference gross, earlier estimate and budgets must match the early export. The forecast selector retains **Early challenger** (`/forecasts?source=early`, also the fallback when the flag is omitted) and **Original research** (`/forecasts?source=frozen`, including alternate profiles). The scenario span has no probability attached. Changing a scenario affects only the open dossier. Reopening restores its original central budget case. The three historical snapshots precede the [screened four-week forecast](../docs/screened-forecast.md).

The [release calendar](../docs/release-calendar.md) adds dated listings and supported early estimates to the current view at `/forecasts`. Search, month and evidence filters preserve overall ranks. `/forecasts?view=featured` retains the separate featured ranking and scenario controls. Without a valid private calendar export the featured slate still works.

The optional `--interest` argument adds worldwide Google Trends web and YouTube search medians to each dossier. The paired 42-day windows must end by the snapshot date. The last 14 days are compared with the preceding 28 within each chart. A median below two suppresses the change. Search interest never changes the estimate or rank.

After installing the web dependencies, run `pnpm --dir web dev --hostname 127.0.0.1` for Edition. The catalog export below is independent.

## Screening room setup

Use Python 3.14 with uv and Node 24.22.3 with pnpm. Run commands from the repository root.

The catalog and model artifacts are local. The exporter expects `data/generated/tmdb/rich_backfill_1980_2026/tmdb_budget_wikipedia_5m_1980_2026.parquet`. With the prepared source data, run [prepare_training_frame.py](../scripts/prepare_training_frame.py) and [train_local.py](../scripts/train_local.py) first to generate the training frame and `artifacts/local/`. See the [script guide](../scripts/README.md) for the processing order.

`make web-data` runs [score_all_movies.py](../scripts/score_all_movies.py) before exporting the catalog. For evaluation rows it uses predictions from a model trained on earlier years. Other rows use the final model. Only the out-of-sample results measure how well the model predicted unseen releases.

```bash
make install-dev    # Python dependencies for scoring and export
make web-data       # export gitignored data snapshots to web/data/
                    # (reads the local 1980-2026 parquet; no Snowflake, no TMDB API)
make web-install    # pnpm install --frozen-lockfile
pnpm --dir web dev --hostname 127.0.0.1  # http://127.0.0.1:3000
make web-build      # type-check + production build
```

`make check` runs the web lint (oxlint), format check (oxfmt), type check, and tests (vitest).

The predict form's bounds, defaults, genres, and IP tiers come from `src/generated/predict-contract.json`. `scripts/generate_web_contract.py` writes it from the Python models, and a test fails when the committed file is stale. Run `make fix` after a change to the Python side.

Live predictions need `INFERENCE_API_URL` + `INFERENCE_API_KEY` in
`.env.local` (see `.env.example`); without them `/api/predict` answers in
mock mode, clearly labeled.

## Stack

Next.js 16 (App Router, Cache Components/PPR, React Compiler), React 19.2,
Tailwind v4 (tokens in `src/app/globals.css` `@theme`), shadcn/ui on Base UI,
Recharts 3 (stats/model charts), ogl (constellation WebGL), Motion 12
(oracle reveal), TanStack Table/Query, zod-validated data loaders.

## Local research edition

The overview, campaign comparisons, franchise index and accuracy page use a separate display export. Prepare the archive and slate first. With access to the private research workspace run the following command from web.

```sh
python3 scripts/export_intelligence.py ../docs/internal
```

This reads the latest dated release snapshot and the associated source cache, plus screened strength, hierarchy and evaluation tables. It needs no credentials or network. Rerun after changing any source. Keep all generated data local. Use the search icon or Cmd/Ctrl K to search across sections. The two-film scenario explorer is at `/forecasts/compare`. The current model and reference scores are independent of interactive budget selections.

The displayed data are for private research. Review commercial rights for every source before distribution, including TMDB, underlying research inputs and the third-party search and trailer data. Never copy a private snapshot into public assets or build an externally accessible deployment from this working directory.

The optional private file `web/data/watch-2027.json` supplies continuity checks, trial records and the historical close-race comparison. The franchise research checkout contains the local export instructions in `docs/internal/checkpoints/README.md`. The app reads this file at request time. If it is unavailable the early slate and the close-pair calculations still work. Expand **Close races** to inspect all pairings in the visible list. The note below each close estimate shows the gap to its nearest rival by percentage. The comparison page always opens the default snapshot.
