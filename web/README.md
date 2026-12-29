# Box Office Oracle — Web

The screening room: a local Next.js app that puts a face on the ML pipeline.
Every visualization follows one dichotomy — **warm amber light is reality**
(actual grosses), **cool cyan light is the machine** (predictions).

![The screening room opening scene with a field of films plotted by budget and gross](../docs/assets/hero.jpg)

The opening scene shows an earlier catalog snapshot. The film count and total gross change with the local export.

## Pages

- `/` — the Constellation: ~6,100 movies (1980–2026) as WebGL particles in a
  budget×gross field, walked through a five-scene scroll narrative
- `/movies` — poster explorer (search, genre/decade filters, grid ⇄ table)
- `/movies/[id]` — title card, facts, actual vs the model's blind guess
- `/stats` — box-office statistics (seasonality film strip, genre economics,
  budget vs gross, hit factory)
- `/model` — the backtest report card (model vs baseline, blind guesses vs
  reality, live model info)
- `/predict` — the Oracle: form → Lambda `/predict` → animated reveal

## Run

Use Python 3.14 with uv and Node 24 with pnpm. Run commands from the repository root.

The catalog and model artifacts are local. The exporter expects `data/generated/tmdb/rich_backfill_1980_2026/tmdb_budget_wikipedia_5m_1980_2026.parquet`. With the prepared source data, run [prepare_training_frame.py](../scripts/prepare_training_frame.py) and [train_local.py](../scripts/train_local.py) first to generate the training frame and `artifacts/local/`. See the [script guide](../scripts/README.md) for the processing order.

`make web-data` runs [score_all_movies.py](../scripts/score_all_movies.py) before exporting the catalog. For evaluation rows it uses predictions from a model trained on earlier years. Other rows use the final model. Only the out-of-sample results measure how well the model predicted unseen releases.

```bash
make install-dev    # Python dependencies for scoring and export
make web-data       # export gitignored data snapshots to web/data/
                    # (reads the local 1980-2026 parquet; no Snowflake, no TMDB API)
make web-install    # pnpm install --frozen-lockfile
pnpm --dir web dev  # http://localhost:3000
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
