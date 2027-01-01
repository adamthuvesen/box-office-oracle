# 0019 · Retire completed four-week experiments

Keep the [routing comparison](0012-forecast-paths.md) as a reference. Retire the [specialist adjustments](0013-four-week-specialists.md) and [four-signal pool](0014-four-week-signals.md) from the active package. Neither is used by the app, the forecast commands or the prospective ledger.

The specialist adjustments traded better typical performance for larger misses in some cohorts. Multiple signals also reflected the same campaign. Adding their corrections could count the same evidence twice. Before revisiting either idea, test each source against the same dated estimate and report its incremental value, coverage and impact on large misses.

Git retains both implementations and their synthetic tests at `a6665b3`. With the development environment installed, run the archived checks from the repository root in an isolated directory.

```sh
archive=$(mktemp -d)
git archive a6665b3 box_office scripts tests/ml/test_specialists.py tests/ml/test_signal_pool.py | tar -xf - -C "$archive"
venv="$PWD/.venv"
(cd "$archive" && "$venv/bin/python" -m pytest -q tests/ml)
```

For a historical replay, prepend that directory to the study’s Python path. Keep historical inputs and results in private storage. A new experiment should start from a dated comparison with an explicit retirement decision.
