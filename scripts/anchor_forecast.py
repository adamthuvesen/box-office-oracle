"""Paired early and four-week experiments on private, frozen forecast exports."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from box_office.eval_windows import refuse_confirmation_years
from box_office.ml.anchor import early_predictions, four_week_predictions
from box_office.ml.demand import replay
from box_office.ml.research_metrics import paired
from box_office.ml.target import to_log_target

EARLY = [
    "original",
    "specialist",
    "hierarchy",
    "last_usd",
    "age_only",
    "pool_only",
    "no_hierarchy",
    "anchored",
]
LATE = ["benchmark", "forecast_usd", "timed", "pooled", "older_only"]


def panel(history: pd.DataFrame, windows: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Match all proxy cases including unrated films. Refuse later outcomes."""
    refuse_confirmation_years(int(reference.year.max()))
    refuse_confirmation_years(int(history.year.max()))
    proxy = reference.loc[reference["mode"].eq("proxy")].copy()
    if proxy.empty or proxy.qid.duplicated().any() or proxy.qid.isna().any():
        raise ValueError("Missing or repeated proxy identity")
    demand = replay(history, windows, reference)
    costs = proxy[["qid", "gap", "previous", "cost", "animated", "original"]]
    rows = demand.loc[demand.brand.notna()].merge(costs, on="qid", validate="1:1")
    if len(rows) != len(proxy) or rows.previous.eq(rows.qid).any() or rows.previous.isna().any():
        raise ValueError("Missing or invalid predecessor")
    return rows.join(early_predictions(rows)).join(four_week_predictions(rows))


def scenarios(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep the saved budget assumptions, lineage and financial reference fixed."""
    if rows.empty or rows.qid.duplicated().any() or rows.qid.isna().any():
        raise ValueError("Invalid scenario identities")
    parts = rows.qid.str.rsplit(" / ", n=1, expand=True)
    if parts.shape[1] != 2 or not rows.basis.isin(["proxy", "series"]).all():
        raise ValueError("Invalid scenario labels")
    expected = {"central": 1.0, "low": 0.7, "high": 1.35}
    for _, group in rows.assign(title=parts[0], run=parts[1]).groupby("title"):
        fixed = group[["previous", "basis", "last_usd", "gap", "lineage_id"]]
        if (
            set(group.run) != set(expected)
            or fixed.isna().any().any()
            or fixed.nunique().ne(1).any()
        ):
            raise ValueError("Incomplete or inconsistent budget grid")
        central = group.loc[group.run.eq("central"), "budget_usd"].iloc[0]
        if (
            not np.isfinite(central)
            or central <= 0
            or not np.allclose(group.budget_usd, group.run.map(expected) * central, rtol=0, atol=1)
        ):
            raise ValueError("Unexpected budget grid")
    return rows.join(early_predictions(rows))


def evaluate(rows: pd.DataFrame) -> pd.DataFrame:
    refuse_confirmation_years(int(rows.year.max()))
    main = rows.loc[~rows.year.isin([2020, 2021])]
    groups = {
        "primary": main,
        "exploration": main[main.year <= 2019],
        "recent": main[main.year >= 2022],
        "all": rows,
        "disrupted": rows[rows.year.isin([2020, 2021])],
        "major": main[main.cost >= 1e8],
        "animation": main[main.animated],
        "short": main[main.gap <= 4],
        "medium": main[main.gap.between(5, 9)],
        "long": main[main.gap >= 10],
        "under_ten": main[main.gap < 10],
    }
    results: list[dict[str, object]] = []

    def record(label: str, t: pd.DataFrame, base: str, variant: str) -> None:
        if t.empty:
            return
        results.append(
            {"cohort": label, "base": base, "model": variant, **paired(t, base, variant)}
        )

    for base, primary, models in [
        ("last_usd", "anchored", EARLY),
        ("specialist", "anchored", ["anchored"]),
        ("forecast_usd", "timed", LATE),
    ]:
        for label, t in groups.items():
            for model in models:
                record(label, t, base, model)
        actual = to_log_target(main.gross_usd)
        gain = (to_log_target(main[base]) - actual) ** 2 - (
            to_log_target(main[primary]) - actual
        ) ** 2
        order = gain.sort_values().index
        for label, idx in [("without_best", order[:-3]), ("trim", order[3:-3])]:
            for model in (base, primary):
                record(label, main.loc[idx], base, model)
    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strength", type=Path)
    parser.add_argument("demand", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checks = {
        name: digest
        for digest, name in (
            line.split() for line in (args.strength / "first-run.sha256").read_text().splitlines()
        )
    }

    def read(name: str) -> pd.DataFrame:
        path = args.strength / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != checks[name]:
            raise ValueError(f"Changed input {name}")
        return pd.read_csv(path, float_precision="round_trip")

    rows = panel(
        pd.read_csv(args.demand / "history.csv", float_precision="round_trip"),
        pd.read_csv(args.demand / "windows.csv", float_precision="round_trip"),
        read("replay.csv"),
    )
    slate = scenarios(read("scenarios.csv"))
    scores = evaluate(rows)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, table in [("paired", rows), ("scenarios", slate), ("metrics", scores)]:
        table.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
