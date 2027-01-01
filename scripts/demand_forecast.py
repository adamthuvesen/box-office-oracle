"""Reproduce the offline four-week comparison from private research exports."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from box_office.ml.demand import adjust, forecast
from box_office.ml.target import to_log_target


def replay(history: pd.DataFrame, windows: pd.DataFrame, franchise: pd.DataFrame) -> pd.DataFrame:
    """Hold the panel fixed and isolate pooling, edition coverage and momentum."""
    ref = franchise.loc[
        franchise["mode"].eq("proxy"),
        ["qid", "year", "brand", "last_usd", "specialist", "hierarchy", "gross_usd"],
    ]
    if ref.empty or ref.isna().any().any():
        raise ValueError("Incomplete franchise reference")
    if not pd.to_datetime(history.release).dt.year.eq(history.year).all():
        raise ValueError("Mismatch between annual forecast origin and release")
    if (
        not np.isfinite(history[["gross_usd", "benchmark"]]).all().all()
        or (history[["gross_usd", "benchmark"]] <= 0).any().any()
    ):
        raise ValueError("Invalid benchmark or receipt")
    out = forecast(history, windows, previous=ref[["qid", "last_usd"]])
    rows = out.merge(history[["qid", "year", "gross_usd", "benchmark"]], on="qid", validate="1:1")
    rows = rows.merge(
        ref.drop(columns="last_usd"), on=["qid", "year", "gross_usd"], how="left", validate="1:1"
    )
    if rows.brand.count() != len(ref):
        raise ValueError("The reference films or receipts differ")
    rows["english_usd"] = adjust(rows.base_usd, rows.en)
    rows["growth_usd"] = adjust(rows.base_usd, rows.momentum)
    rows["composite_usd"] = adjust(rows.base_usd, rows.with_growth)
    rows["unpooled_usd"] = adjust(rows.promo, rows.demand)
    return rows


def compare(rows: pd.DataFrame) -> pd.DataFrame:
    """Paired errors. Report changed titles separately from fallback-inclusive scores."""
    results: list[dict[str, object]] = []
    franchise = rows.loc[rows.brand.notna()]
    primary = franchise.loc[~franchise.year.isin([2020, 2021])]
    for label, group in [
        ("archive", rows),
        ("franchise", franchise),
        ("primary", primary),
        ("recent", primary.loc[primary.year >= 2022]),
        ("rated", primary.loc[primary.rated > 0]),
    ]:
        if group.empty:
            continue
        y = group.gross_usd
        for model in [
            "benchmark",
            "promo",
            "base_usd",
            "english_usd",
            "growth_usd",
            "composite_usd",
            "unpooled_usd",
            "forecast_usd",
            "specialist",
            "last_usd",
            "hierarchy",
        ]:
            predicted = group[model]
            if predicted.isna().any():
                continue
            error = abs(to_log_target(predicted) - to_log_target(y))
            ape = abs(predicted / y - 1)
            for control in ["benchmark", "base_usd"]:
                changed = abs(predicted - group[control]) > 0.01
                closer = error < abs(to_log_target(group[control]) - to_log_target(y))
                results.append(
                    {
                        "cohort": label,
                        "model": model,
                        "reference": control,
                        "films": len(group),
                        "rated": int((group.rated > 0).sum()),
                        "changed": int(changed.sum()),
                        "wins": int((changed & closer).sum()),
                        "log_rmse": np.sqrt(np.mean(error**2)),
                        "median_ape": ape.median(),
                        "mae_usd": abs(predicted - y).mean(),
                        "within_25": ape.le(0.25).mean(),
                    }
                )
    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, help="Directory containing history.csv and windows.csv"
    )
    parser.add_argument("reference", type=Path, help="Frozen strength replay CSV")
    parser.add_argument("output", type=Path, help="New private output directory")
    args = parser.parse_args()
    rows = replay(
        *[
            pd.read_csv(path, float_precision="round_trip")
            for path in [args.inputs / "history.csv", args.inputs / "windows.csv", args.reference]
        ]
    )
    summary = compare(rows)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows.to_csv(args.output / "paired.csv", index=False)
    summary.to_csv(args.output / "scores.csv", index=False)


if __name__ == "__main__":
    main()
