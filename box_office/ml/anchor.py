"""Experimental follow-up forecasts starting from the last measured gross."""

import numpy as np
import pandas as pd

from box_office.ml.target import from_log_target, to_log_target


def gap_shift(years: pd.Series) -> pd.Series:
    """Age of the financial reference, which can differ from a hiatus."""
    if not np.isfinite(years).all() or (years < 1).any() or years.mod(1).ne(0).any():
        raise ValueError("Invalid reference age")
    pause = ((years - 4) * 0.15).clip(0, 0.25) * ((10 - years) / 2).clip(0, 1)
    revival = ((years - 10) * 0.08).clip(0, 1)
    return revival - pause


def _shift(base: pd.Series, delta: pd.Series) -> pd.Series:
    if not base.index.equals(delta.index) or not np.isfinite(base).all() or (base <= 0).any():
        raise ValueError("Expected matched positive forecasts")
    return base.where(delta.eq(0), from_log_target(to_log_target(base) + delta))


def early_predictions(rows: pd.DataFrame) -> pd.DataFrame:
    """Pool frozen out-of-year predictions. All amounts are nominal worldwide USD."""
    values = rows[["last_usd", "specialist", "hierarchy"]]
    if values.empty or not np.isfinite(values).all().all() or (values <= 0).any().any():
        raise ValueError("Incomplete franchise estimates")
    lag = gap_shift(rows.gap)
    last = to_log_target(rows.last_usd)
    retention = to_log_target(rows.specialist) - last
    hierarchy = to_log_target(rows.hierarchy) - last
    blend = (retention + hierarchy) / 4
    return pd.DataFrame(
        {
            "age_only": _shift(rows.last_usd, lag),
            "pool_only": _shift(rows.last_usd, blend),
            "no_hierarchy": _shift(rows.last_usd, lag + retention / 2),
            "anchored": _shift(rows.last_usd, lag + blend),
        }
    )


def four_week_predictions(rows: pd.DataFrame) -> pd.DataFrame:
    """Preserve campaign and readership adjustments. Replace only the half-weight anchor."""
    lag = gap_shift(rows.gap)
    early = early_predictions(rows)
    delta = (to_log_target(early.anchored) - to_log_target(rows.last_usd)) / 2
    return pd.DataFrame(
        {
            "timed": _shift(rows.forecast_usd, lag / 2),
            "pooled": _shift(rows.forecast_usd, delta),
            "older_only": _shift(rows.forecast_usd, delta.where(rows.gap.gt(4), 0)),
        }
    )
