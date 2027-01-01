"""Research controls for follow-up forecasts. Never read the current outcome."""

import math

import numpy as np
import pandas as pd

from box_office.eval_windows import refuse_confirmation_years
from box_office.ml.anchor import early_predictions, gap_shift
from box_office.ml.franchise import cutoff
from box_office.ml.target import from_log_target, to_log_target


def _level(rows: pd.DataFrame) -> pd.Series:
    for x in (rows.last_usd, rows.observations):
        if x.empty or not np.isfinite(x).all() or (x <= 0).any():
            raise ValueError("Expected positive history")
    if rows.observations.mod(1).ne(0).any():
        raise ValueError("Invalid history count")
    return pd.Series(np.log(rows.last_usd / 400e6), index=rows.index).clip(-3, 2)


def reference_shifts(rows: pd.DataFrame) -> pd.DataFrame:
    """Transportable log changes from measured predecessor gross alone."""
    level = _level(rows)
    g = rows.gap
    original = gap_shift(g)
    revival = ((g - 10) * 0.08).clip(0, 1)
    pause = (1 - (g - 6).abs() / 3).clip(0, 1)
    timing = revival * (1 - 0.5 * level.clip(0, 1)) - 0.22 * pause
    discount = 0.2 * level.clip(0, 1.3) * rows.observations.eq(1)
    return pd.DataFrame({"original": original, "timing": timing, "cautious": timing - discount})


def early_variant(rows: pd.DataFrame) -> pd.Series:
    """Preserve the frozen blend and vary only the reference adjustment."""
    shifts = reference_shifts(rows)
    pooled = early_predictions(rows).pool_only
    return from_log_target(to_log_target(pooled) + shifts.cautious)


def readership_variants(rows: pd.DataFrame) -> pd.DataFrame:
    """Four-week replay. Baseline is the predecessor's median log1p views on D-367..-256."""
    level = _level(rows)
    for x in (rows.anchored, rows.timed):
        if not np.isfinite(x).all() or (x <= 0).any():
            raise ValueError("Invalid base forecast")
    seen = rows.baseline.dropna()
    if not np.isfinite(seen).all() or (seen < 0).any():
        raise ValueError("Invalid readership")
    interest = (rows.baseline - np.log(2450) - 0.5 * level).clip(-1, 1).fillna(0)
    pressure = level.clip(0, 1) * rows.observations.eq(1)
    variants = {}
    for key, base, weight in (("reference", rows.anchored, 0.20), ("campaign", rows.timed, 0.15)):
        for suffix, delta in (
            ("_discount", -pressure),
            ("_interest", interest),
            ("", interest - pressure),
        ):
            variants[key + suffix] = base.where(
                delta.eq(0), from_log_target(to_log_target(base) + weight * delta)
            )
    # Post-hoc challenger. Require both the campaign estimate and normalized
    # readership to point down before discounting a single large predecessor.
    demand = rows.demand.dropna()
    if not demand.between(0, 100).all():
        raise ValueError("Invalid demand index")
    if not np.isfinite(rows.promo).all() or (rows.promo <= 0).any():
        raise ValueError("Invalid campaign forecast")
    pulse = ((rows.demand - 50) / 30).clip(-1, 1).fillna(0)
    weak = (rows.promo < rows.last_usd) & (interest + pulse / 2 < 0)
    variants["agreement"] = variants["campaign"].where(weak, variants["campaign_interest"])
    return pd.DataFrame(variants)


def _risk(rows: pd.DataFrame) -> pd.Series:
    return 1.0 + 0.4 * rows.observations.eq(1) + 0.4 * rows.gap.ge(10)


def error_bands(history: pd.DataFrame, targets: pd.DataFrame, *, adaptive: bool) -> pd.DataFrame:
    """Empirical 80% bands from mature, earlier out-of-year errors of the same model."""
    if history.empty or targets.empty or not targets.index.is_unique:
        raise ValueError("Expected history and distinct target indices")
    dates = pd.to_datetime(history.first_date)
    if dates.isna().any() or not dates.dt.year.eq(history.year).all():
        raise ValueError("Invalid release dates")
    refuse_confirmation_years(int(dates.dt.year.max()))
    for x in (history.gross_usd, history.estimate, targets.estimate):
        if not np.isfinite(x).all() or (x <= 0).any():
            raise ValueError("Invalid gross or forecast")
    errors = (to_log_target(history.estimate) - to_log_target(history.gross_usd)).abs()
    if adaptive:
        for frame in (history, targets):
            _level(frame)
            gap_shift(frame.gap)
        errors = errors / _risk(history)
    result = []
    for _, group in targets.groupby("year", dropna=False):
        prior = errors[dates < cutoff(int(group.year.iloc[0]))]
        if len(prior) < 20:
            raise ValueError("Too few mature forecasts")
        rank = math.ceil((len(prior) + 1) * 0.8)
        width = prior.sort_values().iloc[rank - 1]
        radius = width * _risk(group) if adaptive else width
        center = to_log_target(group.estimate)
        result.append(
            pd.DataFrame(
                {
                    "lower": from_log_target((center - radius).clip(lower=0)),
                    "upper": from_log_target(center + radius),
                    "past_count": len(prior),
                }
            )
        )
    return pd.concat(result).loc[targets.index]


def era_comparison(history: pd.DataFrame, rows: pd.DataFrame) -> pd.Series:
    """Exploratory four-week adjustment for old references relative to their own era.

    Supply the broad historical cohort, one measured gross per film. Neither
    today's nor the predecessor's peer set includes its own release year.
    """
    dates = pd.to_datetime(history.first_date)
    if history.empty or dates.isna().any() or not history.qid.is_unique:
        raise ValueError("Expected distinct dated films")
    refuse_confirmation_years(int(dates.dt.year.max()))
    if not np.isfinite(history.gross_usd).all() or (history.gross_usd <= 0).any():
        raise ValueError("Invalid peer gross")
    gap_shift(rows.gap)
    if not np.isfinite(rows.year).all() or rows.year.mod(1).ne(0).any():
        raise ValueError("Invalid forecast year")
    base = readership_variants(rows).agreement
    years = rows.year.astype(int)
    previous = years - rows.gap.astype(int)
    quantiles: dict[int, float] = {}
    for value in pd.concat([years, previous]).unique():
        year = int(value)
        eligible = (
            (dates < cutoff(year)) & (dates.dt.year >= year - 8) & ~dates.dt.year.isin([2020, 2021])
        )
        cohort = history.gross_usd[eligible]
        if len(cohort) >= 30:
            quantiles[year] = float(cohort.quantile(0.90))
    old = (rows.last_usd / previous.map(quantiles)).clip(0.05, 2)
    current = (rows.promo / years.map(quantiles)).clip(0.05, 2)
    ratio = 2 * np.sqrt(old * current)
    adjustment = pd.Series(np.log(ratio), index=rows.index).clip(-1, 1) * 0.35
    adjustment = adjustment.where(rows.gap.ge(10), 0).fillna(0)
    return base.where(adjustment.eq(0), from_log_target(to_log_target(base) + adjustment))
