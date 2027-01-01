"""Offline four-week forecast routing with explicit fallbacks."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from box_office.eval_windows import refuse_confirmation_years
from box_office.ml import early
from box_office.ml.franchise import cutoff
from box_office.ml.target import from_log_target, to_log_target


def _positive(values: pd.Series) -> None:
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected positive finite values")


def _blend(base: pd.Series, other: pd.Series, weight: pd.Series | float) -> pd.Series:
    start = to_log_target(base)
    return from_log_target(start + weight * (to_log_target(other) - start))


def _power(rows: pd.DataFrame) -> pd.Series:
    score = rows.series_score.fillna(rows.brand_score).fillna(rows.umbrella_score).fillna(50)
    if not score.between(0, 100).all():
        raise ValueError("Invalid historical strength")
    return ((score - 50) / 20).clip(-1, 1.5)


def _weight(rows: pd.DataFrame) -> pd.Series:
    for count in (rows.observations, rows.gap):
        _positive(count)
        if count.mod(1).ne(0).any():
            raise ValueError("Expected whole history counts and years")
    power = _power(rows)
    recency = ((8 - rows.gap) / 6).clip(0, 1)
    count = rows.observations.clip(0, 4)
    return (0.55 + 0.25 * power + 0.10 * recency + 0.05 * count).clip(0.2, 1)


def route(rows: pd.DataFrame) -> pd.DataFrame:
    """Combine predictions for the same film, currency and four-week cutoff.

    Inputs are point-in-time expert forecasts. Missing budget and missing
    forecast are distinct. A related brand alone cannot activate a direct
    sequel model. Unavailable experts fall back without dropping a film.
    """
    if rows.empty or not rows.index.is_unique:
        raise ValueError("Expected distinct forecast rows")
    _positive(rows.benchmark)
    for name in ("cost", "series_usd", "demand_usd", "budget_tree"):
        _positive(rows[name].dropna())
    if not rows.follow.isin([0, 1]).all() or not rows.related.isin([0, 1]).all():
        raise ValueError("Missing or invalid lineage evidence")
    previous = rows.follow.eq(1)
    if (rows.series_usd.notna() & ~previous).any():
        raise ValueError("A direct specialist requires a measured predecessor")
    direct = previous & rows.series_usd.notna()
    linked = ~direct & (previous | rows.related.eq(1))
    independent = ~direct & ~linked
    unknown = independent & rows.cost.isna()
    tree = unknown & rows.budget_tree.notna()
    small = independent & rows.cost.lt(1e7) & rows.demand_usd.notna()

    forecast = rows.demand_usd.fillna(rows.benchmark).astype(float).copy()
    path = pd.Series("general", index=rows.index)
    path.loc[linked] = "linked"
    path.loc[rows.demand_usd.isna() | unknown] = "fallback"
    weight = pd.Series(0.0, index=rows.index)
    if direct.any():
        titles = rows.loc[direct]
        weight.loc[direct] = _weight(titles)
        forecast.loc[direct] = _blend(titles.benchmark, titles.series_usd, weight.loc[direct])
        path.loc[direct] = "direct"
    if tree.any():
        forecast.loc[tree] = _blend(rows.benchmark[tree], rows.budget_tree[tree], 0.5)
        path.loc[tree] = "unknown_budget"
    forecast.loc[unknown & ~tree] = rows.benchmark[unknown & ~tree]
    if small.any():
        taper = np.log(1e7 / rows.cost[small]).clip(0, 1)
        forecast.loc[small] = from_log_target(
            (to_log_target(forecast[small]) - 0.35 * taper).clip(lower=0)
        )
        path.loc[small] = "low_budget"
    return pd.DataFrame({"path": path, "series_weight": weight, "forecast_usd": forecast})


def _tree_features(rows: pd.DataFrame) -> np.ndarray:
    power = _power(rows)
    columns = [k for k in early.HISTORY if k not in {"qid", "gross_usd", "anchor"}]
    return (
        rows[columns]
        .assign(
            linked=rows.related.astype(float),
            evidence=rows.observations.fillna(0).clip(0, 4),
            power=power,
            net=power * rows.follow,
            recent_prior=((8 - rows.gap) / 6).clip(0, 1).fillna(0),
            moment=((rows.trend - 50) / 30).fillna(0),
        )
        .to_numpy(float)
    )


def unknown_budget_expert(history: pd.DataFrame, targets: pd.DataFrame) -> pd.Series:
    """Refit on mature films, favoring naturally unknown costs. One forecast year per call.

    Use the archived log anchor only to transfer the same campaign adjustment.
    The tree sees neither the anchor nor the receipts of the target film.
    """
    dates = pd.to_datetime(history.first_date)
    if history.empty or dates.isna().any() or not dates.dt.year.eq(history.year).all():
        raise ValueError("Invalid history years")
    refuse_confirmation_years(int(dates.dt.year.max()))
    if targets.empty or targets.year.nunique(dropna=False) != 1 or not targets.missing.eq(1).all():
        raise ValueError("Expected one year of films with unknown costs")
    if not targets.logb.eq(0).all() or not np.isfinite(targets.anchor).all():
        raise ValueError("Unknown budget must use the neutral input and an upstream anchor")
    _positive(targets.benchmark)
    year = int(targets.year.iloc[0])
    train = history[(dates < cutoff(year)) & ~history.year.isin([2020, 2021])]
    if train.empty or not train.qid.is_unique or targets.qid.isin(train.qid).any():
        raise ValueError("Expected distinct mature training films")
    _positive(train.gross_usd)
    model = ExtraTreesRegressor(
        n_estimators=90, min_samples_leaf=4, max_features=0.65, random_state=2027, n_jobs=2
    )
    model.fit(
        _tree_features(train),
        to_log_target(train.gross_usd.to_numpy(float)),
        sample_weight=np.where(train.missing.eq(1), 4.0, 0.25),
    )
    forecast = model.predict(_tree_features(targets))
    adjustment = to_log_target(targets.benchmark) - targets.anchor
    return from_log_target(adjustment + forecast)
