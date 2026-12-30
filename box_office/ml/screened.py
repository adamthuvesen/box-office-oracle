"""Four-week research forecast on dated, out-of-year base estimates.

The two adjustments have independent evidence gates. An absent observation
never means zero attention. Only prior mature films supply residuals.
"""

from collections.abc import Sequence
from datetime import date, timedelta

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from box_office.eval_windows import START_EVAL_YEAR, refuse_confirmation_years
from box_office.ml.target import from_log_target, to_log_target

type Array = NDArray[np.float64]

CONTEXT = [
    "logcost",
    "center",
    "eng",
    "us",
    "era",
    "duration",
    "series",
    "adapt",
    "strength",
    "action",
    "animation",
    "horror",
    "family",
    "drama",
    "comedy",
    "rev_logbytes",
    "rev_log28",
    "rev_log90",
]
PROMOTION = [
    "trailer",
    "campaigns",
    "tieins",
    "partners",
    "impressions",
    "digital",
    "formats",
    "adverts",
    "outdoors",
    "premiums",
]
INPUTS = [
    "qid",
    "release",
    "anchor",
    "gross_usd",
    "campaign",
    "screened",
    *CONTEXT,
    *PROMOTION,
    "traffic",
    "static",
    "mature",
]


def _prepare(frame: pd.DataFrame, *, forward: bool = False) -> pd.DataFrame:
    fields = [k for k in INPUTS if not forward or k not in ("anchor", "gross_usd", "mature")]
    if frame.empty or sorted(frame.columns) != sorted(fields):
        raise ValueError("Expected the complete screened forecast input schema")
    if frame.qid.isna().any() or not frame.qid.is_unique:
        raise ValueError("Expected one record per film")
    rows = frame.copy().reset_index(drop=True)
    if forward:
        rows["mature"] = rows["release"]
    for col in ("release", "mature"):
        rows[col] = pd.to_datetime(rows[col], format="%Y-%m-%d", errors="raise")
    if rows.release.isna().any():
        raise ValueError("Missing release date")
    rows["year"] = rows.release.dt.year.astype(int)
    if forward:
        if rows.year.min() <= 2026:
            raise ValueError("Forward forecasts require dates after the reserved years")
    else:
        refuse_confirmation_years(int(rows.year.max()))
        if (
            not np.isfinite(rows[["gross_usd", "anchor"]].to_numpy(float)).all()
            or (rows.gross_usd <= 0).any()
        ):
            raise ValueError("Invalid history")
    test = rows.year.ge(START_EVAL_YEAR)
    if not forward and (
        not test.any()
        or (rows.mature < rows.release).any()
        or not rows.loc[test, "mature"].dt.year.eq(rows.loc[test, "year"]).all()
    ):
        raise ValueError("Expected same-year maturity dates for forecast rows")
    if not rows[["eng", "series"]].isin([0, 1]).all().all() or any(
        rows[k].dtype != bool for k in ("campaign", "screened")
    ):
        raise ValueError("Invalid evidence or peer flags")
    if ((rows.campaign | rows.traffic.notna()) & ~rows.screened).any():
        raise ValueError("Unscreened campaign or traffic evidence")
    for subset, fields in [
        (rows[test], ["static"]),
        (rows[rows.campaign], CONTEXT + PROMOTION),
        (rows[rows.traffic.notna()], ["traffic"]),
    ]:
        if not np.isfinite(subset[fields].to_numpy(float)).all():
            raise ValueError("Missing or non-finite forecast inputs")
    if (rows.traffic < 0).any():
        raise ValueError("Invalid traffic")
    return rows


def _weights(rows: pd.DataFrame) -> Array:
    return np.where(rows.year.isin([2020, 2021]), 0.25, 1.0)


def _ridge(
    x: Array, y: Array, weights: Array, penalty: Array, *, slope: float = 0.0, huber: float = 0.80
) -> Array:
    """Four robust ridge steps with optional slope prior for the peer fits."""
    w = weights
    beta = np.zeros_like(penalty)
    prior = np.zeros_like(penalty)
    prior[1] = penalty[1] * slope
    for _ in range(4):
        beta = np.linalg.solve(x.T @ (w[:, None] * x) + np.diag(penalty), x.T @ (w * y) + prior)
        w = weights * np.minimum(1.0, huber / np.maximum(np.abs(y - x @ beta), 1e-8))
    return beta


def _campaign(train: pd.DataFrame, test: pd.DataFrame) -> Array:
    if len(train) < 60 or test.empty:
        return np.zeros(len(test))
    errors = to_log_target(train.gross_usd.to_numpy(float)) - train.anchor.to_numpy(float)

    def estimate(columns: Sequence[str]) -> Array:
        values = train[columns].to_numpy(float)
        mean, scale = values.mean(axis=0), values.std(axis=0).clip(0.25)

        def design(a: Array) -> Array:
            return np.column_stack((np.ones(len(a)), ((a - mean) / scale).clip(-3, 3)))

        penalty = np.full(len(columns) + 1, 55.0)
        penalty[0] = 0
        fit = _ridge(design(values), errors, _weights(train), penalty, huber=0.75)
        return design(test[columns].to_numpy(float)) @ fit

    return (estimate(CONTEXT + PROMOTION) - estimate(CONTEXT)).clip(-0.4, 0.4)


def _audience(train: pd.DataFrame, test: pd.DataFrame, year: int) -> Array:
    shifts = np.zeros(len(test))
    if len(train) < 15 or test.empty:
        return shifts
    base = train.base.to_numpy(float)
    errors = to_log_target(train.gross_usd.to_numpy(float)) - base
    traffic = train.traffic.to_numpy(float)
    recency = np.exp2((train.year.to_numpy(float) - year) / 8.0) * _weights(train)
    ones = np.ones(len(train))
    for i, (prediction, observed, eng, series) in enumerate(
        test[["base", "traffic", "eng", "series"]].to_numpy(float)
    ):
        distance = base - prediction
        w = recency * np.exp(-0.5 * (distance / 1.1) ** 2)
        w *= np.where(train.eng.eq(eng), 1.0, 0.2) * np.where(train.series.eq(series), 1.0, 0.4)
        if w @ w == 0:
            continue
        effective = w.sum() ** 2 / (w @ w)
        if effective < 8:
            continue
        w *= effective / w.sum()
        x = np.column_stack((ones, distance))
        expected = _ridge(x, traffic, w, np.array([0.0, 8.0]), slope=0.70)
        gap = observed - expected[0]
        if abs(gap) >= np.log(2):
            surprise = np.column_stack((ones, traffic - x @ expected))
            slope = _ridge(surprise, errors, w, np.array([12.0, 12.0]), slope=0.20)[1]
            shifts[i] = np.clip(gap * np.clip(slope, 0.0, 0.6), -0.3, 0.3)
    return shifts


def forecast(frame: pd.DataFrame, *, upcoming: pd.DataFrame | None = None) -> pd.DataFrame:
    """Replay development years, or score label-free future films from the same history."""
    rows = _prepare(frame)
    scored = rows.loc[rows.year.ge(START_EVAL_YEAR)].copy()
    if upcoming is not None:
        future = _prepare(upcoming, forward=True)
        if future.qid.isin(rows.qid).any():
            raise ValueError("A forecast film already exists in history")
        scored = pd.concat([scored, future], ignore_index=True)
    scored["base"] = scored.static.astype(float)
    scored["peer"] = np.nan
    for year in sorted(scored.year.unique()):
        cutoff = pd.Timestamp(date(int(year), 1, 1) - timedelta(days=28 + 180))
        current = scored.year.eq(year)
        promo = current & scored.campaign
        earlier = rows.loc[rows.release.lt(cutoff) & rows.campaign]
        scored.loc[promo, "base"] += _campaign(earlier, scored.loc[promo, CONTEXT + PROMOTION])
        readers = current & scored.traffic.notna()
        peers = scored.loc[
            scored.mature.lt(cutoff) & scored.traffic.notna() & scored.gross_usd.notna()
        ]
        scored.loc[current, "peer"] = scored.loc[current, "base"]
        scored.loc[readers, "peer"] += _audience(
            peers, scored.loc[readers, ["base", "traffic", "eng", "series"]], int(year)
        )
    if upcoming is not None:
        scored = scored.loc[scored.qid.isin(upcoming.qid)].copy()
    scored["forecast_usd"] = from_log_target(scored.peer)
    if not np.isfinite(scored.forecast_usd).all() or (scored.forecast_usd < 0).any():
        raise ValueError("Invalid forecast")
    return scored[["qid", "year", "forecast_usd"]].reset_index(drop=True)
