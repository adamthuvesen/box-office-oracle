"""Offline tail risks around an existing pre-release gross estimate."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from box_office.eval_windows import refuse_confirmation_years
from box_office.ml.target import from_log_target, to_log_target

type Array = NDArray[np.float64]
TAIL = 1.5


@dataclass(frozen=True)
class Risk:
    collapse: Array
    breakout: Array
    prior_collapse: float
    prior_breakout: float
    adjusted: Array
    linear: Array


def events(base: Array, actual: Array) -> Array:
    """Compare nominal world grosses using reciprocal thresholds."""
    if base.shape != actual.shape or base.ndim != 1:
        raise ValueError("Mismatched gross vectors")
    if not (
        np.isfinite(base).all()
        and np.isfinite(actual).all()
        and (base > 0).all()
        and (actual > 0).all()
    ):
        raise ValueError("Expected finite positive worldwide amounts")
    return np.where(actual >= TAIL * base, 1.0, np.where(actual <= base / TAIL, -1.0, 0.0))


def assess(
    *,
    issue_year: int,
    years: Array,
    features: Array,
    base: Array,
    actual: Array,
    query: Array,
    forecasts: Array,
) -> Risk:
    """Caller screens as-of features. Missing values use the training median."""
    if (
        not len(years)
        or years.shape != base.shape
        or not np.isfinite(years).all()
        or np.any(years != np.floor(years))
    ):
        raise ValueError("Invalid training years")
    refuse_confirmation_years(int(years.max()))
    if years.max() > issue_year - 2 or np.isin(years, [2020, 2021]).any():
        raise ValueError("Training outside the designated window")
    if (
        features.ndim != 2
        or len(features) != len(years)
        or query.shape != (len(forecasts), features.shape[1])
    ):
        raise ValueError("Incompatible signal matrix")
    if np.isinf(features).any() or np.isinf(query).any():
        raise ValueError("Infinite signal")
    events(forecasts, forecasts)
    labels = events(base, actual)
    low = float(np.mean(labels < 0))
    high = float(np.mean(labels > 0))
    keep = np.isfinite(features).sum(axis=0) >= 10
    x = features[:, keep]
    z = query[:, keep]
    if len(labels) < 30 or not keep.any() or min(np.sum(labels == k) for k in (-1, 0, 1)) < 4:
        return Risk(
            np.full_like(forecasts, low, dtype=float),
            np.full_like(forecasts, high, dtype=float),
            low,
            high,
            forecasts.copy(),
            forecasts.copy(),
        )
    center = np.nanmedian(x, axis=0)
    scale = np.maximum(np.nanstd(x, axis=0), 0.15)
    x = np.nan_to_num((x - center) / scale).clip(-3, 3)
    z = np.nan_to_num((z - center) / scale).clip(-3, 3)
    clf = LogisticRegression(C=1 / 25, max_iter=300).fit(x, labels)
    probs = np.asarray(clf.predict_proba(z), dtype=float)
    delta = 0.6 * ((probs[:, 2] - high) - (probs[:, 0] - low))
    residual = (to_log_target(actual) - to_log_target(base)).clip(-0.7, 0.7)
    weights = np.linalg.solve(x.T @ x + 25 * np.eye(x.shape[1]), x.T @ (residual - residual.mean()))

    def apply(shift: Array) -> Array:
        return from_log_target(to_log_target(forecasts) + shift.clip(-0.20, 0.20))

    return Risk(probs[:, 0], probs[:, 2], low, high, apply(delta), apply(z @ weights))
