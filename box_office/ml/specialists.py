"""Experimental four-week corrections on point-in-time expert forecasts."""

import math

import numpy as np
import pandas as pd

from box_office.ml.target import from_log_target, to_log_target


def _positive(values: pd.Series) -> None:
    if not np.isfinite(values).all() or values.le(0).any():
        raise ValueError("Invalid scale or estimate")


def _score(values: pd.Series) -> pd.Series:
    if not values.dropna().between(0, 100).all():
        raise ValueError("Expected a score in [0, 100]")
    return values.fillna(50)


def _series(rows: pd.DataFrame) -> pd.Series:
    """Apply the one-hit and series trajectory adjustments on the log scale."""
    for x in (rows.series_usd, rows.last_usd, rows.proxy_cost, rows.gap, rows.observations):
        _positive(x)
    n = rows.observations
    if n.mod(1).ne(0).any() or rows.gap.mod(1).ne(0).any():
        raise ValueError("Expected integer count and reference age")
    history = rows[["growth", "new_series_gross_top", "new_series_gross_latest"]]
    if not np.isfinite(history).all().all():
        raise ValueError("Invalid franchise history")
    windfall = (np.log(rows.last_usd / rows.proxy_cost) - math.log(5)).clip(0, 1.3)
    peak = (rows.new_series_gross_top - rows.new_series_gross_latest).clip(0, 1)
    trend = rows.growth.clip(-0.65, 0.65)
    wear = (n - 2).clip(0, 3) / 3
    recent = rows.gap.lt(10)
    return (
        to_log_target(rows.series_usd)
        - 0.20 * windfall * n.eq(1)
        + (0.11 * trend - 0.11 * peak - 0.06 * wear) * recent
    )


def _general(rows: pd.DataFrame) -> pd.Series:
    """The channel forecast already contains the regional and release adjustments."""
    _positive(rows.channel_usd)
    signal = (
        rows.new_director_gross_latest + rows.new_studio_gross_typ
    ) / 2 - rows.new_actor_gross_typ
    support = rows.new_studio_gross_typ - 0.75 - rows.logb
    return to_log_target(rows.channel_usd) + 0.15 * (
        signal.clip(-2, 2) / 2 + support.clip(-1, 1)
    ).clip(lower=0)


def proposals(rows: pd.DataFrame) -> pd.DataFrame:
    """Compare the locked alternatives with two post-hoc controls.

    Paths come from forecast_paths.route. Inputs are same-horizon predictions
    from earlier folds. reach is log1p of dated language-link counts. en is
    sustained English interest and demand includes growth. Use nulls for
    unmeasured signals. No test receipt or calendar-dependent choice enters.
    """
    if rows.empty or not rows.index.is_unique:
        raise ValueError("Expected distinct forecast rows")
    allowed = {"direct", "linked", "general", "low_budget", "unknown_budget", "fallback"}
    if not rows.path.isin(allowed).all():
        raise ValueError("Unknown path")
    _positive(rows.policy)
    _positive(rows.benchmark)
    _positive(rows.cost.dropna())
    base = to_log_target(rows.policy)
    proposed = base.copy()
    reference = base.copy()
    limited = base.copy()
    for path, g in rows.groupby("path", observed=True):
        i = g.index
        if path == "fallback":
            continue
        if path == "direct":
            proposed.loc[i] = _series(g)
            reference.loc[i] = to_log_target(g.series_usd)
        elif path == "general":
            if not g.adapt.isin([0, 1]).all() or not g.cost.ge(1e7 - 0.01).all():
                raise ValueError("Missing adaptation flag or budget")
            proposed.loc[i] = _general(g)
            reference.loc[i] = to_log_target(g.benchmark)
        else:
            if not np.isfinite(g.reach.dropna()).all() or g.reach.lt(0).any():
                raise ValueError("Invalid language coverage")
            if path == "linked":
                pulse = (_score(g.en) - 50) / 50
                coverage = (g.reach - 3).clip(-1.5, 0.75).fillna(0)
                proposed.loc[i] = base.loc[i] + 0.30 * pulse + 0.18 * coverage
            elif path == "low_budget":
                if not g.cost.lt(1e7).all():
                    raise ValueError("Invalid low budget")
                _positive(g.return_usd)
                _positive(g.bias_usd)
                pulse = ((_score(g.demand) - 50) / 50).clip(lower=0)
                coverage = (g.reach - math.log(2)).clip(0, 1).fillna(0)
                proposed.loc[i] = 0.5 * (
                    to_log_target(g.return_usd) + to_log_target(g.bias_usd)
                ) + 0.8 * np.minimum(pulse, coverage)
            elif path == "unknown_budget":
                if g.cost.notna().any():
                    raise ValueError("Unknown budget path received a cost")
                _positive(g.imputed_blend_usd)
                pulse = ((_score(g.demand) - 50) / 30).clip(-1, 1)
                coverage = (g.reach - 1.25).clip(-1, 2).fillna(0)
                adjustment = 0.2 * (pulse + coverage)
                proposed.loc[i] = to_log_target(g.imputed_blend_usd) + adjustment
                limited.loc[i] = base.loc[i] + 0.5 * adjustment

    # Follow-ups to the initial trials. Avoid a sudden jump at a single budget.
    capped = reference + 0.5 * (proposed - reference).clip(-0.35, 0.35)
    bound = rows.path.isin(["direct", "linked"])
    limited.loc[bound] = capped.loc[bound]
    general = rows.path.eq("general")
    if general.any():
        adaptation = rows.loc[general, "adapt"].eq(1)
        limited.loc[general] = reference[general].where(
            ~adaptation, 0.5 * (base[general] + proposed[general])
        )
    share = ((rows.cost.fillna(0) - 60e6) / 60e6).clip(0, 1)
    smooth = limited + share * (proposed - limited)
    result = pd.DataFrame(
        {
            "proposal": from_log_target(proposed),
            "capped": from_log_target(capped),
            "graduated": from_log_target(smooth),
        }
    )
    for column in result:
        _positive(result[column])
        result.loc[rows.path.eq("fallback"), column] = rows.loc[rows.path.eq("fallback"), "policy"]
    return result
