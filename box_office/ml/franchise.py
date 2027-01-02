"""Reviewed release lineages and a pooled, early worldwide retention estimator."""

import math
from datetime import date, timedelta
from typing import Literal

import numpy as np
import pandas as pd

from box_office.eval_windows import refuse_confirmation_years
from box_office.ml import early
from box_office.ml.target import from_log_target, to_log_target

SERIES = [*early.SERIES, "follow", "strength", "count"]
EMPTY = dict.fromkeys(SERIES, 0.0) | {"new_series_years_since": 20.0, "new_series_scale_share": 0.2}
MIN_COST = 10e6 - 0.01


def cutoff(year: int) -> pd.Timestamp:
    return pd.Timestamp(date(year, 1, 1) - timedelta(days=208))


def _aligned(rows: pd.DataFrame, mapping: pd.DataFrame, schema: list[str]) -> pd.DataFrame:
    if (
        rows.empty
        or not rows.qid.is_unique
        or rows.qid.isna().any()
        or sorted(mapping.columns) != sorted(schema)
        or not mapping.qid.is_unique
        or set(rows.qid) != set(mapping.qid)
    ):
        raise ValueError("Expected complete, unique reviewed identities")
    return rows.merge(mapping, on="qid", validate="one_to_one", sort=False)


def _track(prior: pd.DataFrame, year: int) -> dict[str, float | str]:
    """Nonfinancial releases can never reset the age of a measured outcome."""
    known = prior.dropna(subset=["worldwide_usd"]).sort_values(["release", "prior_id"])
    if known.empty:
        raise ValueError("No measured prior worldwide gross")
    gross = known.worldwide_usd
    costs = known.budget_usd.dropna()
    return {
        "previous": known.prior_id.iloc[-1],
        "last_usd": gross.iloc[-1],
        "growth": math.log(gross.iloc[-1] / gross.iloc[-2]) if len(gross) > 1 else 0,
        "typical": math.log(gross.tail(3).median() / gross.iloc[-1]),
        "gap": year - int(known.release.dt.year.iloc[-1]),
        "observations": len(gross),
        "previous_cost": costs.iloc[-1] if len(costs) else np.nan,
        "proxy_cost": costs.tail(3).median() if len(costs) else np.nan,
    }


def _priors(rows: pd.DataFrame) -> pd.DataFrame:
    return rows[["qid", "first_date", "cost", "gross_usd"]].rename(
        columns={
            "qid": "prior_id",
            "first_date": "release",
            "cost": "budget_usd",
            "gross_usd": "worldwide_usd",
        }
    )


def reviewed_releases(history: pd.DataFrame, lineage: pd.DataFrame) -> pd.DataFrame:
    """Align the financial history once, before applying either forecast clock."""
    rows = _aligned(history, lineage, ["qid", "first_date", "lineage_id"])
    rows["first_date"] = pd.to_datetime(rows.first_date, format="%Y-%m-%d")
    if not rows.first_date.dt.year.eq(rows.year).all():
        raise ValueError("Inconsistent historical year")
    refuse_confirmation_years(int(rows.year.max()))
    if not np.isfinite(rows.gross_usd).all() or not rows.gross_usd.gt(0).all():
        raise ValueError("Invalid worldwide gross")
    rows["cost"] = np.where(rows.missing.eq(0), 40e6 * np.exp(rows.logb), np.nan)
    rows["lineage_id"] = rows.lineage_id.replace("", np.nan)
    return rows


def rebuild(history: pd.DataFrame, lineage: pd.DataFrame) -> pd.DataFrame:
    """Replace every inherited series feature. Blank reviewed IDs mean no linked prior."""
    rows = reviewed_releases(history, lineage)
    blocks: list[dict[str, float | str]] = [dict(EMPTY) for _ in range(len(rows))]
    for _, films in rows.groupby("lineage_id"):
        prior = _priors(films)
        for i, year in zip(films.index, films.year, strict=True):
            eligible = prior.loc[prior.release.lt(cutoff(int(year)))]
            if not eligible.empty:
                blocks[i] = early.series_features(eligible, int(year)) | _track(eligible, int(year))
    features = pd.DataFrame(blocks)
    if "last_usd" not in features:
        raise ValueError("No mature franchise history")
    return pd.concat([rows.drop(columns=SERIES), features], axis=1)


def retention_design(rows: pd.DataFrame) -> early.Array:
    return np.column_stack(
        [
            np.log(rows.last_usd),
            rows.typical.clip(-1, 1),
            rows.growth.clip(-1, 1),
            np.log(rows.observations),
            np.log(rows.gap),
            np.log(rows.cost / rows.previous_cost).clip(-1.5, 1.5),
            np.log(rows.previous_cost),
            rows[["animation", "new_imdb_animation"]].max(axis=1),
            rows.year,
        ]
    ).astype(float)


type Variant = Literal["specialist", "direct", "hierarchy"]


def _augmented(rows: pd.DataFrame, variant: Variant) -> early.Array:
    base = retention_design(rows)
    if variant == "specialist":
        return base
    keys = ["series_score"]
    if variant == "hierarchy":
        keys.extend(["brand_score", "umbrella_score", "trend", "branch"])
    return np.column_stack([base, rows[keys].fillna(50).to_numpy(float)])


def retention(
    train: pd.DataFrame, test: pd.DataFrame, *, variant: Variant = "specialist"
) -> early.Array:
    """Pool follow-ups across identities. Only the response uses current gross."""
    refuse_confirmation_years(int(train.year.max()))
    if test.empty:
        raise ValueError("Empty retention test")
    if train.first_date.max() >= cutoff(int(test.year.min())):
        raise ValueError("Immature training outcomes")
    fit = train.loc[train.cost.ge(MIN_COST) & train.previous_cost.ge(MIN_COST)]
    if fit.empty or not test.previous_cost.gt(0).all() or not test.cost.ge(MIN_COST).all():
        raise ValueError("Missing commercial training or scenario inputs")
    x = _augmented(fit, variant)
    z = _augmented(test, variant)
    y = to_log_target(fit.gross_usd.to_numpy(float)) - to_log_target(fit.last_usd.to_numpy(float))
    base = np.where(fit.year.isin([2020, 2021]), 0.25, 1.0)
    change = fit_change(x, y, base, z)
    result = from_log_target(to_log_target(test.last_usd.to_numpy(float)) + change)
    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("Invalid retention prediction")
    return result


def fit_change(x: early.Array, y: early.Array, base: early.Array, z: early.Array) -> early.Array:
    """Robust log retention. The caller supplies only eligible training examples."""
    center, scale = x.mean(axis=0), x.std(axis=0).clip(0.1)
    x = np.column_stack([np.ones(len(x)), ((x - center) / scale).clip(-3, 3)])
    z = np.column_stack([np.ones(len(z)), ((z - center) / scale).clip(-3, 3)])
    penalty = np.diag([0.0] + [20.0] * (x.shape[1] - 1))
    weights = base
    coef = np.zeros(x.shape[1])
    for _ in range(4):
        weighted = x.T * weights
        coef = np.linalg.solve(weighted @ x + penalty, weighted @ y)
        weights = base * np.minimum(1.0, 0.5 / np.maximum(abs(y - x @ coef), 1e-8))
    return z @ coef


def forecast(
    history: pd.DataFrame,
    lineage: pd.DataFrame,
    films: pd.DataFrame,
    routing: pd.DataFrame,
    prior: pd.DataFrame,
    supplements: pd.DataFrame,
    *,
    strength: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Audit the original forward links against the reviewed map before scoring."""
    clean = rebuild(history, lineage)
    future = _aligned(films, routing, ["qid", "lineage_id", "basis"])
    if not future.basis.isin(["proxy", "series"]).all() or future.lineage_id.isna().any():
        raise ValueError("Unreviewed forward basis")
    if (
        supplements.prior_id.isin(history.qid).any()
        or supplements.prior_id.duplicated().any()
        or not supplements.lineage_id.isin(future.lineage_id).all()
    ):
        raise ValueError("Conflicting supplemental identities")
    old = early.forecast_early(history, films, prior)
    tracks = []
    for row in future.itertuples():
        members = clean.loc[clean.lineage_id.eq(row.lineage_id)]
        extra = supplements.loc[supplements.lineage_id.eq(row.lineage_id)].drop(
            columns="lineage_id"
        )
        expected = _priors(members)
        expected["release"] = expected.release.dt.strftime("%Y-%m-%d")
        if not extra.empty:
            expected = pd.concat([expected, extra], ignore_index=True)
        actual = prior.loc[prior.qid.eq(row.qid)].drop(columns="qid")
        expected = expected.set_index("prior_id").sort_index()
        seen = actual.set_index("prior_id").sort_index()
        amounts = ["budget_usd", "worldwide_usd"]
        if (
            row.proxy_qid not in set(members.qid)
            or not expected.release.equals(seen.release)
            or not np.allclose(expected[amounts], seen[amounts], atol=0.01, rtol=0, equal_nan=True)
        ):
            raise ValueError(f"Unverified or missing predecessor for {row.qid}")
        actual["release"] = pd.to_datetime(actual.release)
        tracks.append(_track(actual, pd.Timestamp(str(row.release)).year))
    fixed = early.forecast_early(clean[early.HISTORY], films, prior)
    test = pd.concat([future, pd.DataFrame(tracks)], axis=1).assign(
        cost=future.budget_usd, year=pd.to_datetime(future.release).dt.year
    )
    output = test[
        ["qid", "lineage_id", "basis", "budget_usd", "previous", "last_usd", "gap", "observations"]
    ].assign(
        original=old.forecast_usd, corrected=fixed.forecast_usd, specialist=retention(clean, test)
    )

    if strength is not None:
        fit = clean.merge(strength, on="qid", how="left", validate="one_to_one")
        future_inputs = test.merge(strength, on="qid", how="left", validate="one_to_one")
        if fit.branch.isna().any() or future_inputs.branch.isna().any():
            raise ValueError("Missing historical or future strength inputs")
        output["direct"] = retention(fit, future_inputs, variant="direct")
        output["hierarchy"] = retention(fit, future_inputs, variant="hierarchy")
    return output


def dated_tracks(rows: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct each release's own predecessor set before fitting any rolling model."""
    records = []
    for _, group in rows.groupby("lineage_id"):
        prior = _priors(group)
        for _, row in group.iterrows():
            ready = group.loc[group.maturity.lt(row.issue)]
            if ready.empty:
                continue
            block = _track(prior.loc[ready.index], int(row.year))
            latest = ready.loc[ready.qid.eq(block["previous"])].iloc[0]
            block["gap"] = max(1, int(row.year - latest.year))
            records.append(
                dict(
                    qid=row.qid,
                    prior_date=latest.first_date,
                    prior_maturity=latest.maturity,
                    **block,
                )
            )
    if not records:
        raise ValueError("No mature franchise history for this lead")
    return rows.merge(pd.DataFrame(records), on="qid", how="left", validate="one_to_one")
