"""Historical release-by-release evaluation with a separate, never-fitted recent panel."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from box_office.eval_windows import START_EVAL_YEAR, refuse_confirmation_years
from box_office.ml.franchise import (
    MIN_COST,
    dated_tracks,
    fit_change,
    retention_design,
    reviewed_releases,
)
from box_office.ml.origins import MATURITY_DAYS, issue_date, mature_on
from box_office.ml.target import from_log_target, to_log_target

MODELS = ("expanding", "ten_year", "fifteen_year", "decay", "blend")
MIN_TRAIN = 20


def archive(history: pd.DataFrame, lineage: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Whitelist inputs. Never inherit precomputed franchise or cast statistics."""
    fields = [
        "qid",
        "year",
        "gross_usd",
        "missing",
        "logb",
        "animation",
        "new_imdb_animation",
        "eng",
    ]
    rows = reviewed_releases(history[fields], lineage)
    if set(catalog.qid) != set(rows.qid) or not catalog.qid.is_unique:
        raise ValueError("Incomplete brand mapping")
    rows = rows.merge(catalog[["qid", "brand"]], on="qid", validate="one_to_one")
    if (
        rows.first_date.isna().any()
        or not rows[["eng", "missing", "animation", "new_imdb_animation"]].isin([0, 1]).all().all()
        or rows.loc[rows.lineage_id.notna(), "brand"].isna().any()
        or rows.dropna(subset=["lineage_id"]).duplicated(["lineage_id", "first_date"]).any()
    ):
        raise ValueError("Ambiguous historical inputs")
    costs = rows.loc[rows.missing.eq(0), "cost"]
    if not np.isfinite(costs).all() or not costs.gt(0).all():
        raise ValueError("Invalid reported cost")
    rows["maturity"] = pd.to_datetime([mature_on(t.date()) for t in rows.first_date])
    if "known_on" in history:
        verified = pd.to_datetime(history.set_index("qid").known_on, format="%Y-%m-%d")
        dates = rows.qid.map(verified)
        rows["maturity"] = rows.maturity.mask(dates.gt(rows.maturity), dates)
    return rows.sort_values(["first_date", "qid"]).reset_index(drop=True)


def dated_panel(rows: pd.DataFrame, lead: int) -> pd.DataFrame:
    """Construct time-safe feature rows even for the earlier movies used to train."""
    refuse_confirmation_years(int(rows.year.max()))
    if (
        not rows.first_date.dt.year.eq(rows.year).all()
        or not rows.maturity.ge(rows.first_date + timedelta(days=MATURITY_DAYS)).all()
    ):
        raise ValueError("Invalid archive calendar")
    issues = pd.to_datetime([issue_date(t.date(), lead) for t in rows.first_date])
    result = dated_tracks(rows.assign(issue=issues))
    first = result.groupby("lineage_id").first_date.transform("min")
    result["status"] = np.select(
        [
            result.lineage_id.isna(),
            first.eq(result.first_date),
            result.previous.isna(),
            result.proxy_cost.isna(),
            result.proxy_cost.lt(MIN_COST),
        ],
        ["unassigned", "first_in_series", "immature", "no_prior_cost", "low_prior_cost"],
        default="eligible",
    )
    return result


def recent_cases(rows: pd.DataFrame, lead: int) -> pd.DataFrame:
    """One fixed prior per film. Never swap in a later one."""
    out = rows.copy()
    out["first_date"] = pd.to_datetime(out.opening, format="%Y-%m-%d")
    out["year"] = out.first_date.dt.year
    out["prior_date"] = pd.to_datetime(out.prior_date, format="%Y-%m-%d")
    amounts = out[["gross_usd", "last_usd", "cost", "previous_cost", "observations", "gap"]]
    if (
        not out.first_date.add(timedelta(days=MATURITY_DAYS))
        .lt(pd.Timestamp(datetime.now(UTC).date()))
        .all()
        or ("title" in out and out.duplicated(["title", "opening"]).any())
        or not out.year.between(2024, 2026).all()
        or out.qid.isna().any()
        or not out.qid.is_unique
        or out.brand.isna().any()
        or not out.cohort.isin(["core", "supplemental"]).all()
        or not out.prior_date.lt(out.first_date).all()
        or not np.isfinite(amounts).all().all()
        or not amounts.gt(0).all().all()
        or not out.animation.isin([0, 1]).all()
    ):
        raise ValueError("Invalid recent panel")
    out["issue"] = pd.to_datetime([issue_date(t.date(), lead) for t in out.first_date])
    out["prior_maturity"] = pd.to_datetime([mature_on(t.date()) for t in out.prior_date])
    out["new_imdb_animation"] = out.animation
    out["proxy_cost"] = out.cost
    out["status"] = np.select(
        [out.prior_maturity.ge(out.issue), out.cost.lt(MIN_COST)],
        ["immature", "low_prior_cost"],
        default="eligible",
    )
    return out


def evaluate(
    rows: pd.DataFrame,
    lead: int,
    recent: pd.DataFrame | None = None,
    *,
    history_from: int = START_EVAL_YEAR,
) -> pd.DataFrame:
    """Fit on mature commercial follow-ups only. Each prediction uses a prior cost proxy."""
    if history_from > START_EVAL_YEAR:
        raise ValueError("Earlier examples cannot replace the evaluation population")
    panel = dated_panel(rows, lead)
    train = panel.loc[panel.cost.ge(MIN_COST) & panel.previous_cost.ge(MIN_COST)].copy()
    test = panel.loc[panel.year.ge(history_from)].drop(columns="maturity")
    test["cohort"] = np.where(test.year.isin([2020, 2021]), "disruption", "development")
    test.loc[test.year.lt(START_EVAL_YEAR), "cohort"] = "history"
    if recent is not None:
        if set(recent.qid).intersection(rows.qid):
            raise ValueError("Recent film is already in development data")
        test = pd.concat([test, recent_cases(recent, lead)], ignore_index=True)
    test = test.reset_index(drop=True)
    targets = test.loc[test.status.eq("eligible")].copy()
    if targets.empty or train.empty:
        raise ValueError("No eligible forecasts")
    targets["cost"] = targets.proxy_cost
    x, z = retention_design(train), retention_design(targets)
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Invalid retention inputs")
    y = to_log_target(train.gross_usd.to_numpy(float)) - to_log_target(
        train.last_usd.to_numpy(float)
    )
    weights = np.where(train.year.isin([2020, 2021]), 0.25, 1.0)
    maturity = train.maturity.to_numpy(dtype="datetime64[D]")
    opened = train.first_date.to_numpy(dtype="datetime64[D]")
    scores = []
    for i in range(len(targets)):
        row = targets.iloc[i]
        issue = np.datetime64(row.issue.date(), "D")
        age = (issue - opened).astype(float) / 365.2425
        use = maturity < issue
        if not row.prior_maturity < row.issue:
            raise ValueError("Immature predecessor")
        score: dict[str, object] = {
            "qid": row.qid,
            "last_maturity": maturity[use].max() if use.any() else None,
        }
        anchor = to_log_target(float(row.last_usd))
        for name, mask in (
            ("expanding", use),
            ("ten_year", use & (age <= 10)),
            ("fifteen_year", use & (age <= 15)),
            ("decay", use),
        ):
            w = weights[mask]
            if name == "decay" and len(w):
                w = w * np.exp2(-age[mask] / 8)
                w *= weights[mask].sum() / w.sum()
            change = (
                fit_change(x[mask], y[mask], w, z[i : i + 1])[0] if mask.sum() >= MIN_TRAIN else 0.0
            )
            score[name] = from_log_target(anchor + float(change))
            if name == "expanding":
                score["blend"] = from_log_target(anchor + float(change) / 2)
            if name != "decay":
                score[name + "_n"] = int(mask.sum())

        scores.append(score)
    fields = [
        "qid",
        "cohort",
        "year",
        "brand",
        "first_date",
        "issue",
        "status",
        "previous",
        "prior_date",
        "prior_maturity",
        "observations",
        "gap",
        "proxy_cost",
        "last_usd",
        "gross_usd",
        "animation",
        "new_imdb_animation",
        "eng",
    ]
    result = test[fields].merge(pd.DataFrame(scores), how="left", on="qid", validate="one_to_one")
    result["animated"] = result[["animation", "new_imdb_animation"]].max(axis=1).eq(1)
    result["date_flag"] = result.first_date.dt.strftime("%m-%d").eq(
        "01-01"
    ) | result.prior_date.dt.strftime("%m-%d").eq("01-01")
    return result.assign(lead=lead)


def market(rows: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Coverage benchmark for every historical title, even without a commercial prior."""
    times = rows.maturity.to_numpy(dtype="datetime64[D]")
    gross = rows.gross_usd.to_numpy(float)
    english = rows.eng.to_numpy()
    animated = rows[["animation", "new_imdb_animation"]].max(axis=1).eq(1).to_numpy()
    history = test.loc[test.cohort.isin(["development", "disruption"])].copy()
    predictions = []
    for row in history.itertuples():
        available = times < np.datetime64(str(row.issue), "D")
        like = available & (english == row.eng) & (animated == row.animated)
        if not available.any():
            raise ValueError("No mature market history")
        global_median = np.median(gross[available])
        matched = np.median(gross[like]) if like.sum() >= MIN_TRAIN else global_median
        predictions.append((global_median, matched, int(like.sum())))
    history[["market_usd", "matched_usd", "matched_n"]] = predictions
    return history[
        [
            "qid",
            "year",
            "cohort",
            "status",
            "lead",
            "issue",
            "eng",
            "gross_usd",
            "market_usd",
            "matched_usd",
            "matched_n",
        ]
    ]
