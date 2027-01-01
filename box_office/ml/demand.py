"""Four-week audience attention research. No receipts enter the index."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from box_office.eval_windows import ITERATION_END_YEAR, START_EVAL_YEAR, refuse_confirmation_years
from box_office.ml.franchise import cutoff
from box_office.ml.target import from_log_target, to_log_target

type Array = NDArray[np.float64]
DAYS = [f"day{i}" for i in range(84, 31, -1)]
LANGUAGES = ("en", "es", "fr", "de", "ja")
GENRES = ["animation", "family", "superhero", "horror"]
FILMS = ["screened", "qid", "release", "mature", "promo", "eng", "follow", *GENRES]
WINDOWS = ["qid", "language", "identified", "start", *DAYS]
MIN_PEERS = 15


def _panel(films: pd.DataFrame, windows: pd.DataFrame, future: pd.DataFrame | None) -> pd.DataFrame:
    if (
        not set(FILMS).issubset(films)
        or set(windows) != set(WINDOWS)
        or not windows.columns.is_unique
        or not films.columns.is_unique
    ):
        raise ValueError("Invalid film or daily schema")
    if films.empty or films.qid.duplicated().any() or windows.duplicated(["qid", "language"]).any():
        raise ValueError("Expected distinct films and edition windows")
    if films[FILMS].isna().any().any() or windows[WINDOWS].isna().any().any():
        raise ValueError("Omit unavailable windows rather than supplying partial records")
    refuse_confirmation_years(int(pd.to_datetime(films.release, format="%Y-%m-%d").dt.year.max()))
    x = films[FILMS].copy()
    if future is not None:
        required = [col for col in FILMS if col != "mature"]
        if set(future.columns) != set(required) or future.empty or future.isna().any().any():
            raise ValueError("Supply only complete, unlabelled future inputs")
        if (
            not pd.to_datetime(future.release, format="%Y-%m-%d")
            .dt.year.gt(ITERATION_END_YEAR)
            .all()
        ):
            raise ValueError("Expected future dates")
        x = pd.concat([x, future.assign(mature=future.release)], ignore_index=True)
        if x.qid.duplicated().any():
            raise ValueError("Duplicate future film")
    x["historical"] = x.qid.isin(films.qid)

    if not x.qid.map(lambda q: isinstance(q, str) and bool(q.strip())).all():
        raise ValueError("Missing identifier")
    if not windows.language.isin(LANGUAGES).all() or not windows.qid.isin(x.qid).all():
        raise ValueError("Unknown edition or film")
    if not windows.qid.isin(windows.loc[windows.language.eq("en"), "qid"]).all():
        raise ValueError("A screened English window is required")
    for col in ("release", "mature"):
        x[col] = pd.to_datetime(x[col], format="%Y-%m-%d")
    x["year"] = x.release.dt.year

    if (x.year < START_EVAL_YEAR).any() or (x.mature < x.release).any():
        raise ValueError("Invalid history dates")
    if not (
        x[["eng", "follow", *GENRES]].isin([0, 1]).all().all()
        and np.isfinite(x.promo).all()
        and (x.promo > 0).all()
    ):
        raise ValueError("Invalid promotion baseline or context")
    if (
        not x.screened.isin([True, False]).all()
        or not windows.qid.isin(x.loc[x.screened.eq(True), "qid"]).all()
    ):
        raise ValueError("Unscreened identity or possible earlier exposure")
    x["scale"] = to_log_target(x.promo)
    w = windows[WINDOWS].merge(x, on="qid", validate="m:1")
    if (
        not pd.to_datetime(w.start, format="%Y-%m-%d").eq(w.release - pd.Timedelta("84D")).all()
        or not pd.to_datetime(w.identified, format="%Y-%m-%d")
        .lt(w.release - pd.Timedelta("28D"))
        .all()
    ):
        raise ValueError("Invalid window or late identity")
    counts = w[DAYS].to_numpy(float)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError("Expected complete, nonnegative daily counts")
    w["level"] = np.log1p(np.median(counts, axis=1))
    w["late"] = np.log1p(np.median(counts[:, -14:], axis=1))
    w["growth"] = w.late - np.log1p(np.median(counts[:, -42:-14], axis=1))
    return w


def _rank(train: pd.DataFrame, current: pd.DataFrame, *, genres: bool) -> Array:
    """Compare attention residuals with earlier same-edition residuals."""
    context = ["scale", "year", "eng", "follow", *GENRES]
    if not genres:
        context = context[: -len(GENRES)]
    measures = ["level", "late", "growth"]
    x = train[context].to_numpy(float)
    y = train[measures].to_numpy(float)
    center = x.mean(axis=0)
    x -= center
    xt = current[context].to_numpy(float) - center
    coef = np.linalg.solve(
        x.T @ x + np.diag([6.0, 32.0, 6.0, 6.0] + [4.0] * (len(context) - 4)),
        x.T @ (y - y.mean(axis=0)),
    )
    prior = y - x @ coef
    test = current[measures].to_numpy(float) - xt @ coef
    diff = test[:, None, :] - prior[None, :, :]
    return 100 * ((diff > 0).mean(axis=1) + 0.5 * (diff == 0).mean(axis=1))


def audience_index(
    films: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    genres: bool = True,
    future: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Replay annual origins. Missing signals stay unrated, including cold starts."""
    w = _panel(films, windows, future)
    rows = (films if future is None else future)[["qid", "promo"]].copy().set_index("qid")
    rows["observed"] = w.groupby("qid").size().reindex(rows.index, fill_value=0)
    metrics = ["typical", "recent", "momentum"]
    w[metrics] = np.nan
    for _, group in w.groupby("language"):
        for year, current in group.groupby("year"):
            train = group.loc[group.historical & group.mature.lt(cutoff(int(str(year))))]
            if len(train) >= MIN_PEERS:
                w.loc[current.index, metrics] = _rank(train, current, genres=genres)
    w["sustained"] = (w.typical + w.recent) / 2
    en = w[w.language.eq("en")].set_index("qid")
    rows["english"] = en.typical
    available = w.loc[w.qid.isin(en.dropna(subset=["typical"]).index) & w.typical.notna()]
    grouped = available.groupby("qid")
    rows["rated"] = grouped.size().reindex(rows.index, fill_value=0)
    for lang in LANGUAGES:
        rows[lang] = available.loc[available.language.eq(lang)].set_index("qid").sustained
    rows["momentum"] = grouped.momentum.median()
    rows["demand"] = grouped.sustained.median()
    rows["with_growth"] = 0.8 * rows.demand + 0.2 * rows.momentum
    return rows.reset_index()


def adjust(baseline: pd.Series, score: pd.Series) -> pd.Series:
    """Test a fixed bounded log correction. Preserve every fallback exactly."""
    if (
        not baseline.index.equals(score.index)
        or not np.isfinite(baseline).all()
        or (baseline <= 0).any()
        or not score.dropna().between(0, 100).all()
    ):
        raise ValueError("Invalid or unaligned forecast and attention")
    shift = (score.fillna(50) - 50) * 0.005
    updated = from_log_target(to_log_target(baseline) + shift)
    return baseline.where(shift.eq(0), updated.clip(lower=0))


def forecast(
    films: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    future: pd.DataFrame | None = None,
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Optionally pool with a previously reviewed, eligible worldwide installment."""
    result = audience_index(films, windows, future=future)
    result["base_usd"] = result.promo
    if previous is not None:
        if (
            set(previous.columns) != {"qid", "last_usd"}
            or previous.qid.duplicated().any()
            or not previous.qid.isin(result.qid).all()
            or not np.isfinite(previous.last_usd).all()
            or not (previous.last_usd > 0).all()
        ):
            raise ValueError("Expected one positive reviewed predecessor per matched film")
        result = result.merge(previous, on="qid", how="left", validate="1:1")
        mask = result.last_usd.notna()
        result.loc[mask, "base_usd"] = from_log_target(
            (to_log_target(result.loc[mask, "promo"]) + to_log_target(result.loc[mask, "last_usd"]))
            / 2
        )
    result["forecast_usd"] = adjust(result.base_usd, result.demand)
    return result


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
