"""Dated commercial strength. A primary path assigns each film to at most one peer pool."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from box_office.eval_windows import ITERATION_END_YEAR, refuse_confirmation_years
from box_office.ml.franchise import cutoff

LEVELS = ["series", "brand", "umbrella"]
WEIGHTS = {
    "power": 0.30,
    "consistency": 0.15,
    "momentum": 0.15,
    "attention": 0.15,
    "longevity": 0.10,
    "reach": 0.10,
    "resilience": 0.05,
}


@dataclass(frozen=True)
class Evidence:
    year: int
    power: float
    attention: float
    reach: float


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else np.nan


def score(history: Iterable[Evidence]) -> dict[str, float]:
    """Ordered prior releases only. Missing measurements stay blank in the breakdown."""
    items = list(history)
    if not items:
        return {"n": 0, "score": np.nan, "momentum": np.nan}
    powers = np.array([r.power for r in items])
    views = [r.attention for r in items if np.isfinite(r.attention)]
    reach = [r.reach for r in items if np.isfinite(r.reach)]
    n = len(items)
    changes = np.diff(powers)
    years = items[-1].year - items[0].year
    signals = {
        "power": float(powers.mean()),
        "consistency": max(0.0, 100 - 2 * float(powers.std())) if n > 1 else np.nan,
        "momentum": float(np.clip(50 + changes[-2:].mean(), 0, 100)) if n > 1 else np.nan,
        "attention": _mean(views),
        "longevity": min(100.0, 10.0 * years) if n > 1 else np.nan,
        "reach": _mean(reach),
        "resilience": float(np.clip(100 + changes.min(), 0, 100)) if n > 1 else np.nan,
    }
    counts = {"power": n, "attention": len(views), "reach": len(reach), "momentum": min(2, n - 1)}
    total = 50.0
    for key, weight in WEIGHTS.items():
        count = counts.get(key, n - 1)
        if count:
            total += weight * (signals[key] - 50) * count / (count + 0.5)
    return signals | {
        "score": total,
        "n": n,
        "views_n": len(views),
        "reach_n": len(reach),
        "first_year": items[0].year,
        "last_year": items[-1].year,
    }


def validate_paths(paths: pd.DataFrame, ids: pd.Series) -> None:
    if (
        sorted(paths.columns) != sorted(["qid", *LEVELS])
        or not paths.qid.is_unique
        or paths.qid.isna().any()
        or set(paths.qid) != set(ids)
        or not ids.is_unique
    ):
        raise ValueError("Expected complete unique strength paths")
    if (
        paths[LEVELS].isin([""]).any().any()
        or paths.series.isna().ne(paths.brand.isna()).any()
        or (paths.umbrella.notna() & paths.brand.isna()).any()
        or paths.groupby("series").brand.nunique().gt(1).any()
        or paths.groupby("brand").umbrella.nunique(dropna=False).gt(1).any()
    ):
        raise ValueError("Ambiguous or incomplete hierarchy")


def _ranked(pool: pd.DataFrame) -> pd.DataFrame:
    """Rank against available archive peers from the release year and preceding six years."""
    frame = pool.sort_values(["first_date", "qid"]).reset_index(drop=True)
    years = frame.year.to_numpy(int)
    for key, source in (("power", "gross_usd"), ("attention", "traffic"), ("reach", "ratio")):
        values = frame[source].to_numpy(float)
        ranks = np.full(len(frame), np.nan)
        for year in np.unique(years):
            peers = (years >= year - 6) & (years <= year) & np.isfinite(values)
            if peers.sum() < 5:
                continue
            ordered = np.sort(values[peers])
            valid = (years == year) & peers
            left = np.searchsorted(ordered, values[valid])
            right = np.searchsorted(ordered, values[valid], side="right")
            ranks[valid] = 50 * (left + right) / len(ordered)
        frame[key] = ranks
    return frame.loc[frame.brand.notna() & frame.power.notna()]


def _pools(pool: pd.DataFrame) -> dict[tuple[str, str], dict[str, Evidence]]:
    groups: dict[tuple[str, str], dict[str, Evidence]] = {}
    for row in _ranked(pool).to_dict("records"):
        item = Evidence(row["year"], row["power"], row["attention"], row["reach"])
        for level in LEVELS:
            if pd.notna(row[level]):
                groups.setdefault((level, row[level]), {})[row["qid"]] = item
    return groups


def profiles(
    history: pd.DataFrame, paths: pd.DataFrame, signals: pd.DataFrame, targets: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate dynamic features for targets and independent full-group ratings by year."""
    validate_paths(paths, pd.concat([history.qid, targets.qid]).drop_duplicates())
    if (
        not targets.qid.is_unique
        or not history.qid.is_unique
        or not signals.qid.is_unique
        or set(signals.qid) != set(history.qid)
        or sorted(signals.columns) != ["qid", "traffic", "us_tag"]
    ):
        raise ValueError("Misaligned strength evidence")
    refuse_confirmation_years(int(history.year.max()))
    if (
        not history.first_date.dt.year.eq(history.year).all()
        or not history.year.mod(1).eq(0).all()
        or not history.gross_usd.gt(0).all()
        or not np.isfinite(history.gross_usd).all()
    ):
        raise ValueError("Invalid history")
    archive = (
        history[["qid", "year", "first_date", "gross_usd"]]
        .merge(paths, on="qid")
        .merge(signals, on="qid")
    )
    if (
        archive.us_tag.notna() & (~archive.us_tag.gt(0) | archive.us_tag.gt(archive.gross_usd))
    ).any() or not np.isfinite(archive.traffic.dropna()).all():
        raise ValueError("Invalid reach or attention")
    archive["ratio"] = archive.gross_usd / archive.us_tag
    query = targets[["qid", "year"]].merge(paths, on="qid")
    matched = query.merge(archive[["qid", "year"]], on="qid")
    if (
        not matched.year_x.eq(matched.year_y).all()
        or not query.year.mod(1).eq(0).all()
        or query.year.between(ITERATION_END_YEAR + 1, 2026).any()
    ):
        raise ValueError("Unexpected issue year")
    ratings = []
    features = []
    for year, items in query.groupby("year"):
        groups = _pools(archive.loc[archive.first_date.lt(cutoff(int(items.year.iloc[0])))])
        for (level, name), members in groups.items():
            ratings.append({"year": year, "level": level, "name": name, **score(members.values())})
        for row in items.to_dict("records"):
            values = {"qid": row["qid"]}
            seen: set[str] = set()
            for level in LEVELS:
                members = groups.get((level, row[level]), {})
                stats = score(v for k, v in members.items() if k not in seen)
                seen.update(members)
                values[level + "_score"] = stats["score"]
                values[level + "_n"] = stats["n"]
                if level == "series":
                    values["trend"] = stats["momentum"]
            values["branch"] = int(values["series_n"] == 0 and values["brand_n"] > 0)
            features.append(values)
    return pd.DataFrame(features), pd.DataFrame(ratings)
