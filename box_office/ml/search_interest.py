"""Offline replay of paired, public Google Trends comparison exports."""

import csv
from dataclasses import dataclass
from datetime import date, timedelta
from math import isfinite, log
from pathlib import Path
from statistics import median

import pandas as pd

from box_office.eval_windows import refuse_confirmation_years
from box_office.ml.target import from_log_target, to_log_target

REFERENCE = "movie trailers"
DAYS = 42


@dataclass(frozen=True)
class Interest:
    """Relative units are comparable only inside one chart."""

    preceding: float
    recent: float
    typical: float
    sparse_days: int

    @property
    def growth(self) -> float | None:
        if min(self.preceding, self.recent) < 2:
            return None
        return log(self.recent / self.preceding)

    @property
    def shift(self) -> float | None:
        growth = self.growth
        if growth is None:
            return None
        return 0.12 * max(-1.0, min(growth, 1.0))


def _unit(text: str) -> float:
    if text == "<1":
        return 0.5
    if not text.isdecimal() or int(text) > 100:
        raise ValueError("Invalid daily search index")
    return float(text)


def read_chart(path: Path, terms: list[str], end: date) -> dict[str, Interest]:
    """Accept only a complete worldwide, daily comparison in the specified order."""
    queries = [*terms, REFERENCE]
    if (
        not 1 <= len(terms) <= 4
        or len(set(queries)) != len(queries)
        or any(not t.strip() for t in terms)
    ):
        raise ValueError("Invalid search terms")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    header = ["Day", *[q + ": (Worldwide)" for q in queries]]
    if len(rows) != DAYS + 3 or rows[:3] != [["Category: All categories"], [], header]:
        raise ValueError("Wrong scope, query order or window length")
    observations: list[list[float]] = []
    for i, row in enumerate(rows[3:]):
        if len(row) != len(header) or row[0] != (end - timedelta(days=DAYS - 1 - i)).isoformat():
            raise ValueError("Missing or shifted daily observation")
        observations.append([_unit(v) for v in row[1:]])
    return {
        q: Interest(
            median(values[:28]), median(values[28:]), median(values), sum(v < 1 for v in values)
        )
        for q, values in zip(queries, zip(*observations, strict=True), strict=True)
    }


def changes(web: Interest, youtube: Interest) -> dict[str, float | None]:
    """Paired variants abstain when either property has insufficient volume."""
    a, b = web.shift, youtube.shift
    both = (a + b) / 2 if a is not None and b is not None else None
    return {
        "web": a,
        "youtube": b,
        "both": both,
        "agree": both if a is not None and b is not None and a * b > 0 else None,
    }


def replay(rows: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Apply predeclared, bounded adjustments to out-of-year USD forecasts."""
    frame = rows.copy()
    release = pd.to_datetime(frame.release, format="%Y-%m-%d")
    end = pd.to_datetime(frame.window_end, format="%Y-%m-%d")
    if (
        frame.empty
        or frame.qid.duplicated().any()
        or frame.qid.isna().any()
        or release.isna().any()
    ):
        raise ValueError("Missing or duplicate film or date")
    refuse_confirmation_years(int(release.dt.year.max()))
    if not frame[baseline].map(lambda v: isfinite(v) and v > 0).all():
        raise ValueError("Invalid forecast")
    lag = (release - end).dt.days
    if not lag.dropna().between(32, 88).all():
        raise ValueError("Search information outside the pre-release window")
    for signal in ("web", "youtube", "both", "agree"):
        if (end.isna() & frame[signal].notna()).any() or not frame[signal].dropna().between(
            -0.12, 0.12
        ).all():
            raise ValueError("Invalid or undated signal")
        shift = frame[signal].fillna(0.0)
        new = from_log_target(to_log_target(frame[baseline]) + shift)
        frame[signal + "_usd"] = frame[baseline].where(shift.eq(0), new)
    return frame
