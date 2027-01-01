"""Cross-fitted corrections for release relationships in early box office forecasts."""

from collections import defaultdict
from dataclasses import dataclass, replace
from math import isfinite, log, sqrt
from statistics import mean

import numpy as np

from box_office.eval_windows import refuse_confirmation_years
from box_office.ml.target import from_log_target, to_log_target

KINDS = ("direct", "spinoff", "reboot", "legacy", "crossover", "live")
MIN_BRANDS = 5


def limit(value: float, bound: float) -> float:
    return min(bound, max(-bound, value))


@dataclass(frozen=True)
class Release:
    key: str
    brand: str
    year: int
    kind: str
    base: float
    secondary: tuple[str, ...] = ()
    # Already screened for release clock, lineage, maturity and target definition.
    comparisons: tuple[float, ...] = ()
    gap: int | None = None
    reviewed: bool = True
    proxy: bool = False

    def __post_init__(self) -> None:
        if not self.key or not self.brand or self.kind not in (*KINDS, "unknown", "origin"):
            raise ValueError("Invalid identity or relationship")
        if (
            set(self.secondary) - set(KINDS)
            or len({self.kind, *self.secondary}) != len(self.secondary) + 1
        ):
            raise ValueError("Invalid secondary relationship")
        if len(self.comparisons) > 2 or (len(self.comparisons) == 2 and self.kind != "crossover"):
            raise ValueError("Only a primary crossover can use two comparisons")
        if any(not isfinite(x) or x <= 0 for x in (self.base, *self.comparisons)):
            raise ValueError("Expected positive worldwide USD")
        if self.gap is not None and self.gap <= 0:
            raise ValueError("Prior must precede target")

    @property
    def active(self) -> bool:
        return self.reviewed and self.kind in KINDS and not (self.kind == "direct" and self.proxy)

    def features(self) -> list[float]:
        flags = [1.0 if self.kind == k else 0.5 if k in self.secondary else 0.0 for k in KINDS]
        scale = limit(log(self.base / 4e8), 1.5)
        gap = limit(log(self.gap / 4), 1.5) if self.gap else 0.0
        return [*flags, scale, gap, *[scale * v for v in flags], *[gap * v for v in flags]]


@dataclass(frozen=True)
class Result:
    release: Release
    gross: float

    def __post_init__(self) -> None:
        refuse_confirmation_years(self.release.year)
        if not isfinite(self.gross) or self.gross <= 0:
            raise ValueError("Invalid historical gross")

    @property
    def error(self) -> float:
        return limit(to_log_target(self.gross) - to_log_target(self.release.base), 0.7)


def pull(f: Release) -> float:
    """Small pull toward a continuity-specific gross. Never sum crossover audiences."""
    if not f.active or not f.comparisons or (f.kind == "crossover" and len(f.comparisons) < 2):
        return 0.0
    weights = {
        "direct": 0.35,
        "legacy": 0.18,
        "spinoff": 0.10,
        "reboot": 0.08,
        "crossover": 0.20,
        "live": 0.10,
    }
    center = mean(to_log_target(v) for v in f.comparisons)
    return limit(weights[f.kind] * (center - to_log_target(f.base)), 0.20)


def distance(f: Release) -> float:
    if not f.active or not f.comparisons or (f.kind == "crossover" and len(f.comparisons) < 2):
        return 0.0
    return limit(mean(to_log_target(v) for v in f.comparisons) - to_log_target(f.base), 0.7)


class Transfer:
    """Frozen collection of controls and challengers fitted to a single release year."""

    def __init__(self, year: int, history: list[Result]) -> None:
        self.year = year
        self.keys = {row.release.key for row in history}
        if len(self.keys) != len(history) or any(row.release.year > year - 2 for row in history):
            raise ValueError("Duplicate or immature training row")
        groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        rows = [r for r in history if r.release.active and r.release.year not in (2020, 2021)]
        for row in rows:
            for label in (row.release.kind, "all"):
                groups[label][row.release.brand].append(row.error)
        self.errors = {k: [mean(v) for v in g.values()] for k, g in groups.items()}
        # Learn a slope on earlier residuals, regularized towards modest interpolation.
        self.slopes = {}
        for kind in KINDS:
            linked = [
                (distance(r.release), r.error)
                for r in rows
                if r.release.kind == kind and r.release.comparisons
            ]
            numerator = 3 * 0.35 + sum(x * y for x, y in linked)
            denominator = 3 + sum(x * x for x, _ in linked)
            self.slopes[kind] = max(0.0, min(1.0, numerator / denominator))
        weights = [1 / sqrt(len(groups[r.release.kind][r.release.brand])) for r in rows]
        x = np.array([r.release.features() for r in rows], dtype=float).reshape(
            len(rows), 3 * len(KINDS) + 2
        )
        y = np.array([r.error for r in rows])
        w = np.array(weights)
        self.coef = np.linalg.solve((x.T * w) @ x + 15 * np.eye(x.shape[1]), (x.T * w) @ y)

    def support(self, label: str) -> int:
        return len(self.errors.get(label, []))

    def smooth(self, f: Release, *, fade_only: bool = False) -> float:
        """Test a gradual transition for continuations with a matched reference."""
        if f.year != self.year or f.key in self.keys:
            raise ValueError("Wrong year or training overlap")
        if f.proxy or not (f.active and f.kind in ("direct", "legacy") and f.comparisons and f.gap):
            return f.base
        share = max(0.0, min(1.0, (f.gap - 8) / 7))
        direct = pull(replace(f, kind="direct", secondary=()))
        prior = self.errors.get("legacy", [])
        premium = (
            sum(prior) / (len(prior) + 20) if not fade_only and len(prior) >= MIN_BRANDS else 0.0
        )
        shift = (1 - share) * direct + share * premium
        return float(from_log_target(to_log_target(f.base) + shift)) if shift else f.base

    def estimate(self, f: Release) -> dict[str, float]:
        if f.year != self.year or f.key in self.keys:
            raise ValueError("Wrong year or training overlap")
        errors = self.errors.get(f.kind, [])
        shared = self.errors.get("all", [])
        ready = f.active and len(errors) >= MIN_BRANDS
        pooled = sum(errors) / (len(errors) + 20) if ready else 0.0
        ridge = limit(float(self.coef @ f.features()), 0.20) if ready else 0.0
        link = pull(f)
        route = pooled if f.kind == "legacy" else link if f.kind == "direct" else 0.0
        shifts = {
            "route": route,
            "extended": pooled if f.kind == "legacy" else link,
            "learned": limit(self.slopes.get(f.kind, 0.0) * distance(f), 0.2),
            "pooled": pooled,
            "ridge": ridge,
            "link": link,
            "hybrid": (pooled + ridge + link) / 3 if ready else 0.0,
            "untyped": sum(shared) / (len(shared) + 20)
            if f.active and len(shared) >= MIN_BRANDS
            else 0.0,
            "sparse": sum(errors) / (len(errors) + 5) if f.active else 0.0,
        }
        return {
            k: float(from_log_target(to_log_target(f.base) + v)) if v else f.base
            for k, v in shifts.items()
        }
