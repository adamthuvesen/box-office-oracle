"""Offline variants for direct and returning releases. No fitting or outcome access."""

from dataclasses import dataclass
from math import isfinite

from box_office.ml.target import from_log_target, to_log_target
from box_office.ml.transfer import Release, Transfer, limit


@dataclass(frozen=True)
class Continuation:
    gradual: float
    momentum: float
    revival: float
    combined: float


def _move(value: float, shift: float) -> float:
    return float(from_log_target(to_log_target(value) + limit(shift, 0.15)))


def compare(
    model: Transfer,
    release: Release,
    *,
    linked_penultimate: float | None = None,
    era_scale: float | None = None,
) -> Continuation:
    """Supply an earlier direct link or a date-screened market ratio, never both."""
    gradual = model.smooth(release)
    if not release.active or release.proxy or not release.comparisons or not release.gap:
        return Continuation(gradual, gradual, gradual, gradual)
    latest = release.comparisons[0]
    if linked_penultimate is not None:
        if release.kind != "direct" or era_scale is not None:
            raise ValueError("Growth requires two consecutive direct links")
        if not (isfinite(linked_penultimate) and linked_penultimate > 0):
            raise ValueError("Expected positive worldwide USD")
        trend = to_log_target(latest) - to_log_target(linked_penultimate)
        value = _move(gradual, 0.2 * trend)
        return Continuation(gradual, value, gradual, value)
    if era_scale is not None:
        if release.kind != "legacy" or release.gap < 10 or not 0.75 <= era_scale <= 2:
            raise ValueError("Expected a bounded era ratio for a long-gap continuation")
        residual = to_log_target(latest * era_scale) - to_log_target(gradual)
        value = _move(gradual, 0.25 * residual)
        return Continuation(gradual, gradual, value, value)
    return Continuation(gradual, gradual, gradual, gradual)
