"""Independent campaign and final estimates anchored to the latest reviewed financial forecast."""

from dataclasses import dataclass
from math import isfinite, log, log1p
from statistics import mean

import numpy as np

from box_office.ml.target import from_log_target

CAMPAIGN = (28, 14)
FINAL = (7, 2)
CHECKS = (*CAMPAIGN, *FINAL)
MIN_PEERS = 15


@dataclass(frozen=True)
class Estimate:
    value: int
    confirmed: bool
    readership: float
    tracking: float


def attention(
    base: int, animated: bool, views: float, peers: list[tuple[float, bool, float]]
) -> float | None:
    """Rank median views after accounting for scale and animation, with ridge shrinkage."""
    if len(peers) < MIN_PEERS or views == 0:
        return None
    if not isfinite(views) or views < 0 or base <= 0:
        raise ValueError("Invalid readership inputs")
    features = np.array([(log1p(size), float(cartoon)) for size, cartoon, _ in peers])
    center = features.mean(axis=0)
    x = features - center
    y = np.array([log1p(level) for _, _, level in peers])
    beta = np.linalg.solve(x.T @ x + 6 * np.eye(2), x.T @ (y - y.mean()))
    target = log1p(views) - (np.array([log1p(base), float(animated)]) - center) @ beta
    return mean(1.0 if v < target else 0.5 if v == target else 0.0 for v in y - x @ beta)


def estimate(
    base: int, lead: int, rank: float | None, ratio: float | None, *, fresh: bool = True
) -> Estimate:
    """Never compound previous estimates. Ratio is latest / earliest domestic midpoint."""
    if lead not in CHECKS or base <= 0 or (rank is not None and not 0 <= rank <= 1):
        raise ValueError("Invalid forecast checkpoint")
    if ratio is not None and (lead not in FINAL or not isfinite(ratio) or ratio <= 0):
        raise ValueError("Only final forecasts can use a valid tracking revision")
    track = 0.0 if ratio is None else min(0.20, max(-0.20, 0.5 * log(ratio)))
    confirmed = fresh and rank is not None and rank >= 0.70 and track > 0
    reads = 0.0
    if rank is not None and (rank <= 0.30 or rank >= 0.70):
        reads = (0.60 if confirmed else 0.30) * (rank - 0.5)
    change = min(0.40, max(-0.40, reads + track))
    value = round(float(from_log_target(log1p(base) + change))) if change else base
    return Estimate(value, confirmed, reads, track)
