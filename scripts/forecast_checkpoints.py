"""Experimental, independent readings from verified local English Wikipedia receipts."""

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from math import isfinite, log1p
from pathlib import Path
from statistics import mean, median

from box_office.ml.target import from_log_target
from scripts.track_releases import page_url, traffic

LEADS = (182, 91, 56, 28)
MIN_PEERS = 15


def adjustment(base: float, level: float, peers: list[tuple[float, float]]) -> float | None:
    """Rank log median views against peers after ridge adjustment for log forecast size."""
    if len(peers) < MIN_PEERS:
        return None
    if not (isfinite(base) and base > 0 and isfinite(level) and level >= 0):
        raise ValueError("Invalid input")
    if any(not (isfinite(p) and p > 0 and isfinite(y) and y >= 0) for p, y in peers):
        raise ValueError("Invalid peer")
    x = [log1p(p) for p, _ in peers]
    y = [v for _, v in peers]
    mx, my = mean(x), mean(y)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / (
        6 + sum((a - mx) ** 2 for a in x)
    )
    threshold = level - slope * (log1p(base) - mx)
    residuals = [b - slope * (a - mx) for a, b in zip(x, y, strict=True)]
    percentile = mean(1 if r < threshold else 0.5 if r == threshold else 0 for r in residuals)
    return 0.5 * (percentile - 0.5)


def candidate(base: float, shift: float) -> int:
    """Never use the last checkpoint as the starting value."""
    if not -0.25 <= shift <= 0.25 or not isfinite(base) or base <= 0:
        raise ValueError("Invalid adjustment")
    return round(float(from_log_target(log1p(base) + shift)))


def issue(
    cache: Path,
    article: str,
    opening: date,
    lead: int,
    now: datetime,
    base: int,
    peers: list[tuple[float, float]],
) -> dict[str, object] | None:
    """Read the exact 21 days ending four days before midnight. Never reconstruct late."""
    if lead not in LEADS or now.tzinfo is None:
        raise ValueError("Unknown checkpoint or naive clock")
    deadline = datetime.combine(opening - timedelta(days=lead), datetime.min.time(), UTC)
    end = deadline.date() - timedelta(days=4)
    if now >= deadline or now.astimezone(UTC).date() <= end:
        return None
    data = traffic(cache, article, end, now)
    if data["status"] != "complete" or not data.get("sha"):
        return None
    path = cache / (hashlib.sha256(page_url(article, end).encode()).hexdigest() + ".json")
    raw = path.read_bytes()
    receipt = json.loads(raw)
    days = [(end - timedelta(days=i)).strftime("%Y%m%d") for i in range(21)]
    views = median([receipt["counts"][d] for d in days])
    if views <= 0:
        return None
    shift = adjustment(base, log1p(views), peers)
    if shift is None:
        return None
    return {
        "lead": lead,
        "deadline": deadline.isoformat(),
        "through": str(end),
        "observed": data["observed"],
        "article": article,
        "median": views,
        "receipt": hashlib.sha256(raw).hexdigest(),
        "peers": len(peers),
        "base": base,
        "shift": shift,
        "value": candidate(base, shift),
    }


def continuity(
    history: list[dict[str, str]],
    reference: str,
    opening: date,
    as_of: date,
    *,
    related: bool,
) -> tuple[str, str]:
    """Resolve the gross anchor separately from the reviewed direct predecessor.

    History here is an already-reviewed, single-lineage snapshot. A reference from
    an adjacent story can be watched but cannot replace the last eligible gross.
    """
    if not reference or len({r["prior_id"] for r in history}) != len(history):
        raise ValueError("Ambiguous predecessor list")
    eligible = []
    for row in history:
        if not row["worldwide_usd"]:
            continue
        amount = float(row["worldwide_usd"])
        if not isfinite(amount) or amount <= 0:
            raise ValueError("Invalid worldwide gross")
        release = date.fromisoformat(row["release"])
        if release + timedelta(days=180) <= as_of:
            eligible.append((release, row["prior_id"]))
    if not eligible:
        raise ValueError("No mature worldwide result")
    eligible.sort()
    measured, anchor = eligible[-1]
    if related:
        return anchor, "related"
    if anchor == reference:
        return anchor, "matched"
    if opening <= measured:
        raise ValueError("A newer result conflicts with the reviewed direct predecessor")
    return anchor, "maturing" if opening + timedelta(days=180) > as_of else "missing"
