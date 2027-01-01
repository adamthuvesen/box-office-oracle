"""Offline forecast deadlines and append-only evidence for manually reviewed outcomes."""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from scripts.forecast_checkpoints import LEADS

SCOPE = "worldwide-original-theatrical-USD"


def due(now: datetime, opening: date, lag: int) -> tuple[datetime, str]:
    """The last observation is four days before issue. Allow three full UTC days."""
    if now.tzinfo is None or lag not in LEADS:
        raise ValueError("Expected an aware clock and a supported lead")
    deadline = datetime.combine(opening - timedelta(days=lag), datetime.min.time(), UTC)
    if now >= deadline:
        return deadline, "missed"
    return deadline, "open" if now >= deadline - timedelta(days=3) else "pending"


def append(path: Path, record: dict[str, object]) -> None:
    body = json.dumps(record, sort_keys=True, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(body)


def _hosts(sources: object) -> set[str]:
    """Different hosts are a minimum check. A reviewer verifies source independence."""
    if not isinstance(sources, list):
        raise ValueError("Expected source URLs")
    hosts = set()
    for url in sources:
        if not isinstance(url, str):
            raise ValueError("Invalid source URL")
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
            raise ValueError("Expected a public HTTPS source")
        hosts.add(parsed.hostname.removeprefix("www.").rstrip("."))
    return hosts


def outcome(
    qid: str, opening: date, now: datetime, record: dict[str, object] | None
) -> tuple[str, int | None]:
    """Apply identical eligibility rules before writing and whenever scoring."""
    if now.tzinfo is None:
        raise ValueError("Expected an aware clock")
    review = opening + timedelta(days=180)
    if record is None:
        return ("review due" if now.astimezone(UTC).date() >= review else str(review)), None
    recorded = datetime.fromisoformat(str(record.get("recorded")))
    gross = record.get("gross")
    if (
        recorded.tzinfo is None
        or recorded > now
        or recorded.astimezone(UTC).date() < review
        or record.get("qid") != qid
        or record.get("first") != str(opening)
        or record.get("scope") != SCOPE
        or record.get("closed") is not True
        or type(gross) is not int
        or not 0 < gross < 10**10
        or len(_hosts(record.get("sources"))) < 2
    ):
        raise ValueError("Unverified outcome or conflicting issue")
    return "verified", gross
