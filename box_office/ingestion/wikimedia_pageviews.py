"""One reviewed Wikipedia title, 42 daily user counts, no interpolation."""

import hashlib
from datetime import UTC, date, datetime, timedelta
from urllib.parse import quote

import requests


def page_url(article: str, end: date, language: str = "en") -> str:
    if language not in {"en", "es", "fr", "ja", "zh"}:
        raise ValueError("Unsupported Wikipedia edition")
    slug = quote(article.replace(" ", "_"), safe="")
    start = end - timedelta(days=41)
    return (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"{language}.wikipedia.org/all-access/user/{slug}/daily/{start:%Y%m%d}/{end:%Y%m%d}"
    )


def fetch(article: str, end: date, language: str = "en") -> dict[str, object] | None:
    return _read(article, end, language, record_gaps=False)


def observe(article: str, end: date, language: str = "en") -> dict[str, object] | None:
    """Preserve a missing public series in the shadow archive only."""
    return _read(article, end, language, record_gaps=True)


def _read(article: str, end: date, language: str, *, record_gaps: bool) -> dict[str, object] | None:
    url = page_url(article, end, language)
    response = requests.get(
        url,
        timeout=20,
        allow_redirects=False,
        headers={
            "User-Agent": "BoxOfficeOracle/1.0 (https://github.com/adamthuvesen/box-office-oracle)"
        },
    )

    def gap(status: str, dates: list[str]) -> dict[str, object] | None:
        if not record_gaps:
            return None
        return {
            "url": url,
            "counts": None,
            "when": datetime.now(UTC).isoformat(),
            "sha": hashlib.sha256(response.content).hexdigest(),
            "status": status,
            "observed_days": dates,
        }

    if response.status_code == 404:
        return gap("not_found", [])
    response.raise_for_status()
    if record_gaps and response.status_code != 200:
        raise ValueError("Unexpected response status")
    counts: dict[str, int] = {}
    for item in response.json()["items"]:
        day = item["timestamp"][:8]
        views = item["views"]
        if (
            item["article"].replace("_", " ") != article.replace("_", " ")
            or item["agent"] != "user"
            or item["access"] != "all-access"
            or item["granularity"] != "daily"
            or day in counts
            or type(views) is not int
            or views < 0
        ):
            raise ValueError("Invalid daily readership record")
        counts[day] = views
    expected = {(end - timedelta(days=i)).strftime("%Y%m%d") for i in range(42)}
    if record_gaps and not counts.keys() <= expected:
        raise ValueError("Unexpected readership date")
    if counts.keys() != expected:
        return gap("partial", sorted(counts))
    return {
        "url": url,
        "counts": counts,
        "when": datetime.now(UTC).isoformat(),
        "sha": hashlib.sha256(response.content).hexdigest(),
    }
