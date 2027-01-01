"""One reviewed English Wikipedia title, 42 daily user counts, no interpolation."""

import hashlib
from datetime import UTC, date, datetime, timedelta
from urllib.parse import quote

import requests


def page_url(article: str, end: date) -> str:
    slug = quote(article.replace(" ", "_"), safe="")
    start = end - timedelta(days=41)
    return (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia.org/all-access/user/{slug}/daily/{start:%Y%m%d}/{end:%Y%m%d}"
    )


def fetch(article: str, end: date) -> dict[str, object] | None:
    url = page_url(article, end)
    response = requests.get(
        url,
        timeout=20,
        allow_redirects=False,
        headers={
            "User-Agent": "BoxOfficeOracle/1.0 (https://github.com/adamthuvesen/box-office-oracle)"
        },
    )
    if response.status_code == 404:
        return None
    response.raise_for_status()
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
    if set(counts) != {(end - timedelta(days=i)).strftime("%Y%m%d") for i in range(42)}:
        return None
    return {
        "url": url,
        "counts": counts,
        "when": datetime.now(UTC).isoformat(),
        "sha": hashlib.sha256(response.content).hexdigest(),
    }
