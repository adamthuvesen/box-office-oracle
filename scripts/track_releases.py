"""Preserve a prospective release snapshot from reviewed local inputs. No network or scoring."""

import argparse
import csv
import hashlib
import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import median
from urllib.parse import quote, urlsplit

type Row = dict[str, str]


def instant(value: str) -> datetime:
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Observation time needs an offset")
    return stamp.astimezone(UTC)


def validate_time(value: str, now: datetime) -> None:
    if len(value) == 10:
        if date.fromisoformat(value) <= now.date():
            return
    elif instant(value) <= now:
        return
    raise ValueError("Future observation")


def load(path: Path) -> list[Row]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def index(rows: list[Row]) -> dict[str, Row]:
    out = {r["wiki"]: r for r in rows}
    if not out or len(out) != len(rows) or not all(re.fullmatch("Q[1-9][0-9]*", k) for k in out):
        raise ValueError("Use one row per film ID")
    return out


def fraction(row: Row, numerator: str, denominator: str) -> float | None:
    """An incomplete pair carries no ratio, even when its numerator is zero."""
    a, b = row[numerator], row[denominator]
    if any(v and not re.fullmatch("0|[1-9][0-9]*", v) for v in (a, b)):
        raise ValueError("Use nonnegative integer counts")
    if a and b and int(a) > int(b):
        raise ValueError(f"{numerator} exceeds {denominator}")
    return int(a) / int(b) if a and b and int(b) > 0 else None


def page_url(article: str, end: date) -> str:
    slug = quote(article.replace(" ", "_"), safe="")
    start = end - timedelta(days=41)
    return (
        "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia.org/all-access/user/{slug}/daily/{start:%Y%m%d}/{end:%Y%m%d}"
    )


def traffic(cache: Path, article: str, end: date, now: datetime) -> dict[str, object]:
    url = page_url(article, end)
    path = cache / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    result: dict[str, object] = {"url": url, "through": end.isoformat(), "median": None}
    if end - timedelta(days=41) < date(2015, 7, 1):
        return result | {"status": "before archive"}
    if not path.exists():
        return result | {"status": "missing"}
    data = json.loads(path.read_bytes())
    stamp = instant(data["when"])
    if data["url"] != url or stamp > now or stamp.date() <= end:
        raise ValueError("Invalid readership source or clock")
    counts: dict[str, int] = data["counts"]
    days = {(end - timedelta(days=i)).strftime("%Y%m%d") for i in range(42)}
    if counts.keys() - days or any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("Invalid daily series")
    result.update(observed=data["when"], sha=data.get("sha"), days=len(counts))
    if len(counts) != 42:
        return result | {"status": "incomplete"}
    return result | {"status": "complete", "median": median(counts.values())}


def compare(cache: Path, film: Row, now: datetime) -> dict[str, object]:
    end = now.date() - timedelta(days=4)
    opening = date.fromisoformat(film["opening"])
    prior = date.fromisoformat(film["prior_opening"])
    if (
        prior >= now.date()
        or film["wiki"] == film["reference_id"]
        or film["article"] == film["reference"]
    ):
        raise ValueError("Require a distinct, earlier reference")
    current = traffic(cache, film["article"], end, now)
    previous = traffic(cache, film["reference"], prior - (opening - end), now)
    a, b = current["median"], previous["median"]
    ratio = a / b if isinstance(a, int | float) and isinstance(b, int | float) and b > 0 else None
    return {"current": current, "previous": previous, "ratio": ratio}


def build(root: Path, now: datetime) -> list[dict[str, object]]:
    films = index(load(root / "watch.csv"))
    sources = {
        name: index(load(root / name / "summary.csv"))
        for name in ("tickets", "attention", "rollout")
    }
    imported = root / "tickets" / "imported.csv"
    if imported.is_file():
        sources["imported"] = index(load(imported))
    if any(rows.keys() != films.keys() for rows in sources.values()):
        raise ValueError("All sources must cover the roster, including missing observations")
    plans = load(root / "rollout" / "plans.csv")
    if any(r["wiki"] not in films for r in plans):
        raise ValueError("Unknown film in release plans")
    output: list[dict[str, object]] = []
    for key, film in films.items():
        opening = date.fromisoformat(film["opening"])
        if opening <= now.date():
            continue
        inputs = {name: rows[key] for name, rows in sources.items()}
        for r in inputs.values():
            for field in ("asof", "checked_at_utc", "views_published", "yt_asof"):
                if field == "asof" or r.get(field):
                    validate_time(r[field], now)
            if urlsplit(r["source"]).scheme != "https" or not urlsplit(r["source"]).hostname:
                raise ValueError("Source required")
        markets = [r for r in plans if r["wiki"] == key]
        if any(date.fromisoformat(r["date"]) < opening for r in markets):
            raise ValueError("Earlier market found, review opening before recording")
        if len({r["market"] for r in markets}) != len(markets) or sum(
            r["market"] != "INTL" for r in markets
        ) != int(inputs["rollout"]["confirmed"]):
            raise ValueError("Review market count")
        ratios: dict[str, float | None] = {}
        for name in ("tickets", "imported"):
            if name in inputs:
                ticket = inputs[name]
                instant(ticket["asof"])
                fraction(ticket, "cinemas", "shows")
                if any(ticket[k] for k in ("presold", "capacity", "cinemas", "shows")) and ticket[
                    "status"
                ] not in ("verified_count", "verified_subset"):
                    raise ValueError("Unverified count")
                ratios[name] = fraction(ticket, "presold", "capacity")
        fraction(inputs["rollout"], "confirmed", "territories")
        output.append(
            {
                "film": film,
                **inputs,
                "plans": markets,
                "sell_through_by_source": ratios,
                "franchise": compare(root / "franchise" / "cache", film, now),
                "checkpoints": {
                    str(n): (opening - timedelta(days=n)).isoformat()
                    for n in (90, 56, 28, 14, 7, 3, 1)
                    if opening - timedelta(days=n) > now.date()
                },
            }
        )
    return output


def record(root: Path) -> Path:
    now = datetime.now(UTC)
    rows = build(root, now)
    if not rows:
        raise ValueError("No upcoming releases")
    folder = root / "snapshots"
    folder.mkdir(exist_ok=True)
    path = folder / f"{now:%Y%m%dT%H%M%S%fZ}.json"
    payload = json.dumps({"captured": now.isoformat(), "rows": rows}, indent=2, allow_nan=False)
    with path.open("x") as stream:
        stream.write(payload + "\n")
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(record(cli.parse_args().root))
