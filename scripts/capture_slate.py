"""Preserve dated public signals against the frozen slate. No scoring or backfill."""

import argparse
import hashlib
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from time import sleep
from typing import cast

from box_office.ingestion.wikimedia_pageviews import fetch, page_url
from box_office.ml.origins import LEADS, issue_date
from scripts import track_releases as tr
from scripts.forecast_ledger import append
from scripts.forward import Film, inputs, read_record

DAY = timedelta(days=1)


def upcoming(film: Film, day: date) -> dict[str, str]:
    """The last observation must precede midnight UTC at the specified lead."""
    return {str(lead): d.isoformat() for lead in LEADS if (d := issue_date(film.first, lead)) > day}


def collect_window(cache: Path, article: str, end: date, today: date) -> str:
    """One receipt per source window. A service failure cannot become a zero count."""
    if end > today - 4 * DAY:
        raise ValueError("Insufficient publication lag")
    if end - 41 * DAY < date(2015, 7, 1):
        return "before archive"
    url = page_url(article, end)
    path = cache / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    record = read_record(path)
    new = record is None
    if record is None:
        sleep(1)
        try:
            record = fetch(article, end)
        except OSError as exc:
            return f"unavailable ({type(exc).__name__})"
        if record is None:
            return "incomplete"
    stamp = tr.instant(str(record["when"]))
    if (
        stamp.date() != today
        or stamp > datetime.now(UTC)
        or record["url"] != url
        or not re.fullmatch("[a-f0-9]{64}", str(record.get("sha")))
    ):
        raise ValueError("Invalid daily receipt")
    counts = record.get("counts")
    if not isinstance(counts, dict) or len(counts) != 42:
        raise ValueError("Incomplete daily receipt")
    expected = {(end - i * DAY).strftime("%Y%m%d") for i in range(42)}
    if counts.keys() != expected or any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("Invalid daily series")
    if new:
        append(path, record)
    return "complete"


def capture(root: Path, ledger: Path, *, collect: bool) -> Path | None:
    start = datetime.now(UTC)
    today = start.date()
    created, films, _ = inputs(ledger, start)
    feed = root / "feeds" / today.isoformat()
    roster = tr.index(tr.load(feed / "watch.csv"))
    if roster.keys() != films.keys():
        raise ValueError("Review roster coverage")
    for q, row in roster.items():
        f = films[q]
        if (row["article"], row["title"], row["opening"]) != (f.article, f.title, str(f.first)):
            raise ValueError(f"Review calendar or article for {q}")
        if not re.fullmatch("Q[1-9][0-9]*", row["reference_id"]) or not row["reference"].strip():
            raise ValueError(f"Unknown reference for {q}")
        if (
            row["reference_id"] == q
            or row["reference"] == f.article
            or date.fromisoformat(row["prior_opening"]) >= today
        ):
            raise ValueError(f"Require a distinct, earlier reference for {q}")
        if row["relationship"] not in {"series", "related"}:
            raise ValueError(f"Unknown comparison type for {q}")

    identity: dict[str, object] = {
        "start_sha256": hashlib.sha256((ledger / "start.json").read_bytes()).hexdigest(),
        "roster": roster,
    }
    pin = root / "identity.json"
    if not pin.exists() and any((root / "snapshots").glob("*.json")):
        raise ValueError("Restore the original identity pin before continuing")
    if pin.exists() and read_record(pin) != identity:
        raise ValueError("Changed baseline or matching history. Review a new vintage.")
    # Validate all sources and market dates before contacting Wikimedia.
    sources = tr.build(feed, start)
    for source in sources:
        film = cast("tr.Row", source["film"])
        if film != roster[film["wiki"]]:
            raise ValueError("Roster changed during collection")
        attention = cast("tr.Row", source["attention"])
        if clock := attention.get("views_pub_time_utc"):
            tr.validate_time(f"{attention['views_published']}T{clock}Z", start)
    live = {q: f for q, f in films.items() if upcoming(f, today)}
    if not live:
        print("No remaining checkpoints")
        return None
    if not collect:
        for q, film in live.items():
            print(q, film.title, min(upcoming(film, today).values()))
        return None
    if not pin.exists():
        append(pin, identity)
    cache = feed / "franchise/cache"
    cache.mkdir(parents=True, exist_ok=True)
    through = today - 4 * DAY
    status = {}
    for q, f in live.items():
        row = roster[q]
        prior_end = date.fromisoformat(row["prior_opening"]) - (f.first - through)
        status[q] = {
            "film": collect_window(cache, f.article, through, today),
            "reference": collect_window(cache, row["reference"], prior_end, today),
        }
        print(q, status[q], flush=True)

    captured = datetime.now(UTC)
    if captured.date() != today or captured < start:
        raise ValueError("Collection crossed a UTC day or clock moved backwards")
    results = []
    for row in sources:
        film = cast("tr.Row", row["film"])
        q = film["wiki"]
        if q not in live:
            continue
        f = live[q]
        comparison = tr.compare(cache, film, captured)
        if f.basis == "proxy" or film["relationship"] != "series":
            comparison["ratio"] = None
        tomorrow = (f.first - today).days - 1
        row.update(
            franchise=comparison,
            baseline_usd=f.baseline,
            basis=f.basis,
            readership_status=status[q],
            checkpoints=upcoming(f, today),
            next_lead=tomorrow if tomorrow in LEADS else None,
        )
        results.append(row)
    if len(results) != len(live):
        raise ValueError("Missing daily observation")
    target = root / "snapshots" / f"{captured:%Y%m%dT%H%M%S%fZ}.json"
    target.parent.mkdir(exist_ok=True)
    append(
        target,
        {
            "captured": captured.isoformat(),
            "baseline_created": created.isoformat(),
            "start_sha256": identity["start_sha256"],
            "rows": results,
        },
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/internal/origins/capture"))
    parser.add_argument("--ledger", type=Path, default=Path("docs/internal/forward"))
    parser.add_argument(
        "--collect", action="store_true", help="Fetch public daily counts and append a snapshot"
    )
    args = parser.parse_args()
    try:
        path = capture(args.root, args.ledger, collect=args.collect)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Capture unavailable: {exc}\n")
    if path:
        print(path)


if __name__ == "__main__":
    main()
