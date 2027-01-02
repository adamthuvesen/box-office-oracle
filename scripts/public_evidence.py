"""Public-only shadow collection. No live state, scoring, issue or backfill path."""

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from box_office.ingestion import calendar_2027 as calendar
from box_office.ingestion import wikimedia_pageviews as views

type Language = Literal["en", "es", "fr", "ja", "zh"]
type Row = dict[str, Any]
type Name = Annotated[str, Field(min_length=1, max_length=255, pattern=r"^[^\x00-\x1f]+$")]
DAY = timedelta(days=1)
SLOTS = {"daily": time(18), "calendar": time(19, 30), "stage": time(21)}
ZONE = ZoneInfo("Europe/Stockholm")
CHECKS = (28, 14, 7, 2)
LEADS = (365, 182, 91, 56, *CHECKS)
CALENDAR_FIELDS = {
    "id",
    "title",
    "article",
    "date",
    "market",
    "source",
    "scope",
    "country",
    "genres",
    "distributor",
    "distributorIds",
    "directorIds",
    "companyIds",
    "actorIds",
    "franchise",
    "seriesIds",
    "previous",
    "kind",
    "articleSource",
    "metadataSource",
}


class Subject(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    opening: date
    articles: dict[Language, Name]
    reference: Name
    prior_opening: date
    listed: date | None = None


def unique(pairs: list[tuple[str, Any]]) -> Row:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return row


def roster(path: Path) -> dict[str, Subject]:
    raw = json.loads(path.read_bytes(), object_pairs_hook=unique)
    rows = TypeAdapter(
        dict[Annotated[str, Field(pattern=r"^Q[1-9][0-9]*$")], Subject]
    ).validate_json(encode(raw), strict=True)
    if (
        not 1 <= len(rows) <= 50
        or any(
            f.opening.year != 2027
            or f.prior_opening >= f.opening
            or not f.articles.get("en")
            or f.reference == f.articles["en"]
            or (f.listed and f.listed < f.opening)
            for f in rows.values()
        )
        or len({f.articles["en"] for f in rows.values()}) != len(rows)
    ):
        raise ValueError("Review public roster")
    return rows


def windows(f: Subject, day: date, slot: str) -> dict[str, tuple[str, date, str]]:
    lead = (f.opening - day).days - 1
    if lead < min(LEADS):
        return {}
    if slot == "stage":
        if lead not in CHECKS:
            return {}
        end = f.opening - (lead + (4 if lead == 28 else 5)) * DAY
        return {lang: (article, end, lang) for lang, article in f.articles.items()}
    end = day - 4 * DAY
    if f.prior_opening >= day:
        raise ValueError("Reference must already have opened")
    previous = f.prior_opening - (f.opening - end)
    requests = {"current": (f.articles["en"], end, "en")}
    if previous - 41 * DAY >= date(2015, 7, 1):
        requests["reference"] = (f.reference, previous, "en")
    return requests


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value: object) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def publish(path: Path, body: Row) -> None:
    """Create a complete local object once. A losing writer never replaces a winner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temp:
        temp.write(encode({"body": body, "sha256": digest(body)}))
        temp.flush()
        os.fsync(temp.fileno())
        temp.close()
        try:
            os.link(temp.name, path)
        except FileExistsError:
            if read(path) != body:
                raise ValueError("Concurrent writer conflict") from None


def read(path: Path) -> Row:
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if set(data) != {"body", "sha256"} or digest(data["body"]) != data["sha256"]:
        raise ValueError("Damaged receipt")
    return data["body"]


def now() -> datetime:
    return datetime.now(UTC)


def started(day: date, slot: str) -> datetime:
    if slot == "preflight":
        return datetime.combine(day, time.min, UTC)
    return datetime.combine(day, SLOTS[slot], ZONE).astimezone(UTC)


def verify_time(stamp: datetime, day: date, slot: str, limit: datetime) -> None:
    if (
        stamp.tzinfo is None
        or stamp.astimezone(UTC).date() != day
        or not started(day, slot) <= stamp <= limit
    ):
        raise ValueError("Outside UTC capture day or slot")


def check_calendar(rows: list[Row]) -> None:
    if not rows or not any(r["market"] == "US" for r in rows):
        raise ValueError("Missing US calendar")
    for r in rows:
        if (
            set(r) != CALENDAR_FIELDS
            or not r["title"].strip()
            or not r["id"]
            or date.fromisoformat(r["date"]).year != 2027
            or r["scope"] not in {"scheduled", "streaming-review"}
            or not r["source"].startswith("https://en.wikipedia.org/wiki/")
            or "?oldid=" not in r["source"]
        ):
            raise ValueError("Unexpected calendar record")


def check_counts(
    row: Row, article: str, end: date, lang: str, day: date, slot: str, stamp: datetime
) -> None:
    expected = {(end - i * DAY).strftime("%Y%m%d") for i in range(42)}
    keys = {"url", "counts", "when", "sha"}
    if row["counts"] is None:
        days = row["observed_days"]
        if (
            row["status"] not in ("partial", "not_found")
            or (row["status"] == "not_found" and days)
            or not isinstance(days, list)
            or sorted(set(days)) != days
            or not set(days) < expected
        ):
            raise ValueError("Invalid missing reading")
        keys.update({"status", "observed_days"})
    elif row["counts"].keys() != expected or any(
        type(n) is not int or n < 0 for n in row["counts"].values()
    ):
        raise ValueError("Invalid series")
    if (
        set(row) != keys
        or row["url"] != views.page_url(article, end, lang)
        or len(row["sha"]) != 64
        or len(bytes.fromhex(row["sha"])) != 32
    ):
        raise ValueError("Invalid readership evidence")
    verify_time(datetime.fromisoformat(row["when"]), day, slot, stamp)


def run_slot(
    root: Path, day: date, slot: str, subjects: dict[str, Subject], *, collect: bool
) -> int:
    directory = root / "public-evidence-v2" / day.isoformat() / slot
    if slot == "calendar":
        return _unit(directory, day, slot, {}, collect=collect)
    if collect:
        clock = now()
        verify_time(clock, day, slot, clock)
    active = {q: f for q, f in subjects.items() if windows(f, day, slot)}
    manifest = {
        "day": str(day),
        "slot": slot,
        "target": None if slot == "preflight" else started(day, slot).isoformat(),
        "roster": digest({q: f.model_dump(mode="json") for q, f in subjects.items()}),
        "active": sorted(active),
    }
    pin = directory / "manifest.json"
    if collect and not pin.exists():
        publish(pin, manifest)
    if read(pin) != manifest:
        raise ValueError("Changed plan")
    failures = []
    for q, f in sorted(active.items()):
        try:
            _unit(directory / q, day, slot, {q: f}, collect=collect)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            failures.append((q, exc))
    if failures:
        names = ", ".join(q for q, _ in failures)
        raise ValueError(f"Unverified films {names}: {failures[0][1]}") from failures[0][1]
    return len(active)


def _unit(
    directory: Path, day: date, slot: str, subjects: dict[str, Subject], *, collect: bool
) -> int:
    missing: dict[str, str] = {}
    plan = {q: f.model_dump(mode="json") for q, f in subjects.items()} if slot != "calendar" else {}
    binding = {
        "slot": slot,
        "day": str(day),
        "plan": digest(plan),
        "target": None if slot == "preflight" else started(day, slot).isoformat(),
    }
    marker = directory / "complete.json"
    sealed = marker.exists()
    receipts: dict[str, str] = {}

    def finish(count: int, checkpoints: dict[str, int]) -> int:
        expected = binding | {
            "count": count,
            "receipts": receipts,
            "next_lead": checkpoints,
            "missing": missing,
            "status": "unknown" if missing else "complete",
        }
        if collect and not sealed:
            clock = now()
            verify_time(clock, day, slot, clock)
            publish(marker, expected)
        if read(marker) != expected:
            raise ValueError("Incomplete or inconsistent evidence")
        if missing:
            print(day, slot, "unknown", missing)
        return count

    if collect:
        clock = now()
        verify_time(clock, day, slot, clock)

    def receipt(
        name: str, fetch: Callable[[], Any], validate: Callable[[Any, datetime], None]
    ) -> Any:
        path = directory / (name + ".json")
        expected = binding | {"name": name}
        fresh = collect and not sealed and not path.exists()
        if fresh:
            value = fetch()
            if value is None:
                raise ValueError("Incomplete public source")
            body: Row = expected | {"observed": now().isoformat(), "data": value}
        else:
            body = read(path)
        if body != expected | {"observed": body["observed"], "data": body["data"]}:
            raise ValueError("Changed plan or receipt key")
        stamp = datetime.fromisoformat(body["observed"])
        verify_time(stamp, day, slot, now())
        validate(body["data"], stamp)
        if fresh:
            publish(path, body)
        receipts[name] = digest(body)
        return body["data"]

    if slot == "calendar":

        def discover():
            with TemporaryDirectory() as temp:
                return calendar.discover(Path(temp))

        rows = receipt("listings", discover, lambda r, _: check_calendar(r))
        return finish(len(rows), {})

    active = subjects

    def identities(data: Row, _: datetime) -> None:
        if data.keys() != active.keys():
            raise ValueError("Incomplete identities")
        for q, f in active.items():
            fact = data[q]
            dates = [date.fromisoformat(d) for d in fact["dates"]]
            if (
                set(fact) != {"revision", "dates", "articles"}
                or not dates
                or not f.opening <= min(dates) <= (f.listed or f.opening)
                or any(
                    fact["articles"].get(lang) != article
                    for lang, article in f.articles.items()
                    if lang == "en" or slot == "stage"
                )
            ):
                raise ValueError(f"Review identity or opening for {q}")

    receipt("identity", lambda: calendar.release_facts(sorted(active)), identities)
    faults = []
    for q, f in sorted(active.items()):
        requests = windows(f, day, slot)
        if slot != "stage" and "reference" not in requests:
            missing[q + "-reference"] = "before_archive"
        for key, (article, end, lang) in requests.items():

            def request(article: str = article, end: date = end, lang: str = lang):
                sleep(1.1)
                return views.observe(article, end, lang)

            try:
                result = receipt(
                    f"{q}-{key}",
                    request,
                    lambda r, t, a=article, e=end, language=lang: check_counts(
                        r, a, e, language, day, slot, t
                    ),
                )
                if result["counts"] is None:
                    missing[f"{q}-{key}"] = result["status"]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                faults.append(f"{q}-{key} ({type(exc).__name__})")
    if faults:
        raise ValueError("Missing or invalid receipts: " + ", ".join(faults))
    due = {q: lead for q, f in active.items() if (lead := (f.opening - day).days - 1) in LEADS}
    return finish(len(active), due)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--slot", choices=[*SLOTS, "preflight"])
    parser.add_argument("--on", type=date.fromisoformat, help="Require this UTC collection date")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--verify", type=date.fromisoformat, metavar="UTC_DAY")
    args = parser.parse_args()
    clock = now()
    if args.on and (not args.collect or args.on != clock.date()):
        parser.error("Wrong capture day")
    day = args.verify or clock.date()
    if day.year != 2027 or day > clock.date():
        parser.error("Expected a current or earlier 2027 UTC day")
    if args.slot != "preflight" and clock < started(day, "daily"):
        parser.error("No slot has opened")
    failed = False
    for slot in [args.slot] if args.slot else SLOTS:
        if started(day, slot) > clock:
            if args.slot:
                parser.error("Slot has not opened")
            continue
        try:
            if slot != "calendar" and not args.roster:
                raise ValueError("A public roster is required")
            count = run_slot(
                args.root,
                day,
                slot,
                {} if slot == "calendar" else roster(args.roster),
                collect=args.collect,
            )
            print(day, slot, count, "verified")
        except (ValueError, OSError, KeyError, TypeError, AttributeError, IndexError) as exc:
            # Never print exception text from private paths, inputs or HTTP bodies.
            print(day, slot, "incomplete", type(exc).__name__)
            failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
