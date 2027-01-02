"""Refresh the broader theatrical calendar independently of the ten featured forecasts."""

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    TypeAdapter,
    field_validator,
    model_validator,
)

from scripts.forecast_ledger import append

ROOT = Path("docs/internal/calendar")
EXPORT = Path("web/data/calendar-2027.json")
type Row = dict[str, Any]
type Predictor = Callable[[Row], Row]


class Listing(BaseModel):
    # Keep credit and predecessor IDs for the model. Only the public fields reach the browser.
    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,100}$")
    title: str = Field(min_length=1)
    date: date
    market: str = Field(min_length=1)
    source: str
    genres: list[str]
    country: str | None = None
    distributor: str | None = None
    kind: str | None = None
    previous: str | None = None
    scope: Literal["scheduled", "streaming-review", "conflict"] = "scheduled"
    standalone: bool = False
    budget: int | None = Field(default=None, gt=0, strict=True)
    budgetSource: str | None = None
    comparableSource: str | None = None

    @model_validator(mode="after")
    def check_review(self) -> Self:
        if self.budget is not None:
            if not self.budgetSource:
                raise ValueError("A budget needs a verified source")
            self.public_url(self.budgetSource)
        if self.model_extra and self.model_extra.get("comparable") is not None:
            if self.kind != "sequel" or not self.comparableSource:
                raise ValueError("A direct predecessor needs a worldwide source")
            self.public_url(self.comparableSource)
        return self

    @field_validator("source")
    @classmethod
    def public_url(cls, s: str) -> str:
        u = urlsplit(s)
        if u.scheme != "https" or not u.hostname or u.username or u.password:
            raise ValueError("Missing public source")
        return s

    @field_validator("date")
    @classmethod
    def scheduled(cls, d: date) -> date:
        if d.year != 2027:
            raise ValueError("Expected a 2027 calendar date")
        return d


class Issue(BaseModel):
    issued: AwareDatetime
    value: PositiveInt
    model: str = Field(min_length=1)


class Comparison(BaseModel):
    title: str = Field(min_length=1)
    year: int = Field(ge=1900, le=2026)
    source: str | None = None
    value: PositiveInt


class Estimate(BaseModel):
    value: PositiveInt | None
    model: str = Field(min_length=1)
    detail: str = Field(min_length=1)
    peers: int = Field(ge=0)
    comps: list[Comparison]


class Entry(Estimate):
    id: str
    title: str
    date: date
    market: str
    source: str
    country: str | None
    genres: list[str]
    distributor: str | None
    kind: str | None
    status: Literal["active", "review", "released"]
    previousDate: date | None
    history: list[Issue]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if any(a.issued >= b.issued for a, b in zip(self.history, self.history[1:], strict=False)):
            raise ValueError("Unordered issue history")
        if self.value is not None and (
            not self.history or self.history[-1].value != self.value or self.status == "review"
        ):
            raise ValueError("Unsubstantiated current estimate")
        return self


class Calendar(BaseModel):
    asOf: AwareDatetime
    films: list[Entry] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_collection(self) -> Self:
        if (
            len({key(f.title) for f in self.films}) != len(self.films)
            or len({f.id for f in self.films}) != len(self.films)
            or any(t.issued > self.asOf for f in self.films for t in f.history)
        ):
            raise ValueError("Duplicate identity or future issue")
        return self


def key(title: str) -> str:
    cleaned = re.sub(r"\s*\((?:\d{4} )?film\)$", "", title.casefold())
    return "".join(c for c in unicodedata.normalize("NFKD", cleaned) if c.isalnum())


def select(
    rows: list[Listing], featured: dict[str, str], extra: list[Listing]
) -> dict[str, Listing]:
    """Prefer a reviewed listing when it matches the same identity and date."""
    reserved = {key(t) for t in featured.values()}
    result: dict[str, Listing] = {}
    names: dict[str, str] = {}
    observed = {r.id: r for r in rows}
    linked = []
    for review in extra:
        current = observed.get(review.id)
        if current:
            fresh = current.model_dump()
            # Preserve the reviewed date and continuity, keeping credits current.
            review = review.model_copy(
                update={
                    field: fresh[field]
                    for field in ("actorIds", "directorIds", "companyIds", "metadataSource")
                    if field in fresh
                }
            )
        if current or review.standalone:
            linked.append(review)
    for film in [*linked, *rows]:
        name = key(film.title)
        if film.id in featured or name in reserved:
            continue
        if not name:
            raise ValueError("Missing title identity")
        prior = result.get(names.get(name, film.id))
        if prior:
            if key(prior.title) != name or prior.date != film.date:
                result[prior.id] = film.model_copy(update={"id": prior.id, "scope": "conflict"})
            continue
        result[film.id] = film
        names[name] = film.id
    return result


def revise(
    rows: dict[str, Listing],
    previous: Calendar | None,
    now: datetime,
    predict: Predictor,
    confirmed: dict[str, date],
) -> Calendar:
    if previous and previous.asOf >= now:
        raise ValueError("Cannot backdate a calendar")
    today = now.astimezone(UTC).date()
    current = list(rows.values())
    old = {f.id: f for f in previous.films} if previous else {}
    names = {key(f.title): f.id for f in old.values()}
    entries: list[Entry] = []
    for item in current:
        identity = item.id if item.id in old else names.get(key(item.title), item.id)
        prior = old.pop(identity, None)
        if prior and (
            prior.status == "released"
            or (
                prior.status == "active"
                and prior.date <= today
                and item.date == prior.date
                and item.scope == "scheduled"
            )
        ):
            entries.append(prior.model_copy(update={"status": "released"}))
            continue
        former = prior.previousDate if prior else None
        changed = bool(prior and prior.date != item.date)
        if prior and changed:
            former = prior.date
        approved = confirmed.get(item.id) == item.date
        history = list(prior.history) if prior else []
        status: Literal["active", "review", "released"] = "active"
        why = ""
        if item.scope == "conflict":
            why = "Conflicting titles or dates across calendars. Awaiting verification."
        elif item.scope != "scheduled":
            why = "The theatrical release needs confirmation before we can forecast it."
        elif (
            prior
            and (
                changed
                or prior.status == "review"
                or item.id != identity
                or key(prior.title) != key(item.title)
            )
            and not approved
        ):
            why = "The listing changed or returned to the schedule. Awaiting confirmation."
        if why:
            status = "review"
            estimate = Estimate(value=None, model="Calendar review", detail=why, peers=0, comps=[])
        elif item.date <= today:
            status = "released"
            estimate = Estimate(
                value=None,
                model="Opening passed",
                detail="No pre-release estimate was recorded.",
                peers=0,
                comps=[],
            )
        else:
            estimate = Estimate.model_validate(predict(item.model_dump(mode="json")), strict=True)
            if (
                item.comparableSource
                and estimate.comps
                and item.model_extra
                and item.model_extra.get("comparable")
            ):
                comp = estimate.comps[0]
                if (
                    comp.model_dump(exclude_none=True).items()
                    <= item.model_extra["comparable"].items()
                ):
                    comp.source = item.comparableSource
            if estimate.value is not None and (
                not history
                or (history[-1].value, history[-1].model) != (estimate.value, estimate.model)
            ):
                history.append(Issue(issued=now, value=estimate.value, model=estimate.model))
        entries.append(
            Entry(
                id=identity,
                title=item.title,
                date=item.date,
                market=item.market,
                source=item.source,
                genres=item.genres,
                country=item.country,
                kind=item.kind,
                distributor=item.distributor,
                status=status,
                previousDate=former,
                history=history,
                **estimate.model_dump(),
            )
        )
    for f in old.values():
        if f.status == "released":
            entries.append(f.model_copy(update={"status": "released"}))
        else:
            entries.append(
                f.model_copy(
                    update={
                        "status": "review",
                        "value": None,
                        "model": "Calendar review",
                        "comps": [],
                        "peers": 0,
                        "detail": "Missing from the latest calendar. Previous estimates are retained for review.",
                    }
                )
            )
    return Calendar(asOf=now, films=sorted(entries, key=lambda r: (r.date, r.id)))


def save(target: Path, calendar: Calendar) -> None:
    with NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as tmp:
        tmp.write(calendar.model_dump_json())
    Path(tmp.name).replace(target)


def refresh(
    root: Path,
    export: Path,
    ledger: Path,
    history: Path,
    atlas: Path | None,
    *,
    collect: bool = False,
    source: Path | None = None,
) -> None:
    journal = root / "journal"
    snapshots = sorted(journal.glob("*.json"))
    previous = None
    record: Row = {}
    if snapshots:
        record = json.loads(snapshots[-1].read_bytes())
        previous = Calendar.model_validate(record["calendar"])
    if not collect and not source:
        if not previous:
            raise ValueError("No previous calendar. Run with --collect.")
        save(export, previous)
        return
    from box_office.ingestion.calendar_2027 import discover
    from box_office.ml.calendar_model import CalendarModel

    roster = json.loads((ledger / "start.json").read_bytes())["forecasts"]
    featured = {r["qid"]: r["title"] for r in roster}
    raw = (
        discover(root / "sources") if collect else json.loads(source.read_bytes()) if source else []
    )
    listings = TypeAdapter(list[Listing])
    if not isinstance(raw, list) or not all(isinstance(r, dict) for r in raw):
        raise ValueError("Expected a list of calendar observations")
    if any("comparable" in r or "budget" in r for r in raw):
        raise ValueError("Budgets and comparable grosses require review")
    rows = listings.validate_python(raw)
    if not rows or not any(
        r.id in featured or key(r.title) in {key(t) for t in featured.values()} for r in rows
    ):
        raise ValueError("Incomplete discovery, no overlap with featured films")
    review = root / "reviewed.json"
    supplemental = listings.validate_json(review.read_bytes()) if review.exists() else []
    accepted = {f.id: f.date for f in supplemental if f.scope == "scheduled"}
    selected = select(rows, featured, supplemental)
    if previous:
        markets = {f.market for f in previous.films if f.status == "active"}
        if markets - {f.market for f in selected.values()}:
            raise ValueError("Missing release market. Retaining last good issue.")
    if previous and len(selected) < 0.8 * sum(f.status != "review" for f in previous.films):
        raise ValueError("Calendar coverage dropped sharply. Retaining last good issue.")
    with (history / "strength/catalog.csv").open(newline="") as stream:
        series = {r["qid"]: r["series"] for r in csv.DictReader(stream) if r["series"]}
    now = datetime.now(UTC)
    model = CalendarModel(history, atlas=atlas, as_of=now.date())

    def predict(film: Row) -> Row:
        film["franchise"] = series.get(film.get("previous") or "")
        return model.predict(film)

    calendar = revise(selected, previous, now, predict, accepted)
    journal.mkdir(parents=True, exist_ok=True)
    inputs = {k: v.model_dump(mode="json") for k, v in selected.items()}
    snapshot = calendar.model_dump(mode="json")
    digest = hashlib.sha256(Path("box_office/ml/calendar_model.py").read_bytes()).hexdigest()
    if (
        previous is None
        or calendar.films != previous.films
        or record["inputs"] != inputs
        or record.get("model") != digest
    ):
        path = journal / f"{now:%Y%m%dT%H%M%S%fZ}.json"
        append(
            path,
            {
                "inputs": inputs,
                "calendar": snapshot,
                "model": digest,
            },
        )
    else:
        calendar = previous
    save(export, calendar)
    priced = sum(f.status == "active" and f.value is not None for f in calendar.films)
    review_count = sum(f.status == "review" for f in calendar.films)
    changed = sum(bool(f.history) and f.history[-1].issued == now for f in calendar.films)
    print(
        f"{len(calendar.films)} beyond featured · {priced} estimated · {review_count} for review · {changed} new issues"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--collect",
        action="store_true",
        help="Refresh public calendars and onboard supported titles",
    )
    mode.add_argument(
        "--source", type=Path, help="Use a fresh local discovery file instead of the network"
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--export", type=Path, default=EXPORT)
    parser.add_argument("--ledger", type=Path, default=Path("docs/internal/forward"))
    parser.add_argument("--history", type=Path, default=Path("docs/internal"))
    parser.add_argument(
        "--atlas", type=Path, default=Path("../box-office-oracle-gate-zero/docs/internal/atlas")
    )
    args = parser.parse_args()
    try:
        refresh(
            args.root,
            args.export,
            args.ledger,
            args.history,
            args.atlas,
            collect=args.collect,
            source=args.source,
        )
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Calendar unavailable: {exc}\n")


if __name__ == "__main__":
    main()
