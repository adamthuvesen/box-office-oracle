"""Issue and replay rolling worldwide forecasts. Never edit an existing observation."""

import argparse
import csv
import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    PositiveInt,
    model_validator,
)

from box_office.ingestion.wikimedia_pageviews import fetch, page_url
from box_office.ml import stages
from box_office.ml.stages import CHECKS, FINAL, attention, estimate
from scripts.forecast_ledger import append
from scripts.forward import Film, inputs

type Language = Literal["en", "es", "fr", "ja", "zh"]
DAY = timedelta(days=1)


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Peer(Record):
    key: str
    brand: str
    year: int = Field(le=2023)
    ready: date
    base: float = Field(gt=0)
    animated: bool
    lead: Literal[28, 14, 7, 2]
    views: dict[Language, PositiveInt]


class Profile(Record):
    brand: str
    animated: bool
    articles: dict[Language, str]


class Plan(Record):
    films: dict[str, Profile]
    peers: list[Peer]

    @model_validator(mode="after")
    def unique(self) -> Self:
        if len({(p.key, p.lead) for p in self.peers}) != len(self.peers) or any(
            p.year in (2020, 2021) or p.ready.year < p.year for p in self.peers
        ):
            raise ValueError("Invalid or duplicate historical peer")
        return self


class Report(Record):
    published: date
    domestic: date
    low: PositiveInt
    high: PositiveInt
    source: HttpUrl
    market: Literal["US-CA-FSS-USD"]

    @model_validator(mode="after")
    def check(self) -> Self:
        if (
            self.high < self.low
            or self.source.scheme != "https"
            or self.source.username
            or not self.source.host
        ):
            raise ValueError("Expected a comparable opening range and public HTTPS source")
        return self


class Anchor(Record):
    value: PositiveInt
    specialist: bool = False
    reason: str = Field(min_length=8, max_length=250)


class Receipt(Record):
    counts: dict[str, int]
    when: AwareDatetime
    url: str
    sha: str = Field(pattern=r"^[a-f0-9]{64}$")


class Event(Record):
    issued: AwareDatetime
    qid: str
    opening: date
    anchor: Anchor | None = None
    report: Report | None = None
    readings: dict[Language, Receipt] = Field(default_factory=dict)


def revision(reports: list[Report]) -> float | None:
    if not reports:
        return None
    ordered = sorted(reports, key=lambda r: r.published)
    first, last = ordered[0], ordered[-1]
    if last.published - first.published < 7 * DAY:
        return None
    return (last.low + last.high) / (first.low + first.high)


def readership(plan: Plan, film: Film, event: Event, lead: int, base: int) -> dict[str, float]:
    profile = plan.films[film.qid]
    through = film.first - (lead + (4 if lead == 28 else 5)) * DAY
    days = [(through - i * DAY).strftime("%Y%m%d") for i in range(42)]
    ranks: dict[str, float] = {}
    for lang, receipt in event.readings.items():
        if (
            lang not in profile.articles
            or receipt.url != page_url(profile.articles[lang], through, lang)
            or receipt.when > event.issued
            or receipt.when.astimezone(UTC).date() != event.issued.astimezone(UTC).date()
            or set(receipt.counts) != set(days)
            or min(receipt.counts.values()) < 0
        ):
            raise ValueError("Wrong readership evidence or observation date")
        peers = [
            (p.base, p.animated, float(p.views[lang]))
            for p in plan.peers
            if p.brand != profile.brand
            and p.lead == lead
            and lang in p.views
            and p.year <= film.first.year - 2
            and p.ready < event.issued.date()
        ]
        rank = attention(
            base, profile.animated, median(receipt.counts[d] for d in days[:21]), peers
        )
        if rank is not None:
            ranks[lang] = rank
    return ranks


def replay(
    film: Film, plan: Plan, events: list[Event], start: datetime, now: datetime
) -> list[dict[str, object]]:
    history: list[dict[str, object]] = []
    reports: list[Report] = []
    prior = start
    base = film.baseline
    use_specialist = False
    last: Event | None = None
    last_lead: int | None = None
    for event in events:
        issued = event.issued.astimezone(UTC)
        day = issued.date()
        remaining = (film.first - day).days
        if (
            event.qid != film.qid
            or event.opening != film.first
            or remaining <= 0
            or not prior < issued <= now
        ):
            raise ValueError("Invalid film, order or pre-release clock")
        prior = issued
        if event.anchor:
            base = event.anchor.value
            use_specialist = event.anchor.specialist
        if report := event.report:
            if not film.first - 49 * DAY <= report.published <= day < report.domestic or any(
                (r.source.host or "").removeprefix("www.")
                != (report.source.host or "").removeprefix("www.")
                or r.domestic != report.domestic
                or r.source == report.source
                or r.published == report.published
                for r in reports
            ):
                raise ValueError("Duplicate, mistimed or incompatible domestic report")
            reports.append(report)
        if event.readings:
            if remaining - 1 not in CHECKS or last_lead == remaining - 1:
                raise ValueError("Readership must be recorded once in its checkpoint window")
            current = readership(plan, film, event, remaining - 1, base)
            if "en" in current or last is None:
                last = event
                last_lead = remaining - 1
            elif not (event.anchor or event.report):
                raise ValueError("Incomplete English reading. Keep the prior checkpoint.")
        if not (event.anchor or event.report or event.readings) and not (
            remaining - 1 in FINAL
            and revision(reports) is not None
            and (not history or history[-1]["ratio"] is None)
        ):
            raise ValueError("No new evidence")
        lead = next((k for k in reversed(CHECKS) if remaining <= k + 1), None)
        stage = "Early" if lead is None else "Final" if lead in FINAL else "Campaign"
        ratio = revision(reports) if stage == "Final" else None
        reason = event.anchor.reason if event.anchor else None
        if use_specialist and ratio is not None:
            # The tracking model was evaluated on the original financial forecast.
            # Later independent financial reviews always take precedence.
            base = film.baseline
            use_specialist = False
            reason = "Two comparable opening projections are available. The final model applies tracking and readership to the original financial estimate."
        ranks = readership(plan, film, last, last_lead, base) if last and last_lead else {}
        result = estimate(base, lead or 28, ranks.get("en"), ratio, fresh=lead == last_lead)
        if event.readings and not ranks and ratio is None and not (event.anchor or event.report):
            raise ValueError("No eligible readership data")
        if not (event.anchor or (event.readings and ranks) or ratio is not None):
            continue
        history.append(
            {
                "issued": issued.isoformat(),
                "stage": stage,
                "value": result.value,
                "anchor": base,
                "reason": reason,
                "ranks": ranks,
                "readLead": last_lead,
                "ratio": ratio,
                "midpoints": [
                    (r.low + r.high) / 2
                    for r in (
                        min(reports, key=lambda r: r.published),
                        max(reports, key=lambda r: r.published),
                    )
                ]
                if ratio is not None
                else None,
                "confirmed": result.confirmed,
            }
        )
    return history


def collect(film: Film, profile: Profile, now: datetime) -> dict[Language, Receipt]:
    lead = (film.first - now.date()).days - 1
    if lead not in CHECKS:
        raise ValueError("Outside readership window")
    end = film.first - (lead + (4 if lead == 28 else 5)) * DAY
    records: dict[Language, Receipt] = {}
    for lang, title in profile.articles.items():
        if lang != next(iter(profile.articles)):
            sleep(1.1)
        raw = fetch(title, end, lang)
        if raw is not None:
            records[lang] = Receipt.model_validate(raw)
    return records


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def specialist_anchors(source: Path, films: dict[str, Film], today: date) -> dict[str, Anchor]:
    """Accept only the reviewed financial arm, with no readership or tracking inputs."""
    manifest = (source.parent / "replay.sha256").read_text().splitlines()
    if f"{digest(source)}  {source.name}" not in manifest:
        raise ValueError("Unverified specialist results")
    anchors: dict[str, Anchor] = {}
    seen: set[str] = set()
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["run"] != "central":
                continue
            q = row["qid"]
            f = films.get(q)
            if (
                not f
                or q in seen
                or f.title != row["title"]
                or row["basis"] != f.basis
                or f.first.isoformat() != row["first"]
                or round(float(row["base"])) != f.baseline
                or not date.fromisoformat(row["fit_latest"])
                < date.fromisoformat(row["issue"])
                <= today
                < f.first
                or row["measured"] != "False"
            ):
                raise ValueError("Specialist identity, timing or baseline mismatch")
            seen.add(q)
            value = round(float(row["specialist"]))
            if value == f.baseline:
                continue
            if (
                f.basis != "series"
                or row["family"] != "linked"
                or not row["previous"]
                or row["previous"] != row["watched"]
                or row["kind"] not in ("legacy", "direct")
            ):
                raise ValueError("No matching direct predecessor")
            reason = (
                "The franchise model accounts for the long gap since the last comparable release."
                if row["kind"] == "legacy"
                else "The franchise model accounts for growth between the last two comparable releases."
            )
            anchors[q] = Anchor(value=value, reason=reason, specialist=True)
    if seen != set(films):
        raise ValueError("Incomplete specialist slate")
    return anchors


def run(
    root: Path,
    ledger: Path,
    destination: Path,
    *,
    init: bool = False,
    promote: Path | None = None,
    due: bool = False,
    qid: str | None = None,
    opening: date | None = None,
    anchor: Anchor | None = None,
    report: Report | None = None,
    capture: bool = False,
) -> None:
    now = datetime.now(UTC)
    created, films, _ = inputs(ledger, now)
    config = root / "config.json"
    plan = Plan.model_validate_json(config.read_bytes(), strict=True)
    if set(plan.films) != set(films) or any(
        plan.films[q].articles.get("en") != f.article for q, f in films.items()
    ):
        raise ValueError("Stage identities differ from the original ledger")
    identity = {
        "baseline": digest(ledger / "start.json"),
        "config": digest(config),
        "rule": digest(Path(stages.__file__)),
        "workflow": digest(Path(__file__)),
    }
    if sum((init, promote is not None, due)) > 1 or (
        (promote or due) and (qid or report or anchor or capture or opening)
    ):
        raise ValueError("Use separate initialization, promotion and review commands")
    pin = root / "plan-v2.json"
    if init:
        if qid or anchor or capture or report or any(root.glob("Q*/*.json")):
            raise ValueError("Initialize only an empty ledger")
        append(pin, {"created": now.isoformat(), **identity})
    lock = json.loads(pin.read_bytes())
    start = datetime.fromisoformat(lock.pop("created"))
    if lock != identity or not created <= start <= now:
        raise ValueError("Changed inputs or stage logic. Restore the original version.")
    if anchor and anchor.specialist:
        raise ValueError("Only a reviewed competition can supply a specialist estimate")
    if bool(qid) != bool(anchor or report or capture):
        raise ValueError("An update needs a film and new evidence")
    if qid and (qid not in films or films[qid].first != opening or films[qid].first <= now.date()):
        raise ValueError("Confirm the first tracked opening before release")
    output = []
    promotions = specialist_anchors(promote, films, now.date()) if promote else {}
    pending: list[tuple[Path, dict[str, object]]] = []
    for q, f in films.items():
        paths = sorted((root / q).glob("*.json"))
        events: list[Event] = []
        previous = identity["baseline"]
        for position, path in enumerate(paths, 1):
            if path.name != f"{position:05d}.json":
                raise ValueError("Missing or unexpected forecast event")
            record = json.loads(path.read_bytes())
            if record["previous"] != previous:
                raise ValueError("Broken stage history")
            events.append(Event.model_validate(record["event"]))
            if replay(f, plan, events, start, now) != record["history"]:
                raise ValueError("Issued forecast or supporting evidence changed")
            previous = digest(path)
        if due:
            remaining = (f.first - now.date()).days
            if 0 < remaining <= 49:
                publications = [
                    f"{e.report.source.host}@{e.report.published}" for e in events if e.report
                ]
                check = remaining - 1 in CHECKS and not any(
                    e.readings and e.issued.date() == now.date() for e in events
                )
                print(
                    q,
                    f.title,
                    f.first,
                    "capture" if check else "tracking",
                    ",".join(publications) or "no reports",
                )
        if promote and events and (q not in promotions or events[0].anchor != promotions[q]):
            raise ValueError("Promotion requires an unmodified starting slate")
        if qid == q or (q in promotions and not events):
            readings = collect(f, plan.films[q], now) if capture else {}
            if capture and datetime.now(UTC).date() != now.date():
                raise ValueError("Checkpoint expired during capture")
            now = datetime.now(UTC)
            event = Event(
                issued=now,
                qid=q,
                opening=f.first,
                anchor=promotions.get(q, anchor),
                report=report,
                readings=readings,
            )
            events.append(event)
            pending.append(
                (
                    root / q / f"{len(events):05d}.json",
                    {
                        "previous": previous,
                        "event": event.model_dump(mode="json"),
                        "history": replay(f, plan, events, start, now),
                    },
                )
            )
        output.append(
            {
                "title": f.title,
                "opening": f.first.isoformat(),
                "original": f.baseline,
                "history": replay(f, plan, events, start, now),
            }
        )
    if due:
        return
    for path, body in pending:
        path.parent.mkdir(exist_ok=True)
        append(path, body)
    with NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as tmp:
        json.dump({"created": start.isoformat(), "films": output}, tmp, allow_nan=False)
    Path(tmp.name).replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/internal/origins/stages"))
    parser.add_argument("--ledger", type=Path, default=Path("docs/internal/forward"))
    parser.add_argument("--export", type=Path, default=Path("web/data/stages.json"))
    parser.add_argument("--init", action="store_true")
    parser.add_argument(
        "--promote", type=Path, help="Reviewed financial competition CSV for the initial issue"
    )
    parser.add_argument(
        "--due",
        action="store_true",
        help="List eligible films and checkpoint actions without writing",
    )
    parser.add_argument("--film")
    parser.add_argument("--opening", type=date.fromisoformat)
    parser.add_argument("--anchor", type=Path, help="Reviewed financial estimate and reason, JSON")
    parser.add_argument("--report", type=Path, help="Reviewed domestic opening range, JSON")
    parser.add_argument("--capture", action="store_true", help="Fetch reviewed Wikipedia articles")
    args = parser.parse_args()
    try:
        run(
            args.root,
            args.ledger,
            args.export,
            init=args.init,
            promote=args.promote,
            due=args.due,
            qid=args.film,
            opening=args.opening,
            anchor=Anchor.model_validate_json(args.anchor.read_bytes(), strict=True)
            if args.anchor
            else None,
            report=Report.model_validate_json(args.report.read_bytes(), strict=True)
            if args.report
            else None,
            capture=args.capture,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Stage update unavailable: {exc}\n")


if __name__ == "__main__":
    main()
