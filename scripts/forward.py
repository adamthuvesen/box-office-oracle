"""Review a portable, frozen forecast ledger. Network access requires explicit capture."""

import argparse
import csv
import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, cast

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter

from box_office.ingestion.wikimedia_pageviews import fetch, page_url
from scripts.forecast_checkpoints import LEADS, issue
from scripts.forecast_ledger import SCOPE, append, due, outcome
from scripts.track_releases import instant

type Pools = dict[int, list[tuple[float, float]]]


class Film(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    article: str = Field(min_length=1)
    baseline: PositiveInt
    basis: Literal["series", "proxy"]
    combined: PositiveInt
    first: date
    qid: str = Field(pattern=r"^Q[1-9][0-9]*$")
    risk: PositiveInt
    title: str = Field(min_length=1)


class Snapshot(BaseModel):
    created: AwareDatetime
    forecasts: list[Film] = Field(min_length=1)
    pins: dict[str, str]


def inputs(root: Path, now: datetime) -> tuple[datetime, dict[str, Film], Pools]:
    files = {k: (root / k).read_bytes() for k in ("start.json", "peers.json", "pools.json")}
    expected = "".join(f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k, b in files.items())
    if (root / "inputs.sha256").read_text() != expected:
        raise ValueError("Changed inputs. Restore the original reviewed snapshot.")
    snap = Snapshot.model_validate_json(files["start.json"], strict=True)
    films = {f.qid: f for f in snap.forecasts}
    if (
        len(films) != len(snap.forecasts)
        or snap.created > now
        or any(f.first <= snap.created.astimezone(UTC).date() for f in films.values())
    ):
        raise ValueError("Duplicate or mistimed forecast")
    for path in (Path("box_office/ml/demand_risk.py"), Path("scripts/forecast_checkpoints.py")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != snap.pins.get(str(path)):
            raise ValueError(f"Changed forecast rule {path}. Replay its original version.")
    pools = TypeAdapter(Pools).validate_json(files["pools.json"])
    hashes = {str(k): hashlib.sha256(json.dumps(v).encode()).hexdigest() for k, v in pools.items()}
    if set(pools) != set(LEADS) or json.loads(files["peers.json"]) != hashes:
        raise ValueError("Historical peer mismatch")
    return snap.created, films, pools


def read_record(path: Path) -> dict[str, object] | None:
    try:
        record = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    if not isinstance(record, dict):
        raise ValueError(f"Expected a record in {path.name}")
    return cast("dict[str, object]", record)


def checkpoint(
    root: Path, f: Film, lag: int, pool: list[tuple[float, float]], created: datetime, capture: bool
) -> tuple[str, int | None]:
    now = datetime.now(UTC)
    deadline, status = due(now, f.first, lag)
    path = root / f"{f.qid}-{lag}.json"
    if f.basis == "proxy":
        if path.exists():
            raise ValueError("A proxy cannot have an issued readership trial")
        return "proxy", None
    cache = root / "cache"
    saved = read_record(path)
    if saved is not None:
        issued = instant(str(saved.get("issued")))
        if not created <= issued <= now or due(issued, f.first, lag)[1] != "open":
            raise ValueError("Issue outside checkpoint window")
    else:
        if status != "open" or not capture:
            return status, None
        end = deadline.date() - timedelta(days=4)
        receipt = cache / (hashlib.sha256(page_url(f.article, end).encode()).hexdigest() + ".json")
        if not receipt.exists():
            evidence = fetch(f.article, end)
            if evidence is None:
                return "waiting for evidence", None
            cache.mkdir(exist_ok=True)
            append(receipt, evidence)
        issued = datetime.now(UTC)
    measure = issue(cache, f.article, f.first, lag, issued, f.baseline, pool)
    if not measure:
        if saved is not None:
            raise ValueError("Missing evidence for a recorded issue")
        return "waiting for evidence", None
    if saved is None:
        issued = datetime.now(UTC)
        if issued >= deadline:
            return "missed", None
    value = measure["value"]
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid checkpoint estimate")
    digest = hashlib.sha256(json.dumps(pool).encode()).hexdigest()
    result = dict(issued=issued.isoformat(), qid=f.qid, pool=digest, **measure)
    if saved is None:
        append(path, result)
    elif result != saved:
        raise ValueError("Changed issue or supporting evidence")
    return "issued", value


def publish(path: Path, fields: list[str], rows: list[list[object]]) -> None:
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, newline="") as out:
        writer = csv.writer(out)
        writer.writerow(fields)
        writer.writerows(rows)
    Path(out.name).replace(path)


def run(root: Path, capture: str | None = None, actual: list[str] | None = None) -> None:
    now = datetime.now(UTC)
    created, films, pools = inputs(root, now)
    pending: dict[str, object] | None = None
    if capture and capture not in films:
        raise ValueError("Unknown film")
    if actual:
        q, first, amount, *sources = actual
        if q not in films:
            raise ValueError("Unknown film")
        pending = {
            "qid": q,
            "first": first,
            "gross": int(amount),
            "scope": SCOPE,
            "closed": True,
            "sources": sources,
            "recorded": now.isoformat(),
        }

    # Validate the existing ledger before allowing an irreversible append.
    results = {}
    for q, f in films.items():
        path = root / f"{q}-actual.json"
        record = read_record(path)
        if pending and pending["qid"] == q:
            if record is not None:
                raise FileExistsError(path)
            record = pending
        results[q] = outcome(q, f.first, now, record)
    issues = {
        (q, lag): checkpoint(root, f, lag, pools[lag], created, False)
        for q, f in films.items()
        for lag in LEADS
    }
    if pending:
        append(root / f"{pending['qid']}-actual.json", pending)
    if capture:
        for lag in LEADS:
            if issues[capture, lag][0] == "open":
                issues[capture, lag] = checkpoint(
                    root, films[capture], lag, pools[lag], created, True
                )

    schedule: list[list[object]] = []
    scores: list[list[object]] = []
    for q, f in films.items():
        state, gross = results[q]
        trials = {"baseline": f.baseline, "risk": f.risk, "combined": f.combined}
        statuses = []
        for lag in LEADS:
            st, value = issues[q, lag]
            statuses.append(st)
            if value is not None:
                trials[str(lag)] = value
        if gross is not None:
            for arm, pred in trials.items():
                scores.append([q, arm, pred, gross, abs(pred - gross), abs(f.baseline - gross)])
        schedule.append([*f.model_dump().values(), gross, state, *statuses])
        print(q, f.title, *statuses, state)
    publish(
        root / "schedule.csv",
        [*Film.model_fields, "actual", "review", *(f"d{k}" for k in LEADS)],
        schedule,
    )
    publish(
        root / "scores.csv", ["qid", "arm", "estimate", "gross", "error", "baseline_error"], scores
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/internal/forward"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--capture", metavar="QID", help="Fetch only after reviewing article and opening"
    )
    mode.add_argument(
        "--reviewed-closed-worldwide-original-run",
        dest="actual",
        nargs=5,
        metavar=("QID", "FIRST", "USD", "SOURCE1", "SOURCE2"),
    )
    args = parser.parse_args()
    try:
        run(args.root, args.capture, args.actual)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Ledger unavailable: {exc}\n")


if __name__ == "__main__":
    main()
