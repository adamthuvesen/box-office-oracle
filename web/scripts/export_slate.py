"""Build the private 2027 web snapshot from verified offline research exports."""

import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


def checked(folder, name, digest):
    path = folder / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {name}")
    return path


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def checksums(folder):
    return {
        name: digest
        for digest, name in (
            line.split() for line in (folder / "SHA256SUMS").read_text().splitlines()
        )
    }


def money(value):
    return round(float(value)) if value else None


def attach_retention(snapshot, folder, links):
    """Match the specialist's budget grid and reviewed predecessor to the early export."""
    sums = {
        name: digest
        for digest, name in (
            line.split() for line in (folder / "first-run.sha256").read_text().splitlines()
        )
    }
    saved = rows(checked(folder, "scenarios.csv", sums["scenarios.csv"]))
    lookup = {r["qid"]: r for r in saved}
    if len(lookup) != 30 or len(saved) != 30:
        raise ValueError("Incomplete retention snapshot")
    for film in snapshot["films"]:
        prefix = film["title"] + " / "
        prior = [r for r in links if r["qid"] == prefix + "central" and r["worldwide_usd"]][-1]
        cases = []
        basis = lookup[prefix + "central"]["basis"]
        for run, label in zip(film["early"]["cases"], ("central", "low", "high"), strict=True):
            record = lookup[prefix + label]
            if (
                record["basis"] != basis
                or basis not in ("series", "proxy")
                or money(record["budget_usd"]) != run["budget"]
                or record["previous"] != prior["prior_id"]
                or money(record["last_usd"]) != money(prior["worldwide_usd"])
                or money(record["original"]) != run["value"]
            ):
                raise ValueError("Mismatched retention reference for " + prefix + label)
            cases.append({**run, "value": money(record["specialist"])})
        film["retention"] = {"basis": basis, "cases": cases}


def attach_interest(snapshot, path):
    panel = json.loads(path.read_text())
    if set(panel) != {film["title"] for film in snapshot["films"]}:
        raise ValueError("Search titles differ from the forecast slate")
    for film in snapshot["films"]:
        row = panel[film["title"]]
        start, end = date.fromisoformat(row["start"]), date.fromisoformat(row["end"])
        if end - start != timedelta(days=41) or end > date.fromisoformat(snapshot["asOf"]):
            raise ValueError("Invalid search window")
        for key in ("web", "youtube"):
            series = row[key]
            url = urlsplit(series["href"])
            params = parse_qs(url.query)
            if (
                url.scheme != "https"
                or url.netloc != "trends.google.com"
                or url.path != "/trends/explore"
                or params.get("gprop") != (["youtube"] if key == "youtube" else None)
                or params.get("date") != [f"{start} {end}"]
                or params.get("geo")
                or row["query"] not in params["q"][0].split(",")
                or any(not 0 <= series[k] <= 100 for k in ("before", "after"))
            ):
                raise ValueError("Invalid search chart for " + film["title"])
        film["interest"] = row


def build(research, atlas, retention=None, interest=None):
    early = research / "early"
    original = research / "slate-2027"
    hashes = checksums(early)

    def read(name):
        return rows(checked(early, name, hashes[name]))

    manifest = json.loads(
        checked(original, "manifest.json", checksums(original)["manifest.json"]).read_text()
    )

    def frozen(name):
        return rows(checked(original, name, manifest["outputs"][name]))

    films = {r["qid"]: r for r in read("films.csv")}
    predictions = {r["qid"]: money(r["forecast_usd"]) for r in read("predictions.csv")}
    links = read("predecessors.csv")
    ranks = frozen("ranked.csv")
    runs = frozen("projections.csv")
    if (
        len(ranks) != 10
        or len(runs) != 57
        or len(films) != 30
        or films.keys() != predictions.keys()
    ):
        raise ValueError("Incomplete 2027 export")

    db = sqlite3.connect(atlas.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    titles = {
        "calendar-doomsday": "Avengers: Doomsday",
        "Q29588607": "Spider-Man: Into the Spider-Verse",
    }
    for key in {r["prior_id"] for r in links} - titles.keys():
        titles[key] = db.execute("SELECT name FROM film WHERE qid=?", (key,)).fetchone()[0]
    db.close()

    result = []
    for art, item in enumerate(ranks):
        title = item["title"]
        central = title + " / central"
        history = [r for r in links if r["qid"] == central]

        # The reported Spider-Verse gross and calendar-only Avengers release
        # belong exclusively to the early model's inputs.
        def prior(row, frozen=False):
            gross = money(row["worldwide_usd"])
            reported = row["prior_id"] == "Q76448600"
            return {
                "year": int(row["release"][:4]),
                "title": titles[row["prior_id"]],
                "value": None if reported and frozen else gross,
                "reported": reported and not frozen,
            }

        earlier = [prior(r, True) for r in history if r["prior_id"] != "calendar-doomsday"]
        if len(earlier) != int(item["prior_titles"]) or sum(
            bool(r["value"]) for r in earlier
        ) != int(item["scoped"]):
            raise ValueError("Mismatched predecessor coverage")
        current = []
        for label, pct in (("central", 100), ("low", 70), ("high", 135)):
            key = title + " / " + label
            inputs = films[key]
            if inputs["as_of"] != manifest["asof"] or inputs["proxy_qid"] != item["proxy"]:
                raise ValueError("Mismatched snapshot or profile")
            current.append(
                {
                    "budget": money(inputs["budget_usd"]),
                    "pct": pct,
                    "team": titles[inputs["proxy_qid"]],
                    "value": predictions[key],
                }
            )
        archived = [
            {
                "budget": money(r["scenario_usd"]),
                "pct": round(float(r["cost_multiplier"]) * 100),
                "team": titles[r["proxy"]],
                "value": money(r["forecast_usd"]),
            }
            for r in runs
            if r["title"] == title
        ]
        if (
            archived[0]["value"] != money(item["forecast_usd"])
            or archived[0]["team"] != current[0]["team"]
        ):
            raise ValueError("Central run mismatch")
        result.append(
            {
                "id": art,
                "title": title,
                "date": item["us"],
                "early": {"history": [prior(r) for r in history], "cases": current},
                "frozen": {"history": earlier, "cases": archived},
            }
        )
    snapshot = {"asOf": manifest["asof"], "films": result}
    if retention is not None:
        attach_retention(snapshot, retention, links)
    if interest is not None:
        attach_interest(snapshot, interest)
    return snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path, help="Directory containing early/ and slate-2027/")
    parser.add_argument("atlas", type=Path, help="Read-only historical film-research.sqlite")
    parser.add_argument("--retention", type=Path, help="Verified strength study directory")
    parser.add_argument("--interest", type=Path, help="Paired Trends medians from search_replay")
    args = parser.parse_args()
    snapshot = build(args.research, args.atlas, args.retention, args.interest)
    data = Path(__file__).resolve().parents[1] / "data"
    data.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=data, delete=False) as stream:
        json.dump(snapshot, stream)
    Path(stream.name).replace(data / "slate-2027.json")


if __name__ == "__main__":
    main()
