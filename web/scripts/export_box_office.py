"""Private, display-only exports. Do not mix catalog revenue with forecast inputs."""

import argparse
import json
import math
import sqlite3
import tempfile
from pathlib import Path

from export_slate import checked, checksums, rows

# Same broad genre groupings as the archive's historical cohort.
GENRES = {
    "Q130232": "Drama",
    "Q188473": "Action",
    "Q157443": "Comedy",
    "Q319221": "Adventure",
    "Q157394": "Fantasy",
    "Q471839": "Science Fiction",
    "Q2484376": "Thriller",
    "Q959790": "Crime",
    "Q200092": "Horror",
    "Q1361932": "Family",
    "Q1200678": "Mystery",
    "Q1054574": "Romance",
    "Q369747": "War",
    "Q202866": "Animation",
    "Q20650540": "Animation",
    "Q2143665": "Family",
    "Q859369": "Drama",
    "Q1535153": "Superhero",
    "Q842256": "Musical",
}


def save(name, movies, stamp):
    if not movies or len({m[0] for m in movies}) != len(movies):
        raise ValueError("Missing or repeated movie identities")
    target = Path(__file__).resolve().parents[1] / "data"
    target.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=target, delete=False) as out:
        json.dump(
            {"date": stamp, "films": sorted(movies, key=lambda m: -m[3])},
            out,
            allow_nan=False,
            separators=(",", ":"),
        )
    Path(out.name).replace(target / name)
    print(f"{name} · {len(movies):,} movies")


def export_catalog(path):
    import pyarrow.parquet as pq

    columns = [
        "tmdb_id",
        "title",
        "release_year",
        "release_date",
        "status",
        "genres",
        "worldwide_gross",
        "production_budget",
        "collection_id",
        "collection_name",
        "has_theatrical_release",
        "adult",
        "runtime",
        "fetched_at",
    ]
    data = pq.read_table(path, columns=columns)
    movies = []
    days = set()
    for r in data.to_pylist():
        gross = r["worldwide_gross"] or 0
        if (
            r["adult"] is not False
            or r["status"] != "Released"
            or not r["has_theatrical_release"]
            or (r["runtime"] or 0) < 60
            or not math.isfinite(gross)
            or gross < 5000000
        ):
            continue
        days.add(r["fetched_at"][:10])
        if r["release_year"] != int(r["release_date"][:4]):
            raise ValueError("Inconsistent release year")
        budget = r["production_budget"] or 0
        collection = r["collection_id"]
        movies.append(
            [
                str(r["tmdb_id"]),
                r["title"],
                r["release_year"],
                round(gross),
                round(budget) if budget > 0 else None,
                r["genres"].split(", ") if r["genres"] else [],
                int(collection) if collection else None,
                (r["collection_name"] or "").removesuffix(" Collection") or None,
                None,
            ]
        )
    if len(days) != 1:
        raise ValueError("Expected one catalog snapshot")
    save("box-office.json", movies, days.pop())


def export_world(folder, screened):
    db = checked(folder, "film-research.sqlite", checksums(folder)["film-research.sqlite"])
    conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    records = conn.execute(
        "SELECT qid,name,year,world_usd,budget_usd,genre_ids FROM world_named"
    ).fetchall()
    conn.close()
    forecasts = {}
    if screened:
        from box_office.ml.target import to_log_target

        hashes = checksums(screened)
        targets = {
            r["qid"]: float(r["gross_usd"])
            for r in rows(checked(screened, "inputs.csv", hashes["inputs.csv"]))
        }
        reference = rows(checked(screened, "reference.csv", hashes["reference.csv"]))
        predictions = rows(screened / "predictions.csv")
        actual = {qid: (year, gross) for qid, _, year, gross, _, _ in records}
        for row, ref in zip(predictions, reference, strict=True):
            qid = row["qid"]
            value = float(row["forecast_usd"])
            if (
                qid != ref["qid"]
                or row["year"] != ref["year"]
                or actual[qid] != (int(row["year"]), targets[qid])
                or not math.isclose(
                    to_log_target(value), float(ref["peer"]), rel_tol=0, abs_tol=1e-8
                )
            ):
                raise ValueError("Unmatched historical replay")
            forecasts[qid] = round(value)
    movies = []
    for qid, name, year, gross, budget, genres in records:
        if qid == "Q29588607":
            name = "Spider-Man: Into the Spider-Verse"
        tags = sorted({GENRES[g] for g in (genres or "").split("|") if g in GENRES})
        movies.append(
            [
                qid,
                name,
                year,
                round(gross),
                round(budget) if budget else None,
                tags,
                None,
                None,
                forecasts.get(qid),
            ]
        )
    save("worldwide.json", movies, json.loads((folder / "manifest.json").read_text())["utc"][:10])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--screened", type=Path)
    args = parser.parse_args()
    if args.catalog:
        export_catalog(args.catalog)
    if args.atlas:
        export_world(args.atlas, args.screened)
