"""Assemble the private Edition read model from local reviewed exports only."""

import argparse
import csv
import hashlib
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import median
from urllib.parse import quote, urlsplit

DATA = Path(__file__).resolve().parents[1] / "data"
FACTORS = ["power", "consistency", "momentum", "attention", "longevity", "reach", "resilience"]


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def daily(cache, observation, end, article, captured):
    if observation["median"] is None:
        return []
    url = observation["url"]

    first = end - timedelta(days=41)
    slug = quote(article.replace(" ", "_"), safe="")
    require(
        url == "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"en.wikipedia.org/all-access/user/{slug}/daily/{first:%Y%m%d}/{end:%Y%m%d}",
        "Incorrect lead or title",
    )
    doc = json.loads((cache / (hashlib.sha256(url.encode()).hexdigest() + ".json")).read_bytes())
    require(
        doc["url"] == url
        and doc["sha"] == observation["sha"]
        and datetime.fromisoformat(doc["when"]) <= captured,
        "Unverified series",
    )
    points = [doc["counts"][(first + timedelta(days=i)).strftime("%Y%m%d")] for i in range(42)]
    require(median(points) == observation["median"], "Changed daily counts")
    return points


def link(url):
    p = urlsplit(url)
    require(
        p.scheme == "https" and p.hostname and not p.username and not p.password, "Invalid source"
    )
    return url


def assemble(root):
    base = root / "strength"
    track = root / "tracking"
    slate = json.loads((DATA / "slate-2027.json").read_bytes())
    titles = {r["title"]: r["id"] for r in slate["films"]}
    future = {
        r["qid"].removesuffix(" / central"): r
        for r in read(base / "upcoming.csv")
        if r["qid"].endswith(" / central")
    }
    require(titles.keys() == future.keys(), "Mismatched slate")
    archive = json.loads((DATA / "worldwide.json").read_bytes())
    films = {k: [title, year, usd] for k, title, year, usd, *_ in archive["films"]}
    for m in slate["films"]:
        for r in m["early"]["history"]:
            if r["reported"] and r["title"] == "Spider-Man: Across the Spider-Verse":
                films["Q76448600"] = [r["title"], r["year"], r["value"]]
    groups = {}
    seen = set()
    for r in read(base / "catalog.csv") + read(base / "additional.csv"):
        key = r["qid"]
        if not r["brand"]:
            continue
        require(key not in seen and key in films, "Unmatched archive film")
        seen.add(key)
        group = groups.setdefault(r["brand"], {"parent": r["umbrella"], "films": []})
        require(r["umbrella"] == group["parent"], "Inconsistent brand")
        group["films"].append([key, *films[key], r["series"]])
    brands = []
    for r in read(base / "ratings.csv"):
        if r["level"] != "brand":
            continue
        group = groups.pop(r["name"])
        require(len(group["films"]) == int(r["n"]), "Inconsistent brand history " + r["name"])
        group["films"].sort(key=lambda m: m[2])
        brands.append(
            dict(
                **group,
                name=r["name"],
                score=round(float(r["score"]), 3),
                factors=[round(float(r[k]), 1) if r[k] else None for k in FACTORS],
            )
        )
    require(not groups, "Missing ratings")
    brands.sort(key=lambda m: -m["score"])
    latest = max((track / "snapshots").glob("*.json"))
    snap = json.loads(latest.read_bytes())
    captured = datetime.fromisoformat(snap["captured"])
    cache = track / "franchise/cache"
    signals = []
    for row in snap["rows"]:
        f = row["film"]
        title = f["title"]
        rel = future[title]
        a = row["attention"]
        t = row["tickets"]
        h = row["franchise"]
        end = captured.date() - timedelta(days=4)
        opening = date.fromisoformat(f["opening"])
        lead = (opening - end).days
        require(
            lead > 0 and all(r["wiki"] == f["wiki"] for r in (a, t, row["rollout"], *row["plans"])),
            "Unmatched film",
        )
        prior_end = date.fromisoformat(f["prior_opening"]) - timedelta(days=lead)
        signals.append(
            {
                "id": titles[title],
                "title": title,
                "brand": rel["brand"],
                "series": rel["series"],
                "opening": f["opening"],
                "reference": f["reference"],
                "related": f["relationship"] == "related",
                "end": str(end),
                "priorEnd": str(prior_end),
                "lead": lead,
                "current": daily(cache, h["current"], end, f["article"], captured),
                "previous": daily(cache, h["previous"], prior_end, f["reference"], captured),
                "web": float(a["search"]) if a["search"] else None,
                "yt": float(a["youtube_search"]) if a["youtube_search"] else None,
                "through": a["asof"],
                "term": a["term"],
                "webSource": link(a["search_source"]),
                "ytSource": link(a["youtube_search_source"]),
                "launch": [
                    int(a["views"]),
                    a["views_origin"],
                    link(a["views_source"]),
                    a["views_published"],
                ]
                if a["views"]
                else None,
                "video": [
                    a["yt_asof"][:10],
                    int(a["yt_24h"]),
                    int(a["yt_7d"]),
                    int(a["yt_likes"]),
                    int(a["yt_comments"]),
                    link(a["yt_source"]),
                ]
                if a["yt_asof"]
                else None,
                "markets": sorted(
                    [
                        [p["market"], p["date"], link(p["source"]), p["evidence"]]
                        for p in row["plans"]
                        if p["market"] != "INTL"
                    ],
                    key=lambda p: p[1],
                ),
                "planAsOf": row["rollout"]["asof"],
                "venues": [t["asof"][:10], int(t["shows"]), int(t["cinemas"]), link(t["source"])]
                if t["shows"] and t["cinemas"] and t["market"] == "FR"
                else None,
                "sales": [
                    [
                        s["market"],
                        s["asof"][:10],
                        int(s["presold"]),
                        int(s["capacity"]) if s["capacity"] else None,
                        link(s["source"]),
                    ]
                    for k in ["tickets", "imported"]
                    if (s := row.get(k)) and s["presold"]
                ],
            }
        )
    require({s["brand"] for s in signals} <= {b["name"] for b in brands}, "Missing brand")
    results = {
        r["model"]: [int(r["films"]), float(r["mdape"]), float(r["mae_m"])]
        for r in read(base / "metrics.csv")
        if r["slice"] == "primary"
    }
    replay = next(
        r
        for r in read(track / "franchise/strict.csv")
        if r["group"] == "all" and r["model"] == "policy"
    )
    return {
        "asOf": str(captured.date()),
        "brands": brands,
        "signals": signals,
        "early": results["specialist"],
        "repeat": results["last_usd"],
        "four": [int(replay["n"]), float(replay["median"]), float(replay["mae"])],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    payload = json.dumps(assemble(cli.parse_args().root), allow_nan=False, separators=(",", ":"))
    target = DATA / "intelligence.json"
    target.with_suffix(".tmp").write_text(payload)
    target.with_suffix(".tmp").replace(target)
