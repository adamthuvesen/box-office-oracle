"""Discover dated 2027 calendar candidates from Wikipedia and enrich via Wikidata.

Only discover() contacts Wikimedia. National lists are schedules, not evidence of
a wide opening or a verified theatrical window. Preserve source revisions for review.
"""

import json
import re
import time
from calendar import month_abbr, month_name
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

_MARKETS = {
    "American": "US",
    "Chinese": "CN",
    "Japanese": "JP",
    "Hindi": "IN",
    "Telugu": "IN",
    "Tamil": "IN",
    "South Korean": "KR",
    "British": "GB",
}
_MONTHS = {names[i].upper(): i for names in (month_name, month_abbr) for i in range(1, 13)}
_FILMS = {"Q11424", "Q18011172", "Q202866", "Q138796945", "Q20650540"}
_PLATFORMS = re.compile(
    r"\b(?:Netflix|Prime Video|Zee ?5|Hulu|Disney\+|Apple TV|JioHotstar|Peacock \(streaming)", re.I
)
_GENRES = (
    "action",
    "adventure",
    "animation",
    "comedy",
    "crime",
    "drama",
    "family",
    "fantasy",
    "horror",
    "musical",
    "mystery",
    "romance",
    "science fiction",
    "superhero",
    "thriller",
    "war",
)
_COUNTRIES = {
    "Q30": "US",
    "Q145": "GB",
    "Q17": "JP",
    "Q668": "IN",
    "Q148": "CN",
    "Q884": "KR",
    "Q183": "DE",
    "Q142": "FR",
    "Q16": "CA",
    "Q408": "AU",
    "Q29": "ES",
    "Q38": "IT",
    "Q664": "NZ",
    "Q27": "IE",
    "Q252": "ID",
    "Q96": "MX",
    "Q34": "SE",
    "Q31": "BE",
    "Q159": "RU",
    "Q155": "BR",
    "Q865": "TW",
    "Q8646": "HK",
    "Q55": "NL",
    "Q20": "NO",
}


def _fetch(session: requests.Session, domain: str, **params: str) -> dict[str, Any]:
    time.sleep(0.5)
    response = session.get(
        f"https://{domain}/w/api.php",
        params={"format": "json", "formatversion": "2", "maxlag": "5", **params},
        timeout=45,
        allow_redirects=False,
    )
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise ValueError(f"Wikimedia API error: {payload['error']['code']}")
    return payload


def _schedule(page: dict[str, Any], market: str) -> list[dict[str, Any]]:
    """Parse only Opening tables. A day cell applies to its declared rowspan."""
    revision = page["revisions"][0]
    source = f"https://en.wikipedia.org/wiki/{quote(page['title'].replace(' ', '_'))}?oldid={revision['revid']}"
    content = re.sub(r"<!--.*?-->", "", revision["slots"]["main"]["content"], flags=re.S)
    records = []
    for table in re.findall(r"^\{\|(.*?)^\|\}", content, flags=re.M | re.S):
        if not re.search(r"\|\s*Opening\b", table, re.I):
            continue
        month = left = day = 0
        for row in re.split(r"^\|-.*$", table, flags=re.M):
            lines = row.strip().splitlines()
            if not lines:
                continue
            if re.search(r"<br\s*/?>", lines[0], re.I) and "rowspan" in lines[0]:
                label = re.sub(r"<[^>]*>|'|\s", "", lines.pop(0).split("|")[-1]).upper()
                month = _MONTHS.get(label, 0)
                left = 0
            if not lines or not month:
                continue
            day_cell = lines[0].split("|")[-1].strip(" '")
            if day_cell.isdecimal():
                day = int(day_cell)
                span = re.search(r'rowspan\s*=\s*"?(\d+)', lines.pop(0))
                left = int(span[1]) if span else 1
            if not left or not lines:
                continue
            left -= 1
            cell = lines[0].split("||")[0].removeprefix("|").strip()
            cell = re.sub(r"^(?:style|align|data-sort-value)=[^|]*\|\s*", "", cell)
            link = re.fullmatch(r"'*\[\[([^|\]]+)(?:\|([^\]]+))?\]\]'*", cell)
            article = link[1] if link and "#" not in link[1] else None
            title = ((link[2] or link[1]) if link else cell).replace("''", "").strip()
            if (
                not title
                or any(ch in title for ch in "[]{}<>|")
                or title.upper() in {"TBA", "TBD", "UNTITLED FILM"}
            ):
                continue
            records.append(
                {
                    "title": title,
                    "article": article,
                    "date": date(2027, month, day).isoformat(),
                    "market": market,
                    "source": source,
                    "scope": "streaming-review"
                    if _PLATFORMS.search(row.split("<ref")[0])
                    else "scheduled",
                }
            )
    return records


def _ids(entity: dict[str, Any], prop: str) -> list[str]:
    return [
        qid
        for claim in entity.get("claims", {}).get(prop, [])
        if claim["rank"] != "deprecated"
        if (qid := claim["mainsnak"].get("datavalue", {}).get("value", {}).get("id"))
    ]


_COUNTRY_NAMES = {
    "United States": "US",
    "United Kingdom": "GB",
    "Japan": "JP",
    "India": "IN",
    "China": "CN",
    "South Korea": "KR",
    "Australia": "AU",
    "New Zealand": "NZ",
    "France": "FR",
    "Germany": "DE",
    "Canada": "CA",
    "Spain": "ES",
    "Italy": "IT",
    "Ireland": "IE",
    "Philippines": "PH",
    "Hong Kong": "HK",
    "Brazil": "BR",
    "Sweden": "SE",
    "Austria": "AT",
    "Malaysia": "MY",
}


def _article(page: dict[str, Any]) -> dict[str, Any]:
    # Use only the film infobox and lead's first description.
    revision = page["revisions"][0]
    content = re.sub(
        r"<!--.*?-->|<ref\b[^>]*(?:/>|>.*?</ref>)",
        "",
        revision["slots"]["main"]["content"],
        flags=re.S | re.I,
    )
    if not re.search(r"\{\{\s*infobox[ _]+film\b", content, re.I):
        return {}
    clean = re.sub(
        r"\[\[([^|\]]+)(?:\|([^\]]+))?\]\]",
        lambda m: re.sub(r"<br\s*/?>", " ", m[2] or m[1], flags=re.I),
        content,
    )
    country_field = re.search(r"^\|\s*countr(?:y|ies)\s*=(.*?)(?=^\s*\||^\}\})", clean, re.M | re.S)
    countries = (
        [
            _COUNTRY_NAMES[c]
            for c in re.findall(r"\b(?:" + "|".join(_COUNTRY_NAMES) + r")\b", country_field[1])
        ]
        if country_field
        else []
    )
    field = re.search(r"^\|\s*distributor\s*=([^\n]*)", clean, re.M)
    distributor = re.sub(r"<br\s*/?>", " / ", field[1], flags=re.I).strip() if field else ""
    if distributor.casefold() in {"see below", "tba", "tbd", "unknown"} or not re.fullmatch(
        r"[\w /.&'\u2019\u2013-]{2,65}", distributor
    ):
        distributor = None
    lead = re.search(r"^.*?'''[^\n]*?\bis\s+([^\n.]{1,200}?)\bfilm\b", clean, re.M)
    return {
        "streaming": any(_PLATFORMS.search(line) and "2027" in line for line in clean.splitlines()),
        "countries": countries,
        "distributor": distributor,
        "description": lead[1].lower().replace("live-action", "") if lead else "",
        "source": f"https://en.wikipedia.org/wiki/{quote(page['title'].replace(' ', '_'))}?oldid={revision['revid']}",
    }


def _attach_articles(session: requests.Session, films: dict[str, Any]) -> None:
    titles = sorted(films)
    for i in range(0, len(titles), 40):
        result = _fetch(
            session,
            "en.wikipedia.org",
            action="query",
            prop="pageprops|revisions",
            ppprop="wikibase_item",
            rvprop="ids|content",
            rvsection="0",
            rvslots="main",
            titles="|".join(titles[i : i + 40]),
        )
        for page in result["query"]["pages"]:
            film = films.get(page["title"])
            if (
                film
                and "revisions" in page
                and page.get("pageprops", {}).get("wikibase_item") == film["id"]
            ):
                film["articleFacts"] = _article(page)


def _collect(
    session: requests.Session,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    lists = {f"List of {name} films of 2027": code for name, code in _MARKETS.items()}
    response = _fetch(
        session,
        "en.wikipedia.org",
        action="query",
        prop="revisions",
        rvprop="ids|content",
        rvslots="main",
        titles="|".join(lists),
    )
    records = [
        row
        for page in response["query"]["pages"]
        if "revisions" in page
        for row in _schedule(page, lists[page["title"]])
    ]
    if not any(row["market"] == "US" for row in records):
        raise ValueError("No US release calendar found")
    articles = sorted({row["article"] for row in records if row["article"]})
    films = {}
    for i in range(0, len(articles), 40):
        result = _fetch(
            session,
            "www.wikidata.org",
            action="wbgetentities",
            sites="enwiki",
            titles="|".join(articles[i : i + 40]),
            props="info|claims|sitelinks",
            sitefilter="enwiki",
        )
        for entity in result["entities"].values():
            if _FILMS.intersection(_ids(entity, "P31")) and "enwiki" in entity["sitelinks"]:
                films[entity["sitelinks"]["enwiki"]["title"]] = entity
    ids = sorted(
        {
            qid
            for film in films.values()
            for prop in ("P136", "P179", "P750")
            for qid in _ids(film, prop)
        }
    )
    labels = {}
    for i in range(0, len(ids), 50):
        result = _fetch(
            session,
            "www.wikidata.org",
            action="wbgetentities",
            ids="|".join(ids[i : i + 50]),
            props="labels",
            languages="en",
        )
        labels.update(
            {
                qid: item["labels"]["en"]["value"]
                for qid, item in result["entities"].items()
                if "en" in item.get("labels", {})
            }
        )
    _attach_articles(session, films)
    return records, films, labels


def _enrich(row: dict[str, Any], films: dict[str, Any], labels: dict[str, str]) -> dict[str, Any]:
    film = films.get(row["article"], {})
    key = f"2027:{row['market']}:{row['title'].casefold()}"
    identifier = film.get("id", "list-" + sha256(key.encode()).hexdigest()[:20])
    previous = next(iter(_ids(film, "P155")), None)
    series = _ids(film, "P179")
    countries = [_COUNTRIES[q] for q in _ids(film, "P495") if q in _COUNTRIES]
    article = film.get("articleFacts", {})
    countries = countries or article.get("countries", [])
    genres = " ".join(labels.get(q, "") for q in _ids(film, "P136")).lower()
    genres += " " + article.get("description", "")
    genres = (
        genres.replace("animated", "animation")
        .replace("romantic", "romance")
        .replace("space opera", "science fiction")
        .replace("slasher", "horror")
        .replace("heist", "crime")
    )
    if {"Q20650540", "Q202866", "Q138796945"}.intersection(_ids(film, "P31")):
        genres += " animation"
    distributors = []
    for statement in film.get("claims", {}).get("P750", []):
        qid = statement["mainsnak"].get("datavalue", {}).get("value", {}).get("id")
        regions = [
            _COUNTRIES.get(place.get("datavalue", {}).get("value", {}).get("id"))
            for prop in ("P17", "P2541", "P291")
            for place in statement.get("qualifiers", {}).get(prop, [])
        ]
        if qid and statement["rank"] != "deprecated" and (not regions or row["market"] in regions):
            distributors.append(qid)
    distributor = next((labels[q] for q in distributors if q in labels), None)
    distributor = distributor or article.get("distributor")
    if article.get("streaming") or (distributor and _PLATFORMS.search(distributor)):
        row = {**row, "scope": "streaming-review"}
    return {
        **row,
        "id": identifier,
        "article": row["article"] if film else None,
        "country": row["market"] if row["market"] in countries else next(iter(countries), None),
        "genres": [g for g in _GENRES if re.search(rf"\b{g}\b", genres)],
        "distributor": distributor,
        "distributorIds": distributors,
        "directorIds": _ids(film, "P57"),
        "companyIds": _ids(film, "P272"),
        "actorIds": _ids(film, "P161"),
        "franchise": next((labels[q] for q in series if q in labels), None),
        "seriesIds": series,
        "previous": previous,
        "kind": "sequel" if previous else "adaptation" if _ids(film, "P144") else None,
        "articleSource": article.get("source"),
        "metadataSource": f"https://www.wikidata.org/wiki/{identifier}?oldid={film['lastrevid']}"
        if film
        else None,
    }


def discover(cache: Path) -> list[dict[str, Any]]:
    """Refresh public schedules on explicit invocation. Preserve last good file on errors."""
    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "BoxOfficeOracle/1.0 (https://github.com/adamthuvesen/box-office-oracle)"
        )
        records, films, labels = _collect(session)
    result = sorted(
        (_enrich(row, films, labels) for row in records),
        key=lambda row: (row["date"], row["market"], row["id"]),
    )
    cache.mkdir(parents=True, exist_ok=True)
    temporary = cache / "discovered.json.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(cache / "discovered.json")
    return result


def release_facts(qids: list[str]) -> dict[str, Any]:
    """One public identity check, retaining only dates, revisions and article titles."""
    if not 1 <= len(qids) <= 50 or any(not re.fullmatch(r"Q[1-9][0-9]*", q) for q in qids):
        raise ValueError("Invalid Wikidata roster")
    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "BoxOfficeOracle/1.0 (https://github.com/adamthuvesen/box-office-oracle)"
        )
        data = _fetch(
            session,
            "www.wikidata.org",
            action="wbgetentities",
            ids="|".join(qids),
            props="info|claims|sitelinks",
            sitefilter="enwiki|eswiki|frwiki|jawiki|zhwiki",
        )
    if data.get("warnings") or set(data["entities"]) != set(qids):
        raise ValueError("Incomplete identity response")
    facts = {}
    for q, entity in data["entities"].items():
        if (
            entity["id"] != q
            or entity.get("redirect")
            or entity["type"] != "item"
            or not _FILMS.intersection(_ids(entity, "P31"))
        ):
            raise ValueError("Unexpected film identity")
        dates = set()
        for claim in entity["claims"].get("P577", []):
            stamp = claim["mainsnak"].get("datavalue", {}).get("value", {})
            if (
                claim["rank"] == "deprecated"
                or stamp.get("precision") != 11
                or stamp.get("before")
                or stamp.get("after")
            ):
                continue
            if stamp["time"].startswith("+"):
                dates.add(date.fromisoformat(stamp["time"][1:11]).isoformat())
        facts[q] = {
            "revision": entity["lastrevid"],
            "dates": sorted(dates),
            "articles": {
                k.removesuffix("wiki"): s["title"]
                for k, s in entity["sitelinks"].items()
                if k in {"enwiki", "eswiki", "frwiki", "jawiki", "zhwiki"}
            },
        }
    return facts
