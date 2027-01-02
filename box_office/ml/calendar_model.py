"""Private early worldwide estimates for movies outside the curated slate.

Only explicitly worldwide development outcomes enter the fit. Historical metadata
is retrospective. These estimates are neither four-week forecasts nor intervals.
"""

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from box_office.ml.early import GENRES
from box_office.ml.franchise import reviewed_releases
from box_office.ml.origins import mature_on
from box_office.ml.target import from_log_target, to_log_target

type Movie = dict[str, Any]
_COUNTRIES = ["AU", "CA", "CN", "DE", "ES", "FR", "IN", "JP", "KR", "UK"]
_CREDITS = {"directorIds": "director_ids", "companyIds": "studio_ids", "actorIds": "actor_ids"}
_MIN_PEERS = 5


def _credits(atlas: Path) -> dict[str, Movie]:
    path = atlas / "world-sample.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if f"{digest}  {path.name}" not in (atlas / "SHA256SUMS").read_text().splitlines():
        raise ValueError("Unverified historical credits")
    with path.open(newline="") as stream:
        return {
            r["qid"]: {
                key: r[column].split("|") if r[column] else [] for key, column in _CREDITS.items()
            }
            for r in csv.DictReader(stream)
        }


def _archive(history: Path, atlas: Path | None) -> list[Movie]:
    fields = [
        "qid",
        "year",
        "gross_usd",
        "missing",
        "logb",
        "adapt",
        "country_us",
        "new_imdb_animation",
        *GENRES,
        *("new_country_" + c.lower() for c in _COUNTRIES),
    ]
    data = pd.read_csv(
        history / "early/history.csv", usecols=lambda col: col in [*fields, "known_on"]
    )
    rows = reviewed_releases(data, pd.read_csv(history / "franchise/lineage.csv"))
    series = (
        pd.read_csv(history / "strength/catalog.csv", keep_default_na=False)
        .set_index("qid", verify_integrity=True)
        .series.to_dict()
    )
    records = json.loads((history.parents[1] / "web/data/worldwide.json").read_text())["films"]
    names = {r[0]: r for r in records}
    credits = _credits(atlas) if atlas else {}
    result: list[Movie] = []
    latest: dict[str, Movie] = {}
    for r in rows.sort_values(["first_date", "qid"]).to_dict("records"):
        key = str(r["qid"])
        _, title, year, usd, *_ = names[key]
        if year != r["year"] or usd != round(r["gross_usd"]):
            raise ValueError("Inconsistent worldwide history")
        origin = (
            "US"
            if r["country_us"]
            else next((c for c in _COUNTRIES if r["new_country_" + c.lower()]), "")
        )
        genres = [g for g in GENRES if r[g] or (g == "animation" and r["new_imdb_animation"])]
        sid = series[key]
        opened = r["first_date"].date()
        # Treat possible January 1 placeholders as year-only dates.
        if opened.month == 1 and opened.day == 1:
            opened = date(year, 12, 31)
        known = r.get("known_on")
        prior = latest.get(sid)
        movie: Movie = dict(
            id=key,
            title=title,
            year=year,
            value=usd,
            country=origin,
            genres=genres,
            franchise=sid,
            budget=None if r["missing"] else round(r["cost"]),
            maturity=mature_on(opened, date.fromisoformat(known) if pd.notna(known) else None),
            kind="sequel"
            if prior and prior["maturity"] < date(year, 1, 1)
            else "adaptation"
            if r["adapt"]
            else None,
            **credits.get(key, {}),
        )
        result.append(movie)
        if sid:
            latest[sid] = movie
    return result


def _genres(film: Movie) -> set[str]:
    return {
        str(g).lower().replace("sci-fi", "science fiction") for g in film.get("genres") or []
    } & set(GENRES)


def _features(film: Movie, with_genres: bool, with_budget: bool, credits: bool) -> dict[str, float]:
    country = film.get("country")
    # Allow less shrinkage for the much larger US cohort.
    values = {f"country:{country}": 3.0, "US": 3.0 * int(country == "US")}
    if with_genres:
        values.update(dict.fromkeys(_genres(film), 1.0))
    if with_budget:
        values["budget"] = math.log(film["budget"] / 40e6)
    if film.get("kind") in ("sequel", "adaptation"):
        values[film["kind"]] = 1.0
    for key, weight in (("actorIds", 0.6), ("directorIds", 1.3), ("companyIds", 1.6)):
        if credits:
            values.update({key + qid: weight for qid in film.get(key) or []})
    return values


@dataclass
class _Fit:
    movies: list[Movie]
    vectorizer: DictVectorizer
    ridge: Ridge
    matrix: Any

    @classmethod
    def train(cls, movies: list[Movie], genre: bool, budget: bool, credits: bool) -> _Fit:
        rows = [m for m in movies if (not budget or m["budget"]) and (not genre or m["genres"])]
        vec = DictVectorizer()
        matrix = vec.fit_transform([_features(m, genre, budget, credits) for m in rows])
        target = to_log_target(np.array([m["value"] for m in rows], dtype=float))
        fit = Ridge(alpha=6.0, solver="lsqr", tol=1e-7).fit(matrix, target)
        return cls(rows, vec, fit, matrix)


def _comp(m: Movie) -> Movie:
    return {"title": m["title"], "year": m["year"], "value": m["value"]}


def _reviewed_prior(item: Movie, as_of: date) -> Movie | None:
    """A reviewed direct predecessor can anchor a forecast, never enter the fit."""
    year, gross, title = item["year"], item["value"], item["title"]
    if (
        type(year) is not int
        or year < 1900
        or type(gross) is not int
        or gross <= 0
        or not isinstance(title, str)
        or not title.strip()
    ):
        raise ValueError("Invalid reviewed predecessor")
    opening = date.fromisoformat(item["opening"]) if item.get("opening") else date(year, 12, 31)
    if opening.year != year:
        raise ValueError("Inconsistent predecessor opening")
    known = date.fromisoformat(item["known_on"]) if item.get("known_on") else None
    return _comp(item) if mature_on(opening, known) < as_of else None


def _missing(reason: str, n: int = 0) -> Movie:
    return {
        "value": None,
        "model": "Insufficient evidence",
        "detail": reason,
        "peers": n,
        "comps": [],
    }


class CalendarModel:
    """Load the local research archive and optionally its verified credit IDs."""

    def __init__(self, history: Path, atlas: Path | None = None, *, as_of: date = date(2027, 1, 1)):
        self.as_of = as_of
        self.rows = [m for m in _archive(history, atlas) if m["maturity"] < as_of]
        self.fits: dict[tuple[bool, bool, bool], _Fit] = {}

    def predict(self, film: Movie) -> Movie:
        if film.get("scope") == "streaming-review":
            return _missing("Theatrical release is unconfirmed.")
        country = film.get("country")
        if country == "GB":
            country = "UK"
        if not country:
            return _missing("Production country is unconfirmed.")
        if any(m["id"] == film.get("id") for m in self.rows):
            raise ValueError("Movie already in training history")
        if film.get("date") and date.fromisoformat(film["date"]) < self.as_of:
            raise ValueError("Opening precedes the forecast date")
        genres = _genres(film)
        budget = film.get("budget")
        if budget is not None and (type(budget) is not int or budget <= 0):
            raise ValueError("Expected a verified positive USD budget")
        sid = film.get("franchise")
        series = [m for m in self.rows if sid and m["franchise"] == sid]
        prior = series[-1] if series and film.get("previous") == series[-1]["id"] else None
        if film.get("comparable") is not None:
            prior = _reviewed_prior(film["comparable"], self.as_of)
        # Direct series performed better without conditioning on a new budget.
        if prior:
            budget = None
        kind = "sequel" if prior else film.get("kind")
        movie = film | {"country": country, "kind": kind}
        count = sum(
            m["country"] == country
            and (not budget or bool(m["budget"]))
            and (not genres or bool(m["genres"]))
            for m in self.rows
        )
        if count < _MIN_PEERS:
            return _missing(
                "Fewer than five comparable releases from this production country.", count
            )
        key = bool(genres), bool(budget), any(film.get(k) for k in _CREDITS)
        if key not in self.fits:
            self.fits[key] = _Fit.train(self.rows, *key)
        fit = self.fits[key]
        same = [i for i, m in enumerate(fit.movies) if m["country"] == country]
        features = _features(movie, *key)
        matching = [
            k for k in features if k.startswith(tuple(_CREDITS)) and k in fit.vectorizer.vocabulary_
        ]
        if not (genres or matching or budget or prior):
            return _missing("No matched credits, usable genre, budget or reviewed series history.")
        # Unknown credits are not evidence of a first-time cast or studio.
        if key[2] and not matching:
            return self.predict({k: v for k, v in film.items() if k not in _CREDITS})
        x = fit.vectorizer.transform([features])
        score = float(fit.ridge.predict(x)[0])
        similarity = (fit.matrix @ x.T).toarray().ravel()
        if budget:
            similarity -= (
                fit.matrix[:, fit.vectorizer.vocabulary_["budget"]].toarray().ravel()
                * features["budget"]
            )
            similarity -= np.array([abs(math.log(m["budget"] / budget)) for m in fit.movies])
        peers = sorted(same, key=lambda i: (similarity[i], fit.movies[i]["year"]), reverse=True)
        comps = [
            fit.movies[i]
            for i in peers
            if prior is None
            or (fit.movies[i]["title"], fit.movies[i]["year"]) != (prior["title"], prior["year"])
        ]
        if prior:
            # Shrink the verified predecessor one quarter toward the pooled fit.
            score = 0.25 * score + 0.75 * float(to_log_target(float(prior["value"])))
            comps.insert(0, prior)
        label = next((g.title() for g in ("animation", "horror") if g in genres), None)
        route = (
            "Series"
            if prior
            else label or (kind.title() if kind else "International" if country != "US" else "US")
        )
        evidence = ["production country"]
        if genres:
            evidence.append("genre")
        if not prior and kind in ("sequel", "adaptation"):
            evidence.append(kind + " status")
        if matching:
            evidence.append("shared credits")
        if budget:
            evidence.append("reported budget")
        if prior:
            evidence.append("previous gross")
        detail = (
            "Early estimate using "
            + ", ".join(evidence)
            + ("." if budget else ". No budget assumed.")
        )
        return {
            "value": round(from_log_target(score)),
            "model": route + " · " + ("budget" if budget else "peers"),
            "detail": detail,
            "peers": len(same),
            "comps": [_comp(m) for m in comps[:3]],
        }
