"""Small synthetic archive. No network, private research or TMDB input."""

import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.calendar_model import _COUNTRIES, CalendarModel
from box_office.ml.early import GENRES


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    history = tmp_path / "docs/internal"
    for folder in ("early", "franchise", "strength"):
        (history / folder).mkdir(parents=True)
    (tmp_path / "web/data").mkdir(parents=True)
    atlas = tmp_path / "atlas"
    atlas.mkdir()
    data = []
    for i in range(10):
        data.append(
            dict(
                qid=f"Q{i}",
                year=2000 + i,
                gross_usd=(i + 1) * 10000000,
                missing=0,
                logb=i / 10,
                adapt=i % 2,
                country_us=1,
                new_imdb_animation=0,
                **{g: int(g == "horror" or (g == "comedy" and i % 2)) for g in GENRES},
                **{"new_country_" + c.lower(): 0 for c in _COUNTRIES},
            )
        )
    rows = pd.DataFrame(data)
    rows.loc[7, "known_on"] = "2009-01-01"
    rows.to_csv(history / "early/history.csv", index=False)
    rows[["qid"]].assign(first_date=rows.year.astype(str) + "-01-01", lineage_id="Q0").to_csv(
        history / "franchise/lineage.csv", index=False
    )
    rows[["qid"]].assign(series="Example").to_csv(history / "strength/catalog.csv", index=False)
    movies = [[m.qid, f"Movie {m.qid}", m.year, m.gross_usd] for m in rows.itertuples()]
    (tmp_path / "web/data/worldwide.json").write_text(json.dumps({"films": movies}))
    source = atlas / "world-sample.csv"
    rows[["qid"]].assign(actor_ids="Q100", director_ids="Q101", studio_ids="").to_csv(
        source, index=False
    )
    (atlas / "SHA256SUMS").write_text(
        f"{hashlib.sha256(source.read_bytes()).hexdigest()}  world-sample.csv\n"
    )
    return history


def test_sparse_country_and_credits(archive):
    atlas = archive.parents[1] / "atlas"
    model = CalendarModel(archive, atlas)
    film = {"market": "US", "country": "US", "genres": []}
    assert model.predict(film)["value"] is None
    assert model.predict(film | {"country": None, "genres": ["horror"]})["value"] is None
    assert model.predict(film | {"country": "IN", "genres": ["horror"]})["value"] is None
    assert model.predict(film | {"actorIds": ["Q999"]})["value"] is None
    assert model.predict(film | {"actorIds": ["Q100"]})["value"] > 0
    assert (
        model.predict(film | {"actorIds": ["Q100"], "scope": "streaming-review"})["value"] is None
    )
    (atlas / "world-sample.csv").write_text("")
    with pytest.raises(ValueError, match="Unverified"):
        CalendarModel(archive, atlas)


def test_budget_does_not_change_default_and_postrelease_fields_are_ignored(archive):
    model = CalendarModel(archive)
    film = {"country": "US", "genres": ["Horror"], "kind": "original"}
    first = model.predict(film)
    assert first["model"] == "Horror · peers"
    assert first["value"] > 0
    assert model.predict(film | {"budget": 45000000})["model"] == "Horror · budget"
    assert model.predict(film | {"runtime": 150, "value": 10, "gross_usd": 20}) == first
    with pytest.raises(ValueError, match="budget"):
        model.predict(film | {"budget": -100})
    with pytest.raises(ValueError, match="already"):
        model.predict(film | {"id": "Q0"})


def test_series_needs_exact_latest_predecessor_and_strictly_mature_history(archive):
    model = CalendarModel(archive, as_of=date(2009, 1, 1))
    film = {"country": "US", "genres": ["animation"], "franchise": "Example"}
    assert model.predict(film)["model"] == "Animation · peers"
    assert model.predict(film | {"previous": "Q7"})["model"] == "Animation · peers"
    result = model.predict(film | {"previous": "Q6"})
    assert result["model"] == "Series · peers"
    assert model.predict(film | {"previous": "Q6", "budget": 150000000}) == result
    assert result["peers"] == 7
    assert result["comps"][0] == {"title": "Movie Q6", "year": 2006, "value": 70000000}
    assert all(c["year"] <= 2006 for c in result["comps"])
    with pytest.raises(ValueError, match="Opening"):
        model.predict(film | {"date": "2008-05-01"})


def test_reject_confirmation_training(archive):
    for path, col, value in [
        ("early/history.csv", "year", 2024),
        ("franchise/lineage.csv", "first_date", "2024-01-01"),
    ]:
        rows = pd.read_csv(archive / path)
        rows.loc[0, col] = value
        rows.to_csv(archive / path, index=False)
    with pytest.raises(ConfirmationSetTouched):
        CalendarModel(archive)


def test_reviewed_direct_prior_is_never_fitted_or_exposed_before_maturity(archive):
    model = CalendarModel(archive, as_of=date(2027, 1, 1))
    film = {"country": "US", "genres": []}
    prior = {"year": 2026, "title": "Previous installment", "value": 200000000}
    assert model.predict(film | {"comparable": prior})["value"] is None
    verified = prior | {"opening": "2026-05-01", "known_on": "2026-12-31", "source": "private"}
    result = model.predict(film | {"comparable": verified})
    assert result["model"] == "Series · peers"
    assert result["comps"][0] == prior
    assert result["peers"] == 10
    assert (
        model.predict(film | {"comparable": verified | {"known_on": "2027-01-01"}})["value"] is None
    )
    assert model.predict(film)["value"] is None
    with pytest.raises(ValueError, match="predecessor"):
        model.predict(film | {"comparable": verified | {"value": 0}})
    with pytest.raises(ValueError, match="opening"):
        model.predict(film | {"comparable": verified | {"year": 2024}})
