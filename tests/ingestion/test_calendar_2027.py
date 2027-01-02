"""Public calendar fixtures, no network."""

import json
from pathlib import Path
from typing import Any

import pytest

from box_office.ingestion import calendar_2027 as calendar

_TABLE = """{| class="wikitable"
! colspan="2"| Opening
! Title
|-
! rowspan="5" |<span aria-label="March">M<br>A<br>R</span>
| rowspan="2" | '''12'''
| ''[[Fixture (film)|Fixture]]'' || Studio
|-
| ''[[Book#Adaptation|Second]]'' || Netflix
|-
| ''Not part of that date''
|-
| '''TBA'''
| ''Undated''
|-
| '''23'''
| ''Untitled film''
|}
"""


def _page(content: str, title: str = "List of American films of 2027") -> dict[str, Any]:
    return {"title": title, "revisions": [{"revid": 42, "slots": {"main": {"content": content}}}]}


def _statement(qid: str, rank: str = "normal") -> dict[str, Any]:
    return {"rank": rank, "mainsnak": {"datavalue": {"value": {"id": qid}}}}


def test_calendar_preserves_day_scope_and_review_status() -> None:
    first, second = calendar._schedule(_page(_TABLE), "US")
    assert first["date"] == second["date"] == "2027-03-12"
    assert first["article"] == "Fixture (film)"
    assert first["source"].endswith("2027?oldid=42")
    assert second["article"] is None
    assert second["scope"] == "streaming-review"
    original = calendar._enrich(second, {}, {})
    moved = calendar._enrich({**second, "date": "2027-09-10"}, {}, {})
    assert original["id"] == moved["id"]
    assert original["genres"] == [] and original["country"] is None


def test_discover_uses_only_film_claims_and_matched_article(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    film = {
        "id": "Q42",
        "lastrevid": 15,
        "sitelinks": {"enwiki": {"title": "Fixture (film)"}},
        "claims": {
            "P31": [_statement("Q18011172")],
            "P155": [_statement("Q4", "deprecated"), _statement("Q7")],
            "P750": [
                {
                    **_statement("Q9"),
                    "qualifiers": {"P17": [{"datavalue": {"value": {"id": "Q17"}}}]},
                }
            ],
            "P136": [_statement("Q2")],
        },
    }
    article = _page(
        """{{Infobox film
| country = India
| distributor = [[Fixture Studios]]
}}
'''''Fixture''''' is an upcoming Indian [[Telugu language|Telugu]]-language action film directed by a filmmaker.""",
        "Fixture (film)",
    )
    article["pageprops"] = {"wikibase_item": "Q42"}
    replies = iter(
        [
            {"query": {"pages": [_page(_TABLE)]}},
            {"entities": {"Q42": film}},
            {"entities": {"Q2": {"labels": {"en": {"value": "thriller film"}}}}},
            {"query": {"pages": [article]}},
        ]
    )
    monkeypatch.setattr(calendar, "_fetch", lambda *a, **k: next(replies))
    result = calendar.discover(tmp_path)
    assert json.loads((tmp_path / "discovered.json").read_text()) == result
    row = next(row for row in result if row["title"] == "Fixture")
    assert row["id"] == "Q42"
    assert row["country"] == "IN"
    assert row["distributor"] == "Fixture Studios" and row["distributorIds"] == []
    assert row["genres"] == ["action", "thriller"]
    assert row["previous"] == "Q7"
    assert row["metadataSource"].endswith("Q42?oldid=15")
    assert row["articleSource"].endswith("oldid=42")


def test_unrecognized_schedule_preserves_last_good_capture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / "discovered.json"
    output.write_text("last good")
    monkeypatch.setattr(
        calendar, "_fetch", lambda *a, **k: {"query": {"pages": [_page("No calendar")]}}
    )
    with pytest.raises(ValueError, match="No US"):
        calendar.discover(tmp_path)
    assert output.read_text() == "last good"


def test_explicit_streaming_release_overrides_studio_and_does_not_infer_country() -> None:
    article = calendar._article(
        _page("""{{Infobox film
| distributor = [[#Distribution|see below]]
| country =
}}
'''''Fixture''''' is a Telugu-language film. It will be released globally on [[Amazon Prime Video]] in 2027.""")
    )
    row = calendar._schedule(_page(_TABLE), "US")[0]
    film = {"id": "Q42", "lastrevid": 15, "articleFacts": article}
    result = calendar._enrich(row, {"Fixture (film)": film}, {})
    assert result["scope"] == "streaming-review"
    assert result["distributor"] is None
    assert result["country"] is None


def test_a_book_link_cannot_supply_film_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    book = {
        "id": "Q42",
        "sitelinks": {"enwiki": {"title": "Fixture (film)"}},
        "claims": {"P31": [_statement("Q571")], "P495": [_statement("Q30")]},
    }
    replies = iter([{"query": {"pages": [_page(_TABLE)]}}, {"entities": {"Q42": book}}])
    monkeypatch.setattr(calendar, "_fetch", lambda *a, **k: next(replies))
    result = calendar.discover(tmp_path)
    row = next(row for row in result if row["title"] == "Fixture")
    assert row["id"].startswith("list-")
    assert row["article"] is None and row["country"] is None


def test_public_identity_retains_only_exact_dates_and_public_links(monkeypatch):
    def stamp(day, precision):
        return {
            "rank": "normal",
            "mainsnak": {
                "datavalue": {"value": {"time": "+" + day + "T00:00:00Z", "precision": precision}}
            },
        }

    film = {
        "id": "Q42",
        "type": "item",
        "lastrevid": 101,
        "sitelinks": {"enwiki": {"title": "Example"}, "dewiki": {"title": "Beispiel"}},
        "claims": {
            "P31": [_statement("Q11424")],
            "P577": [
                stamp("2027-02-10", 11),
                stamp("2027-02-01", 10),
                stamp("2025-01-01", 11) | {"rank": "deprecated"},
            ],
        },
    }
    monkeypatch.setattr(calendar, "_fetch", lambda *a, **k: {"entities": {"Q42": film}})
    assert calendar.release_facts(["Q42"]) == {
        "Q42": {"articles": {"en": "Example"}, "revision": 101, "dates": ["2027-02-10"]}
    }
    with pytest.raises(ValueError, match="Incomplete"):
        calendar.release_facts(["Q42", "Q2"])
    film["redirect"] = True
    with pytest.raises(ValueError, match="identity"):
        calendar.release_facts(["Q42"])
