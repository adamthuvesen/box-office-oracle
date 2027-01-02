"""Calendar lifecycle fixtures. Local only."""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from scripts.release_calendar import Calendar, Listing, Row, refresh, revise, select

NOW = datetime(2027, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
FILM = Listing(
    id="Q1",
    title="Example",
    date=date(2027, 1, 6),
    market="US",
    source="https://example.org/release",
    genres=["action"],
)


def price(_: Row) -> Row:
    return {"value": 100, "model": "Fixture", "detail": "Historical peers", "peers": 8, "comps": []}


def unexpected(_: Row) -> Row:
    raise AssertionError("Should not issue")


def test_protects_featured_and_reconciles_reviews() -> None:
    assert not select([FILM], {"Q1": "Renamed"}, [])
    assert not select([FILM], {"Q2": "Éxample (film)"}, [])
    assert not select([], {}, [FILM])
    other = FILM.model_copy(update={"standalone": True})
    assert select([], {}, [other]) == {"Q1": other}
    moved = FILM.model_copy(update={"date": date(2027, 1, 7)})
    conflict = select([moved], {}, [FILM])
    assert conflict["Q1"].scope == "conflict"
    assert conflict["Q1"].date == moved.date
    issue = revise(conflict, None, NOW, unexpected, {"Q1": moved.date})
    assert issue.films[0].status == "review"


def test_reissue_only_on_change_and_stop_before_opening() -> None:
    rows = {"Q1": FILM}
    first = revise(rows, None, NOW, price, {})
    again = revise(rows, first, NOW + DAY, price, {})
    assert first.films == again.films
    assert len(again.films[0].history) == 1
    revised = revise(rows, again, NOW + 2 * DAY, lambda film: price(film) | {"value": 130}, {})
    assert [i.value for i in revised.films[0].history] == [100, 130]
    released = revise(rows, revised, NOW + 5 * DAY, unexpected, {})
    assert released.films[0].status == "released"
    assert released.films[0].value == 130
    assert revise(rows, None, NOW + 5 * DAY, unexpected, {}).films[0].value is None
    with pytest.raises(ValueError, match="backdate"):
        revise(rows, first, NOW, unexpected, {})


def test_missing_changed_and_streaming_hold_until_reviewed() -> None:
    first = revise({"Q1": FILM}, None, NOW, price, {})
    missing = revise({}, first, NOW + DAY, unexpected, {})
    assert missing.films[0].value is None
    assert missing.films[0].history == first.films[0].history
    moved = FILM.model_copy(update={"date": date(2027, 3, 7)})
    rows = {"Q1": moved}
    hold = revise(rows, missing, NOW + 2 * DAY, unexpected, {})
    assert hold.films[0].status == "review"
    approved = revise(rows, hold, NOW + 3 * DAY, price, {"Q1": moved.date})
    assert approved.films[0].previousDate == FILM.date
    assert approved.films[0].value == 100
    stream = moved.model_copy(update={"scope": "streaming-review"})
    original = revise({"Q1": stream}, None, NOW, unexpected, {})
    assert original.films[0].status == "review"
    assert revise({"Q1": stream}, original, NOW + DAY, unexpected, {}).films == original.films


def test_offline_replay_and_refuse_unreviewed_amounts(tmp_path: Path) -> None:
    root = tmp_path / "local"
    journal = root / "journal"
    journal.mkdir(parents=True)
    first = revise({"Q1": FILM}, None, NOW, price, {})
    (journal / "1.json").write_text(json.dumps({"calendar": first.model_dump(mode="json")}))
    target = tmp_path / "calendar.json"
    refresh(root, target, tmp_path, tmp_path, None)
    assert Calendar.model_validate_json(target.read_text()) == first
    (tmp_path / "start.json").write_text('{"forecasts":[]}')
    source = tmp_path / "discovery.json"
    source.write_text('[{"budget":42}]')
    with pytest.raises(ValueError, match="require review"):
        refresh(root, target, tmp_path, tmp_path, None, source=source)
    assert Calendar.model_validate_json(target.read_text()) == first
    assert len(list(journal.glob("*.json"))) == 1
