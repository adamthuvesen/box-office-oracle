import json
from datetime import UTC, date, datetime, timedelta

import pytest

from scripts.forecast_ledger import SCOPE, append, due, outcome

OPENING = date(2030, 1, 1)
REVIEW = datetime(2030, 6, 30, tzinfo=UTC)
RECORD: dict[str, object] = {
    "qid": "a",
    "first": str(OPENING),
    "gross": 100,
    "closed": True,
    "scope": SCOPE,
    "recorded": REVIEW.isoformat(),
    "sources": ["https://a.example", "https://b.example"],
}


def test_clock_edges():
    deadline = datetime(2029, 12, 4, tzinfo=UTC)
    start = deadline - timedelta(days=3)
    assert due(start - timedelta(microseconds=1), OPENING, 28) == (deadline, "pending")
    assert due(start, OPENING, 28) == (deadline, "open")
    assert due(deadline, OPENING, 28) == (deadline, "missed")
    with pytest.raises(ValueError):
        due(start.replace(tzinfo=None), OPENING, 28)
    with pytest.raises(ValueError):
        due(start, OPENING, 31)


def test_review_does_not_imply_an_outcome(tmp_path):
    assert outcome("a", OPENING, REVIEW - timedelta(seconds=1), None) == (str(REVIEW.date()), None)
    assert outcome("a", OPENING, REVIEW, None) == ("review due", None)
    path = tmp_path / "a.json"
    append(path, RECORD)
    with pytest.raises(FileExistsError):
        append(path, RECORD | {"gross": 200})
    assert outcome("a", OPENING, REVIEW, json.loads(path.read_text())) == ("verified", 100)


@pytest.mark.parametrize(
    "change",
    [
        {"closed": False},
        {"scope": "domestic"},
        {"qid": "b"},
        {"first": "2030-01-02"},
        {"gross": True},
        {"gross": -1},
        {"recorded": "2030-06-29T23:59:59Z"},
        {"recorded": "2030-06-30T00:00:01Z"},
        {"recorded": "2030-06-30T00:00:00"},
        {"sources": ["https://a.example", "https://www.a.example/b"]},
        {"sources": ["https://a.example", "http://b.example"]},
    ],
)
def test_reject_ineligible_result(change):
    with pytest.raises(ValueError):
        outcome("a", OPENING, REVIEW, RECORD | change)
