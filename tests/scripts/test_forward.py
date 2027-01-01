import csv
from datetime import UTC, date, datetime, timedelta
from unittest.mock import Mock

import pytest

from box_office.ingestion import wikimedia_pageviews
from scripts.forward import run
from tests.forecast_fixture import snapshot


def response(end: date, days: int = 42):
    items = [
        {
            "timestamp": (end - timedelta(days=i)).strftime("%Y%m%d00"),
            "article": "Test_film",
            "agent": "user",
            "access": "all-access",
            "granularity": "daily",
            "views": 80,
        }
        for i in range(days)
    ]
    result = Mock(status_code=200, content=b"synthetic")
    result.json.return_value = {"items": items}
    return result


def test_replay_preserves_issue_and_rejects_changed_receipt(tmp_path, monkeypatch):
    today = datetime.now(UTC).date()
    snapshot(tmp_path, today + timedelta(days=58))
    fetch = Mock(return_value=response(today - timedelta(days=2)))
    monkeypatch.setattr(wikimedia_pageviews.requests, "get", fetch)
    run(tmp_path)
    fetch.assert_not_called()
    run(tmp_path, capture="Q1")
    issue = tmp_path / "Q1-56.json"
    original = issue.read_bytes()
    run(tmp_path, capture="Q1")
    assert issue.read_bytes() == original
    fetch.assert_called_once()
    receipt = next((tmp_path / "cache").glob("*.json"))
    receipt.write_bytes(receipt.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Changed issue"):
        run(tmp_path)


def test_late_capture_cannot_backfill_or_change_base(tmp_path, monkeypatch):
    snapshot(tmp_path, date(2010, 1, 1))
    fetch = Mock(side_effect=AssertionError)
    monkeypatch.setattr(wikimedia_pageviews.requests, "get", fetch)
    run(tmp_path, capture="Q1")
    fetch.assert_not_called()
    assert not list(tmp_path.glob("Q1-*.json"))
    args = ["Q1", "2010-01-01", "120", "https://a.example", "https://b.example"]
    run(tmp_path, actual=args)
    with (tmp_path / "scores.csv").open() as stream:
        scores = {r["arm"]: r for r in csv.DictReader(stream)}
    assert scores["risk"]["error"] == "25" and scores["risk"]["baseline_error"] == "20"
    with pytest.raises(FileExistsError):
        run(tmp_path, actual=args)


def test_duplicate_and_input_drift_fail_before_output(tmp_path):
    snapshot(tmp_path, date(2010, 1, 1), duplicate=True)
    with pytest.raises(ValueError, match="Duplicate"):
        run(tmp_path)
    (tmp_path / "start.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed inputs"):
        run(tmp_path)
    assert not (tmp_path / "schedule.csv").exists()


def test_partial_or_misidentified_daily_series_never_issues(tmp_path, monkeypatch):
    today = datetime.now(UTC).date()
    snapshot(tmp_path, today + timedelta(days=58))
    partial = response(today - timedelta(days=2), 41)
    monkeypatch.setattr(wikimedia_pageviews.requests, "get", Mock(return_value=partial))
    run(tmp_path, capture="Q1")
    assert not (tmp_path / "cache").exists()
    partial.json.return_value["items"][0]["article"] = "Other"
    with pytest.raises(ValueError, match="Invalid daily"):
        run(tmp_path, capture="Q1")
    assert not (tmp_path / "Q1-56.json").exists()


@pytest.mark.parametrize(
    ("name", "body"), [("actual", "null"), ("actual", "[]"), ("28", "null"), ("28", "{}")]
)
def test_corrupt_evidence_blocks_writes(tmp_path, name, body):
    snapshot(tmp_path, date(2010, 1, 1))
    (tmp_path / f"Q1-{name}.json").write_text(body)
    (tmp_path / "scores.csv").write_text("prior scores")
    args = ["Q1", "2010-01-01", "120", "https://a.example", "https://b.example"]
    with pytest.raises(ValueError):
        run(tmp_path, actual=args if name == "28" else None)
    if name == "28":
        assert not (tmp_path / "Q1-actual.json").exists()
    assert (tmp_path / "scores.csv").read_text() == "prior scores"
    assert not (tmp_path / "schedule.csv").exists()
