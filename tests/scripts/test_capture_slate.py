import json
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pytest

from scripts import capture_slate as slate
from tests.forecast_fixture import snapshot

NOW = datetime(2027, 1, 1, 17, tzinfo=UTC)


def feed(root, monkeypatch, *, days=3, basis="series"):
    dates = Mock()
    dates.now.return_value = NOW
    monkeypatch.setattr(slate, "datetime", dates)
    monkeypatch.setattr(slate, "sleep", lambda _: None)
    opening = NOW.date() + timedelta(days=days)
    snapshot(root / "ledger", opening, basis=basis)
    directory = root / "feeds" / str(NOW.date())

    def write(name, data):
        path = directory / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(data)

    write(
        "watch.csv",
        "wiki,title,article,opening,reference,reference_id,prior_opening,relationship\n"
        f"Q1,Test film,Test film,{opening},Earlier film,Q2,2025-01-04,series\n",
    )
    write("rollout/plans.csv", f"wiki,date,market\nQ1,{opening},US\n")
    source = "Q1,2026-12-31T12:00Z,https://example.org"
    write(
        "tickets/summary.csv",
        f"wiki,asof,source,shows,cinemas,presold,capacity,status\n{source},,,,,unavailable\n",
    )
    write("attention/summary.csv", f"wiki,asof,source\n{source}\n")
    write("rollout/summary.csv", f"wiki,asof,source,confirmed,territories\n{source},1,1\n")
    return directory


def receipt(article, end):
    return {
        "url": slate.page_url(article, end),
        "when": NOW.isoformat(),
        "sha": "a" * 64,
        "counts": {
            (end - timedelta(days=i)).strftime("%Y%m%d"): 80 if article == "Test film" else 40
            for i in range(42)
        },
    }


def test_only_future_checkpoints_preserve_baseline_and_matched_window(tmp_path, monkeypatch):
    directory = feed(tmp_path, monkeypatch)
    ledger = tmp_path / "ledger"
    fetch = Mock(side_effect=receipt)
    monkeypatch.setattr(slate, "fetch", fetch)
    assert slate.capture(tmp_path, ledger, collect=False) is None
    fetch.assert_not_called()
    path = slate.capture(tmp_path, ledger, collect=True)
    assert path
    original = path.read_bytes()
    row = json.loads(original)["rows"][0]
    assert row["baseline_usd"] == 100
    assert row["checkpoints"] == {"2": "2027-01-02"}
    assert row["next_lead"] == 2
    assert row["franchise"]["ratio"] == 2
    assert row["franchise"]["current"]["through"] == "2026-12-28"
    assert row["franchise"]["previous"]["through"] == "2024-12-28"
    assert row["sell_through_by_source"] == {"tickets": None}
    assert row["attention"]["asof"] == "2026-12-31T12:00Z"
    with pytest.raises(FileExistsError):
        slate.capture(tmp_path, ledger, collect=True)
    watch = directory / "watch.csv"
    watch.write_text(watch.read_text().replace("Earlier film", "Another film"))
    with pytest.raises(ValueError, match="matching history"):
        slate.capture(tmp_path, ledger, collect=True)
    assert path.read_bytes() == original and fetch.call_count == 2


@pytest.mark.parametrize(
    ("basis", "response"), [("proxy", receipt), ("series", None), ("series", OSError())]
)
def test_proxy_and_missing_evidence_cannot_move_a_forecast(tmp_path, monkeypatch, basis, response):
    feed(tmp_path, monkeypatch, basis=basis)
    monkeypatch.setattr(slate, "fetch", Mock(side_effect=response, return_value=None))
    path = slate.capture(tmp_path, tmp_path / "ledger", collect=True)
    assert path
    row = json.loads(path.read_bytes())["rows"][0]
    assert row["franchise"]["ratio"] is None
    assert row["baseline_usd"] == 100


def test_cutoff_day_cannot_be_backfilled(tmp_path, monkeypatch):
    feed(tmp_path, monkeypatch, days=2)
    fetch = Mock(side_effect=AssertionError)
    monkeypatch.setattr(slate, "fetch", fetch)
    assert slate.capture(tmp_path, tmp_path / "ledger", collect=True) is None
    assert not (tmp_path / "snapshots").exists()
    with pytest.raises(ValueError, match="lag"):
        slate.collect_window(tmp_path, "Test film", NOW.date() - timedelta(days=3), NOW.date())
    fetch.assert_not_called()


def test_source_and_calendar_drift_block_capture(tmp_path, monkeypatch):
    folder = feed(tmp_path, monkeypatch)
    fetch = Mock(side_effect=AssertionError)
    monkeypatch.setattr(slate, "fetch", fetch)
    plans = folder / "rollout/plans.csv"
    plans.write_text(plans.read_text().replace("2027-01-04", "2027-01-03"))
    with pytest.raises(ValueError, match="Earlier market"):
        slate.capture(tmp_path, tmp_path / "ledger", collect=True)
    watch = folder / "watch.csv"
    watch.write_text(watch.read_text().replace("2027-01-04", "2027-01-03"))
    with pytest.raises(ValueError, match="calendar"):
        slate.capture(tmp_path, tmp_path / "ledger", collect=True)
    fetch.assert_not_called()
    assert not (tmp_path / "identity.json").exists()


def test_future_launch_clock_blocks_network(tmp_path, monkeypatch):
    folder = feed(tmp_path, monkeypatch)
    fetch = Mock(side_effect=AssertionError)
    monkeypatch.setattr(slate, "fetch", fetch)
    path = folder / "attention/summary.csv"
    path.write_text(
        "wiki,asof,source,views_published,views_pub_time_utc\n"
        "Q1,2027-01-01,https://example.org,2027-01-01,17:01\n"
    )
    with pytest.raises(ValueError, match="Future observation"):
        slate.capture(tmp_path, tmp_path / "ledger", collect=True)
    fetch.assert_not_called()


def test_clock_crossing_cutoff_cannot_be_recorded(tmp_path, monkeypatch):
    feed(tmp_path, monkeypatch)
    monkeypatch.setattr(slate, "fetch", receipt)
    dates = Mock()
    dates.now.side_effect = [NOW, NOW, NOW, NOW + timedelta(hours=7)]
    monkeypatch.setattr(slate, "datetime", dates)
    with pytest.raises(ValueError, match="crossed"):
        slate.capture(tmp_path, tmp_path / "ledger", collect=True)
    assert not (tmp_path / "snapshots").exists()


@pytest.mark.parametrize("offset", [-24, 1])
def test_wrong_day_or_future_receipt_is_not_cached(tmp_path, monkeypatch, offset):
    folder = feed(tmp_path, monkeypatch)
    wrong = (NOW + timedelta(hours=offset)).isoformat()
    monkeypatch.setattr(slate, "fetch", lambda a, b: receipt(a, b) | {"when": wrong})
    with pytest.raises(ValueError, match="daily receipt"):
        slate.capture(tmp_path, tmp_path / "ledger", collect=True)
    assert not list((folder / "franchise/cache").iterdir())
    assert not (tmp_path / "snapshots").exists()


def test_truncated_receipt_cannot_claim_complete_coverage(tmp_path, monkeypatch):
    folder = feed(tmp_path, monkeypatch)
    monkeypatch.setattr(slate, "fetch", lambda a, b: receipt(a, b) | {"counts": {}})
    with pytest.raises(ValueError, match="Incomplete daily receipt"):
        slate.capture(tmp_path, tmp_path / "ledger", collect=True)
    assert not list((folder / "franchise/cache").iterdir())
    assert not (tmp_path / "snapshots").exists()


def test_self_reference_is_rejected_before_pinning(tmp_path, monkeypatch):
    folder = feed(tmp_path, monkeypatch)
    watch = folder / "watch.csv"
    watch.write_text(watch.read_text().replace("Q2", "Q1"))
    with pytest.raises(ValueError, match="distinct"):
        slate.capture(tmp_path, tmp_path / "ledger", collect=True)
    assert not (tmp_path / "identity.json").exists()
