import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from math import log1p

import pytest

from scripts.forecast_checkpoints import adjustment, candidate, continuity, issue
from scripts.track_releases import page_url


def test_verified_and_pending():
    old = {"prior_id": "a", "release": "2021-01-01", "worldwide_usd": "300"}
    new = {"prior_id": "b", "release": "2022-01-01", "worldwide_usd": ""}
    opening = date(2022, 1, 1)
    now = opening + timedelta(days=180)
    assert continuity([new, old], "b", opening, now, related=False) == ("a", "missing")
    assert continuity([new, old], "b", opening, now, related=True) == ("a", "related")
    new["worldwide_usd"] = "400"
    assert continuity([old, new], "b", opening, now - timedelta(days=1), related=False) == (
        "a",
        "maturing",
    )
    assert continuity([new, old], "b", opening, now, related=False) == ("b", "matched")
    with pytest.raises(ValueError):
        continuity([old, new], "a", date(2021, 1, 1), now, related=False)
    with pytest.raises(ValueError):
        continuity([old, old], "a", opening, now, related=False)


def test_control_and_bounds():
    peers = [(100.0, log1p(30))] * 15
    assert adjustment(100, log1p(30), peers) == 0
    assert adjustment(100, log1p(30), peers[:-1]) is None
    assert adjustment(100, log1p(1e9), peers) == 0.25
    assert adjustment(100, log1p(1), peers) == -0.25
    with pytest.raises(ValueError):
        candidate(100, 0.3)


def test_no_backdating_or_spike(tmp_path):
    deadline = datetime(2023, 1, 10, tzinfo=UTC)
    end = deadline.date() - timedelta(days=4)
    url = page_url("Test", end)
    path = tmp_path / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    counts = {
        (end - timedelta(days=i)).strftime("%Y%m%d"): 25 if 0 < i < 21 else 1000000
        for i in range(42)
    }

    def write():
        path.write_text(
            json.dumps({"url": url, "when": "2023-01-08T00:00:00Z", "sha": "abc", "counts": counts})
        )

    def read(now):
        return issue(
            tmp_path,
            "Test",
            deadline.date() + timedelta(days=56),
            56,
            now,
            100000000,
            [(1e8, log1p(25))] * 15,
        )

    stamp = deadline - timedelta(hours=1)
    assert read(stamp) is None
    write()
    assert read(deadline) is None
    assert read(deadline + timedelta(seconds=1)) is None
    assert read(deadline - timedelta(days=4)) is None
    result = read(stamp)
    assert result and result["value"] == 100000000 and result["median"] == 25
    counts.pop(end.strftime("%Y%m%d"))
    write()
    assert read(stamp) is None
