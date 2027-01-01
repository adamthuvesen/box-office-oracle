import hashlib
import json
from datetime import UTC, date, datetime, timedelta

import pytest

from scripts import track_releases as tr

NOW = datetime(2023, 1, 1, 15, tzinfo=UTC)


def test_fraction():
    assert tr.fraction({"n": "0", "d": "10"}, "n", "d") == 0
    assert tr.fraction({"n": "", "d": "10"}, "n", "d") is None
    assert tr.fraction({"n": "0", "d": "0"}, "n", "d") is None
    for v in ("11", "1.5", "-1"):
        with pytest.raises(ValueError):
            tr.fraction({"n": v, "d": "10"}, "n", "d")


def test_same_lead(tmp_path):
    film = {
        "wiki": "Q2",
        "reference_id": "Q1",
        "opening": "2023-02-01",
        "prior_opening": "2022-01-11",
        "article": "A / B",
        "reference": "B",
    }

    def write(title, end, v, n=42):
        day = date.fromisoformat(end)
        url = tr.page_url(title, day)
        path = tmp_path / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        counts = {(day - timedelta(days=i)).strftime("%Y%m%d"): v for i in range(n)}
        path.write_text(json.dumps({"url": url, "counts": counts, "when": NOW.isoformat()}))

    write("A / B", "2022-12-28", 18)
    write("B", "2021-12-07", 6, 41)
    assert tr.compare(tmp_path, film, NOW)["ratio"] is None
    write("B", "2021-12-07", 6)
    assert tr.compare(tmp_path, film, NOW)["ratio"] == 3
    write("B", "2021-12-07", 0)
    assert tr.compare(tmp_path, film, NOW)["ratio"] is None
    with pytest.raises(ValueError):
        tr.compare(tmp_path, film, NOW - timedelta(hours=1))
    write("B", "2021-12-07", 1, 43)
    with pytest.raises(ValueError):
        tr.compare(tmp_path, film, NOW)


def test_sources(tmp_path):
    def save(name, data):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(data)

    save(
        "watch.csv",
        "wiki,article,reference,reference_id,opening,prior_opening\nQ2,A,B,Q1,2023-02-01,2021-02-01\n",
    )
    save("rollout/plans.csv", "wiki,market,date\nQ2,AU,2023-02-01\nQ2,INTL,2023-02-01\n")
    save(
        "rollout/summary.csv",
        "wiki,asof,source,territories,confirmed\nQ2,2022-12-31,https://example.org,2,1\n",
    )

    def ticket(name, n, d):
        save(
            name,
            f"wiki,asof,source,presold,capacity,shows,cinemas,status\nQ2,2022-12-31T12:00Z,https://example.org,{n},{d},4,2,verified_subset\n",
        )

    ticket("tickets/summary.csv", "", "100")
    ticket("tickets/imported.csv", "20", "")
    head = "wiki,asof,source,yt_asof\n"
    row = "Q2,2022-12-30,https://example.org,2022-12-31T10:00Z\n"
    save("attention/summary.csv", head + row)
    (result,) = tr.build(tmp_path, NOW)
    assert result["sell_through_by_source"] == {"tickets": None, "imported": None}
    assert result["checkpoints"] == {
        "28": "2023-01-04",
        "14": "2023-01-18",
        "7": "2023-01-25",
        "3": "2023-01-29",
        "1": "2023-01-31",
    }
    assert tr.build(tmp_path, NOW + timedelta(days=31)) == []
    for bad in (row * 2, row.replace("Q2", "Q4"), row.replace("2022-12-31", "2023-01-02")):
        save("attention/summary.csv", head + bad)
        with pytest.raises(ValueError):
            tr.build(tmp_path, NOW)
    save("attention/summary.csv", head + row)
    save("rollout/plans.csv", "wiki,market,date\nQ2,AU,2023-01-31\n")
    with pytest.raises(ValueError, match="Earlier market"):
        tr.build(tmp_path, NOW)
