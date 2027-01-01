"""Synthetic chart, timing, fallback and annual replay checks."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.research_metrics import paired
from box_office.ml.search_interest import Interest, changes, read_chart, replay
from scripts.search_replay import earlier_fit


def test_chart_is_complete_and_matches_the_declared_term_and_window(tmp_path: Path) -> None:
    end = date(2019, 5, 1)
    path = tmp_path / "chart.csv"
    header = "Category: All categories\n\nDay,Example: (Worldwide),movie trailers: (Worldwide)\n"
    body = "".join(
        f"{end - timedelta(days=41 - i)},{'<1' if i < 28 else 100},3\n" for i in range(42)
    )
    path.write_text(header + body, encoding="utf-8-sig")
    record = read_chart(path, ["Example"], end)
    assert record["Example"] == Interest(0.5, 100, 0.5, 28)
    assert record["movie trailers"].growth == 0
    with pytest.raises(ValueError, match="query order"):
        read_chart(path, ["Other"], end)
    with pytest.raises(ValueError, match="shifted"):
        read_chart(path, ["Example"], end + timedelta(days=1))
    for bad in [body.replace("<1", "101"), body[:-4], body.split("\n", 1)[1]]:
        path.write_text(header + bad)
        with pytest.raises(ValueError):
            read_chart(path, ["Example"], end)


def test_paired_search_requires_volume_and_direction() -> None:
    up = Interest(2, 100, 2, 0)
    down = Interest(100, 2, 2, 0)
    assert changes(up, down) == {"web": 0.12, "youtube": -0.12, "both": 0, "agree": None}
    assert changes(up, up)["agree"] == 0.12
    assert changes(up, Interest(1.5, 5, 2, 0))["both"] is None
    assert changes(up, Interest(10, 0, 2, 0))["youtube"] is None


def sample() -> pd.DataFrame:
    years = [2017] * 8 + [2019, 2019]
    return pd.DataFrame(
        {
            "qid": range(10),
            "brand": list("aabbccddee"),
            "year": years,
            "release": [f"{y}-05-15" for y in years],
            "mature": [f"{y}-05-15" for y in years],
            "window_end": [f"{y}-04-13" for y in years[:-1]] + [None],
            "gross_usd": 200.0,
            "candidate": 100.0,
            **{k: [0.1] * 9 + [np.nan] for k in ("web", "youtube", "both", "agree")},
        }
    )


def test_abstention_is_exact_and_replay_ignores_outcomes() -> None:
    rows = sample()
    scored = replay(rows, "candidate")
    assert scored.both_usd.iloc[-1] == 100
    assert scored.both_usd.iloc[0] > 100
    assert paired(scored, "candidate", "both_usd")["wins"] == 9
    assert replay(rows.drop(columns=["gross_usd"]), "candidate").both_usd.equals(scored.both_usd)
    for end in (None, "2017-04-14", "2017-01-01"):
        rows.loc[0, "window_end"] = end
        with pytest.raises(ValueError):
            replay(rows, "candidate")
    rows.loc[0, "release"] = "2024-01-01"
    with pytest.raises(ConfirmationSetTouched):
        replay(rows, "candidate")


def test_fit_uses_only_mature_earlier_releases() -> None:
    rows = sample()
    keys = ["web", "youtube"]
    p = earlier_fit(rows, keys)
    assert (p.iloc[:8] == 100).all() and p.iloc[8] > 100 and p.iloc[9] == 100
    rows.loc[8, "gross_usd"] = 1
    assert p.equals(earlier_fit(rows, keys))
    rows.loc[0, "mature"] = "2019-01-01"
    assert (earlier_fit(rows, keys) == 100).all()
    rows.loc[8, "year"] = 2024
    with pytest.raises(ConfirmationSetTouched):
        earlier_fit(rows, keys)
