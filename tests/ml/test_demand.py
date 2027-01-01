"""Synthetic four-week audience histories and failure boundaries."""

import numpy as np
import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.demand import DAYS, GENRES, adjust, audience_index, forecast, replay
from scripts.demand_forecast import compare


def panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    films = pd.DataFrame(
        {
            "qid": [str(i) for i in range(16)],
            "release": ["2017-04-01"] * 15 + ["2019-04-01"],
            "screened": True,
            "promo": 100.0,
            "eng": 1,
            "follow": 1,
            **dict.fromkeys(GENRES, 0),
        }
    )
    films["mature"] = films.release
    start = pd.to_datetime(films.release) - pd.Timedelta("84D")
    windows = pd.DataFrame(
        {
            "qid": films.qid,
            "language": "en",
            "identified": start,
            "start": start,
            **dict.fromkeys(DAYS, [10] * 15 + [100]),
        }
    )
    return films, windows


def test_cold_start_and_limited_shift():
    f, w = panel()
    z = forecast(f, w)
    assert z.demand.isna().sum() == 15
    assert z.forecast_usd.iloc[:15].eq(100).all()
    assert z.demand.iloc[-1] == 100
    assert z.momentum.iloc[-1] == 50
    assert z.forecast_usd.iloc[-1] == pytest.approx(128.686567)
    assert forecast(f, w.iloc[:0]).forecast_usd.eq(100).all()


def test_neutral_transient_and_edition_balance():
    f, w = panel()
    flat = w.copy()
    flat.loc[15, DAYS] = 10
    flat.loc[15, "day32"] = 1e7
    z = forecast(f, flat)
    assert z.demand.iloc[-1] == 50 and z.forecast_usd.iloc[-1] == 100
    other = w.assign(language="fr")
    other.loc[15, DAYS] = 0
    z = forecast(f, pd.concat([w, other], ignore_index=True))
    assert z.rated.iloc[-1] == 2 and z.demand.iloc[-1] == 50


def test_strict_embargo_and_no_use_of_future_labels():
    f, w = panel()
    f.loc[0, "mature"] = "2018-06-07"
    assert audience_index(f, w).demand.isna().all()
    f.loc[0, "mature"] = "2018-06-06"
    expected = audience_index(f, w)
    assert expected.demand.iloc[-1] == 100
    pd.testing.assert_frame_equal(expected, audience_index(f.assign(gross_usd=1), w))
    f.loc[15, "release"] = "2024-01-01"
    with pytest.raises(ConfirmationSetTouched):
        forecast(f, w)


def test_forward_excludes_other_forward_peers_and_labels():
    f, w = panel()
    forward = f.iloc[[-1]].drop(columns="mature").assign(release="2027-04-01")
    later = forward.assign(qid="16", release="2028-04-01")
    future = pd.concat([forward, later])
    w.loc[15, "start"] = pd.Timestamp("2027-01-07")
    laterw = w.iloc[[-1]].assign(qid="16", start=pd.Timestamp("2028-01-08"))
    z = forecast(f.iloc[:-1], pd.concat([w, laterw]), future=future)
    assert z.demand.tolist() == [100, 100]
    with pytest.raises(ValueError, match="unlabelled"):
        forecast(f.iloc[:-1], w, future=forward.assign(gross_usd=150))


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf, 1.5])
def test_bad_windows(bad):
    f, w = panel()
    with pytest.raises(ValueError):
        forecast(f, w.assign(day84=bad))


def test_guard_and_identity():
    f, w = panel()
    for bad in [
        w.assign(language="de"),
        w.assign(identified="2019-03-04"),
        w.assign(start="2019-01-08"),
        pd.concat([w, w]),
        w.assign(day31=1),
    ]:
        with pytest.raises(ValueError):
            forecast(f, bad)
    with pytest.raises(ValueError, match="Unscreened"):
        forecast(f.assign(screened=False), w)
    with pytest.raises(ValueError):
        adjust(f.promo, pd.Series([50]))
    with pytest.raises(ValueError):
        adjust(f.promo, f.promo + 1)


def test_franchise_replay_and_reference_guard():
    f, w = panel()
    f = f.assign(year=pd.to_datetime(f.release).dt.year, gross_usd=200.0, benchmark=120.0)
    ref = f[["qid", "year", "gross_usd"]].assign(
        mode="proxy", brand="series", last_usd=399.0, specialist=180.0, hierarchy=190.0
    )
    rows = replay(f, w, ref)
    assert rows.base_usd.iloc[-1] == pytest.approx(199.997512)
    scored = compare(rows).query(
        "cohort=='primary' and reference=='base_usd' and model=='forecast_usd'"
    )
    assert scored.changed.item() == 1 and scored.films.item() == 16
    with pytest.raises(ValueError, match="receipts"):
        replay(f, w, ref.assign(gross_usd=99))
    with pytest.raises(ValueError, match="predecessor"):
        replay(f, w, ref.assign(last_usd=-10))
