"""Synthetic checks of the local forecast and its evidence gates."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.screened import CONTEXT, PROMOTION, forecast
from box_office.ml.target import from_log_target, to_log_target
from scripts.screened_forecast import run


@pytest.fixture
def films() -> pd.DataFrame:
    n = 100
    frame = pd.DataFrame(0.0, index=range(n), columns=CONTEXT + PROMOTION)
    frame["qid"] = [f"Q{i + 1}" for i in range(n)]
    frame["release"] = ["2013-01-01"] * 72 + ["2015-03-01"] * 24 + ["2016-01-01"] * 4
    frame["mature"] = frame.release
    frame["screened"] = True
    frame["campaign"] = True
    frame["traffic"] = 4.0
    frame["static"] = 16.0
    frame["anchor"] = 16.0
    frame["trailer"] = np.arange(n) % 2
    frame["gross_usd"] = from_log_target(15.6 + 0.8 * frame.trailer)
    return frame


def test_independent_gates_and_fallback(films):
    films.loc[96:, "campaign"] = False
    films.loc[96:, "traffic"] = [np.nan, 4.1, 10.0, 0.0]
    films.loc[96, "screened"] = False
    values = to_log_target(forecast(films).forecast_usd.to_numpy(float))
    assert len(values) == 28
    assert values[0] < 16 < values[1]  # Campaign evidence alone moves the early forecasts.
    np.testing.assert_allclose(values[-4:], [16.0, 16.0, 16.3, 15.7], atol=1e-8, rtol=0)


def test_current_and_immature_outcomes_cannot_influence_forecasts(films):
    films.loc[94:95, ["release", "mature"]] = "2015-12-01"
    films.loc[96:, "traffic"] = 8.0
    expected = forecast(films)
    films.loc[94:, "gross_usd"] = 500.0
    pd.testing.assert_frame_equal(forecast(films), expected)


@pytest.mark.parametrize("year", [2024, 2025, 2026])
def test_refuse_later_years(films, year):
    films.loc[99, "release"] = f"{year}-01-01"
    with pytest.raises(ConfirmationSetTouched):
        forecast(films)


def test_invalid_inputs_fail_closed(films):
    with pytest.raises(ValueError, match="one record"):
        forecast(pd.concat([films, films]))
    with pytest.raises(ValueError, match="schema"):
        forecast(films.assign(post_release_votes=10))
    with pytest.raises(ValueError, match="non-finite"):
        forecast(films.assign(trailer=np.nan))
    with pytest.raises(ValueError, match="Unscreened"):
        forecast(films.assign(screened=False))


def test_prediction_without_reference_and_failed_check_preserves_output(films, tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="private snapshot"):
        run(tmp_path, check=False)
    films.to_csv(tmp_path / "inputs.csv", index=False)
    run(tmp_path, check=False)
    output = tmp_path / "predictions.csv"
    saved = output.read_bytes()
    predictions = pd.read_csv(output)
    assert list(predictions) == ["qid", "year", "forecast_usd"]
    reference = predictions[["qid", "year"]].assign(peer=to_log_target(predictions.forecast_usd))
    reference.to_csv(tmp_path / "reference.csv", index=False)
    run(tmp_path, check=True)
    reference.assign(peer=0.0).to_csv(tmp_path / "reference.csv", index=False)
    with pytest.raises(ValueError, match="frozen reference"):
        run(tmp_path, check=True)
    assert output.read_bytes() == saved


def test_forward_forecasts_are_label_free_and_skip_reserved_years(films):
    future = (
        films.iloc[-1:]
        .drop(columns=["anchor", "gross_usd", "mature"])
        .assign(qid="QX", release="2027-02-01", campaign=False, screened=False, traffic=np.nan)
    )
    output = forecast(films, upcoming=future)
    assert output.qid.tolist() == ["QX"]
    assert output.forecast_usd.iloc[0] == pytest.approx(from_log_target(16.0))
    with pytest.raises(ValueError, match="schema"):
        forecast(films, upcoming=future.assign(gross_usd=1))
    with pytest.raises(ValueError, match="reserved"):
        forecast(films, upcoming=future.assign(release="2026-02-01"))
    with pytest.raises(ValueError, match="already exists"):
        forecast(films, upcoming=future.assign(qid="Q1"))
