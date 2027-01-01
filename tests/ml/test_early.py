"""Synthetic early forecasts, independent of the private snapshots."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from box_office.eval_windows import ConfirmationSetTouched
from box_office.ml.early import HISTORY, PREVIOUS, SCENARIOS, forecast_early, series_features
from box_office.ml.target import to_log_target
from scripts.screened_forecast import run_early


@pytest.fixture
def inputs():
    history = pd.DataFrame(0.0, index=range(16), columns=HISTORY)
    history["qid"] = [f"H{i}" for i in range(len(history))]
    history["year"] = np.arange(2008, 2024)
    history["gross_usd"] = np.linspace(4e6, 240e6, len(history))
    history["anchor"] = to_log_target(history.gross_usd) - 0.05
    history["logb"] = np.linspace(-2, 1, len(history))
    films = pd.DataFrame(0.0, index=range(2), columns=SCENARIOS).assign(
        qid=["F", "G"],
        release="2027-05-01",
        as_of="2026-12-30",
        budget_usd=[100e6, 50e6],
        proxy_qid="H15",
    )
    prior = pd.DataFrame(
        [
            ["F", "H15", "2023-02-01", 80e6, 240e6],
            ["F", "calendar", "2026-01-03", np.nan, np.nan],
            ["G", "H15", "2023-02-01", 80e6, 240e6],
        ],
        columns=PREVIOUS,
    )
    return history, films, prior


def test_fit_without_runtime_is_independent_of_other_scenarios(inputs, tmp_path: Path):
    history, films, prior = inputs
    for name, rows in zip(("history", "films", "predecessors"), inputs, strict=True):
        rows.to_csv(tmp_path / f"{name}.csv", index=False)
    run_early(tmp_path)
    output = tmp_path / "predictions.csv"
    scores = pd.read_csv(output)
    single = forecast_early(history, films.iloc[:1], prior.iloc[:2])
    assert scores.qid.tolist() == ["F", "G"]
    assert list(scores) == ["qid", "forecast_usd"]
    assert (scores.forecast_usd > 0).all()
    assert scores.forecast_usd.iloc[0] == pytest.approx(single.forecast_usd.iloc[0], abs=0.01)
    saved = output.read_bytes()
    films.assign(duration=110).to_csv(tmp_path / "films.csv", index=False)
    with pytest.raises(ValueError, match="schema"):
        run_early(tmp_path)
    assert output.read_bytes() == saved


def test_calendar_only_predecessor_updates_gap_without_erasing_gross(inputs):
    prior = inputs[2].iloc[:2].copy()
    prior["release"] = pd.to_datetime(prior.release)
    original = series_features(prior.iloc[:1], 2027)
    updated = series_features(prior.iloc[::-1], 2027)
    assert original["new_series_years_since"] == 4
    assert updated["new_series_years_since"] == 1
    assert updated["new_series_gross_latest"] == original["new_series_gross_latest"]
    assert updated["new_series_budget_latest"] == original["new_series_budget_latest"]
    assert updated["strength"] == original["strength"]
    assert updated["new_series_history_n"] > original["new_series_history_n"]


@pytest.mark.parametrize("year", [2024, 2025, 2026])
def test_reserved_outcomes_rejected(inputs, year):
    history, films, prior = inputs
    with pytest.raises(ConfirmationSetTouched):
        forecast_early(history.assign(year=year), films, prior)
    prior.loc[1, "worldwide_usd"] = 30e6
    with pytest.raises(ValueError, match="dates only"):
        forecast_early(history, films, prior)


def test_refuse_leakage_and_unsupported_scenarios(inputs):
    history, films, prior = inputs
    with pytest.raises(ValueError, match="schema"):
        forecast_early(history, films.assign(gross_usd=1), prior)
    with pytest.raises(ValueError, match="schema"):
        forecast_early(history.assign(missrt=0), films, prior)
    with pytest.raises(ValueError, match="duplicate"):
        forecast_early(history, films, pd.concat([prior, prior]))
    with pytest.raises(ValueError, match="already released"):
        forecast_early(history, films.assign(as_of="2025-01-01"), prior)
    with pytest.raises(ValueError, match="prior worldwide"):
        forecast_early(history, films, prior.assign(worldwide_usd=np.nan))
    with pytest.raises(ValueError, match="budget scenario"):
        forecast_early(history, films.assign(budget_usd=np.nan), prior)
    with pytest.raises(ValueError, match="positive amounts"):
        forecast_early(history, films, prior.assign(worldwide_usd=0))
