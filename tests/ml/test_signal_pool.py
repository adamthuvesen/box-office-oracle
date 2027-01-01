"""Synthetic ID alignment, fallbacks and bounded disagreements."""

import numpy as np
import pandas as pd
import pytest

from box_office.ml.signal_pool import SIGNALS, pool_signals, signal_estimates
from box_office.ml.target import from_log_target, to_log_target


def forecasts() -> tuple[pd.Series, dict[str, pd.DataFrame]]:
    policy = pd.Series(100e6, index=["b", "c", "a", "d", "e"])
    sources = {}
    for i, label in enumerate(SIGNALS):
        shift = np.array([[0, 0.1, -0.2, 0.5, 0.2], [0, 0.3, 0.1, 0, 0]][i] if i < 2 else [0] * 5)
        value = from_log_target(to_log_target(policy) + shift).where(shift != 0, policy)
        sources[label] = pd.DataFrame({label: value, "observed": shift != 0}).sort_index()
    return policy, sources


def test_combinations() -> None:
    base, sources = forecasts()
    result = pool_signals(base, sources)
    assert result.index.equals(base.index)
    assert result.active.tolist() == [0, 2, 2, 1, 1]
    assert result.pooled["b"] == base["b"]
    assert result.agreement["a"] == base["a"]
    assert result.agreement["e"] == base["e"]
    for k, expected in {
        "pooled": [0, 0.2, -0.05, 0.35, 0.2],
        "additive": [0, 0.35, -0.1, 0.35, 0.2],
        "agreement": [0, 0.2, 0, 0, 0],
        "half": [0, 0.1, -0.025, 0.175, 0.1],
    }.items():
        np.testing.assert_allclose(
            to_log_target(result[k]) - to_log_target(base), expected, atol=1e-10
        )
    sources["budget"]["observed"] = 1
    pd.testing.assert_frame_equal(result, pool_signals(base, sources))


@pytest.mark.parametrize(
    "failure", ["duplicate", "missing", "wrong", "invalid", "unseen", "flag", "zero", "source"]
)
def test_reject_unsafe_panels(failure: str) -> None:
    policy, sources = forecasts()
    frame = sources["demand"]
    if failure == "duplicate":
        frame.index = ["a"] * len(frame)
    elif failure == "missing":
        frame.drop("a", inplace=True)
    elif failure == "wrong":
        frame.rename(index={"a": "x"}, inplace=True)
    elif failure == "invalid":
        frame.loc["a", "demand"] = np.inf
    elif failure == "unseen":
        frame["observed"] = False
    elif failure == "flag":
        frame["observed"] = 2
    elif failure == "zero":
        policy.loc["d"] = 0
    else:
        del sources["budget"]
    with pytest.raises(ValueError):
        pool_signals(policy, sources)


def evidence() -> pd.DataFrame:
    flags = "series_route related_route home_video platform exclusive international_plan confirmed_return other_ip campaign_seen media_event"
    values = "prior_usd title_floor title_recent cast_baseline lead_growth regional_index campaign_shift cost_proxy"
    return pd.DataFrame(
        dict.fromkeys(flags.split(), False)
        | dict.fromkeys(values.split(), np.nan)
        | {"policy": 100e6, "issue": "2022-01-01", "evidence_at": "2021-12-31"},
        index=["film"],
    )


def test_abstain_and_isolate() -> None:
    film = evidence()
    assert signal_estimates(film).eq(100e6).all().all()
    film["series_route"] = True
    film["confirmed_return"] = True
    film["prior_usd"] = 300e6
    film["other_ip"] = True
    film["platform"] = True
    film["international_plan"] = True
    film["regional_index"] = 70
    film["media_event"] = True
    film["campaign_seen"] = True
    shift = to_log_target(signal_estimates(film).to_numpy()) - to_log_target(100e6)
    np.testing.assert_allclose(shift, [[-0.65, 0.05, 0.28, 0.084]], atol=1e-10)
    film["title_floor"] = 7.35
    film["lead_growth"] = -2
    assert signal_estimates(film).demand.iloc[0] < 100e6


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("evidence_at", "2022-01-01"),
        ("evidence_at", "2022-01-02"),
        ("evidence_at", None),
        ("confirmed_return", True),
        ("prior_usd", -20),
        ("regional_index", 110),
        ("lead_growth", np.inf),
    ],
)
def test_bad_sources(field: str, bad: str | float | bool | None) -> None:
    film = evidence()
    film[field] = pd.Series([bad], index=film.index)
    with pytest.raises(ValueError):
        signal_estimates(film)
