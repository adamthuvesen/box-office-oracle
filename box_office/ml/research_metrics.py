"""Paired offline forecast comparisons. Resample whole brands or lineages."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from box_office.eval_windows import ITERATION_END_YEAR, START_EVAL_YEAR
from box_office.ml.origins import LEADS
from box_office.ml.target import to_log_target

type Array = NDArray[np.float64]
RETENTION_MODELS = ["original", "corrected", "last_usd", "specialist", "unseen"]


def _loss_and_bootstrap(pred: Array, actual: Array, groups: pd.Series) -> tuple[Array, Array]:
    """One draw selects the same clusters for every model, including unchanged films."""
    if groups.empty or groups.isna().any():
        raise ValueError("Missing resampling group")
    for values in (pred, actual):
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Expected finite positive worldwide amounts")
    squared = (to_log_target(pred) - to_log_target(actual)) ** 2
    codes, labels = pd.factorize(groups)
    n = len(labels)
    totals = np.zeros((n, pred.shape[1]))
    np.add.at(totals, codes, squared)
    counts = np.bincount(codes)
    draws = np.random.default_rng(2027).multinomial(n, np.ones(n) / n, size=5000)
    return squared, np.sqrt((draws @ totals) / (draws @ counts)[:, None])


def paired(rows: pd.DataFrame, base: str, variant: str) -> dict[str, float]:
    """Resample entire brands together. Negative differences favor the challenger."""
    y = rows.gross_usd.to_numpy(float)[:, None]
    p = rows[[base, variant]].to_numpy(float)
    squared, boot = _loss_and_bootstrap(p, y, rows.brand)
    rms = squared.mean(axis=0) ** 0.5
    ape = abs(p / y - 1)
    changed = abs(p[:, 1] - p[:, 0]) > 0.01
    low, high = np.quantile(boot[:, 1] - boot[:, 0], [0.025, 0.975])
    return {
        "n": len(rows),
        "changed": int(changed.sum()),
        "wins": int((changed & (squared[:, 1] < squared[:, 0])).sum()),
        "rms": rms[1],
        "med": 100 * np.median(ape[:, 1]),
        "mae_m": np.mean(abs(y[:, 0] - p[:, 1])) / 1e6,
        "within25": 100 * np.mean(ape[:, 1] <= 0.25),
        "delta": rms[1] - rms[0],
        "low": low,
        "high": high,
    }


def franchise_metrics(
    rows: pd.DataFrame,
    *,
    models: list[str] | None = None,
    challenger: str = "specialist",
    cluster: str = "lineage_id",
) -> pd.DataFrame:
    """Resample whole groups, paired across estimators. Deltas are challenger minus comparator."""
    methods = models or RETENTION_MODELS
    proxy = rows["mode"].eq("proxy")
    ordinary = ~rows.year.isin([2020, 2021])
    main = proxy & ordinary
    slices = {
        "primary": main,
        "pooled": proxy,
        "disruption": proxy & ~ordinary,
        "recent": main & rows.year.ge(2022),
        "large": main & rows.last_usd.ge(750e6),
        "animated": main & rows.animated,
        "long_gap": main & rows.gap.ge(6),
        "large_animation": main & rows.last_usd.ge(750e6) & rows.animated,
        "recorded": ~proxy & ordinary,
        **{str(y): proxy & rows.year.eq(y) for y in sorted(rows.year.unique())},
    }
    output = []
    for label, valid in slices.items():
        group = rows.loc[valid]
        if group.empty:
            continue
        pred = group[methods].to_numpy(float)
        actual = group.gross_usd.to_numpy(float)[:, None]
        squared, rmse = _loss_and_bootstrap(pred, actual, group[cluster])
        relative = 100 * (pred / actual - 1)
        delta = rmse[:, [methods.index(challenger)]] - rmse
        for i, key in enumerate(methods):
            lo, hi = np.quantile(delta[:, i], [0.025, 0.975])
            output.append(
                {
                    "slice": label,
                    "model": key,
                    "films": len(group),
                    "lineages": group[cluster].nunique(),
                    "log_rmse": np.sqrt(np.mean(squared[:, i])),
                    "mdape": np.median(abs(relative[:, i])),
                    "bias": np.median(relative[:, i]),
                    "mae_m": np.mean(abs(pred[:, i] - actual[:, 0])) / 1e6,
                    "delta_low": lo,
                    "delta_high": hi,
                }
            )
    return pd.DataFrame(output)


def review(
    rows: pd.DataFrame, base: str, variant: str, *, expected: set[str]
) -> dict[str, float | bool]:
    """Screen one paired development cohort for prospective study. Never publish from this test."""
    if (
        len(rows) <= 3
        or not rows.qid.is_unique
        or rows.qid.isna().any()
        or set(rows.qid) != expected
        or rows.lead.nunique(dropna=False) != 1
        or rows.lead.iloc[0] not in LEADS
        or not rows.year.isin(range(START_EVAL_YEAR, ITERATION_END_YEAR + 1)).all()
        or rows.year.isin([2020, 2021]).any()
        or not rows.year.lt(2020).any()
        or not rows.year.ge(2022).any()
        or rows.brand.nunique() < 2
    ):
        raise ValueError("Require one complete ordinary development panel at one forecast lead")
    stats = paired(rows, base, variant)
    truth = rows.gross_usd.to_numpy(float)
    pred = rows[[base, variant]].to_numpy(float)
    squared = (to_log_target(pred) - to_log_target(truth)[:, None]) ** 2

    def change(loss: Array) -> float:
        before, after = np.sqrt(loss.mean(axis=0))
        if before == 0:
            return 0.0 if after == 0 else float("inf")
        return float(100 * (after / before - 1))

    order = np.argsort(squared[:, 0] - squared[:, 1], kind="stable")
    overall = change(squared)
    trimmed = change(squared[order[:-3]])
    early = change(squared[rows.year.lt(2020).to_numpy()])
    late = change(squared[rows.year.ge(2022).to_numpy()])
    dollars = float(stats["mae_m"] - np.mean(abs(truth - pred[:, 0])) / 1e6)
    return {
        **stats,
        "change_pct": overall,
        "mae_change_m": dollars,
        "without_best_three_pct": trimmed,
        "early_pct": early,
        "late_pct": late,
        "qualifies_for_trial": bool(
            overall <= -3
            and stats["high"] < 0
            and dollars <= 0
            and trimmed < 0
            and max(early, late) <= 5
        ),
    }
