"""Offline rolling comparison and early scenarios. Never overwrite the source snapshot."""

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from box_office.eval_windows import ITERATION_END_YEAR, START_EVAL_YEAR, refuse_confirmation_years
from box_office.ml import early
from box_office.ml.franchise import MIN_COST, SERIES, cutoff, forecast, rebuild, retention
from box_office.ml.target import from_log_target, to_log_target

CREDITS = [
    "P161",
    "P272",
    "P57",
    *early.PEOPLE,
    *[k for k in early.TRACK + early.AUX if k not in early.SERIES],
]
MODELS = ["original", "corrected", "last_usd", "specialist", "unseen"]


def proxy_inputs(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Replace the current budget and credits as in the early slate."""
    out = test.copy()
    donors = train.set_index("qid").loc[test.previous, CREDITS]
    out[CREDITS] = donors.to_numpy()
    logb = np.log(test.proxy_cost.to_numpy(float) / 40e6)
    return out.assign(
        logb=logb,
        cost=test.proxy_cost,
        missing=0,
        low=0,
        high=np.maximum(logb - math.log(2), 0),
        new_budget_cheap=0,
    )


def replay(history: pd.DataFrame, lineage: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    clean = rebuild(history, lineage)
    refuse_confirmation_years(int(folds.year.max()))
    if folds.year.tolist() != list(range(START_EVAL_YEAR, ITERATION_END_YEAR + 1)):
        raise ValueError("Expected one archived fit per development year")
    results = []
    for cfg in folds.to_dict("records"):
        year = int(cfg["year"])
        before = cutoff(year)
        ok = clean.first_date.lt(before)
        train = clean.loc[ok]
        if before != pd.Timestamp(cfg["before"]) or len(train) != cfg["train"]:
            raise ValueError("Archived chronology mismatch")
        pool = clean.loc[clean.year.eq(year) & clean.previous_cost.gt(0)]
        if pool.empty:
            continue
        proxy = proxy_inputs(train, pool.loc[pool.proxy_cost.ge(MIN_COST)])
        actual = pool.loc[pool.cost.ge(MIN_COST)]
        test = pd.concat(
            [proxy.assign(mode="proxy"), actual.assign(mode="recorded")], ignore_index=True
        )
        if test.empty:
            continue
        scores = test[
            [
                "qid",
                "lineage_id",
                "year",
                "mode",
                "previous",
                "last_usd",
                "gap",
                "observations",
                "cost",
                "gross_usd",
            ]
        ].copy()
        scores["animated"] = test.animation.eq(1) | test.new_imdb_animation.eq(1)
        for key, fit in (("original", history.loc[ok.to_numpy()]), ("corrected", train)):
            frame = pd.concat([fit[early.HISTORY], test[early.HISTORY]], ignore_index=True).assign(
                duration=110, missrt=1
            )
            scores[key] = from_log_target(
                early.predict_log(
                    frame[early.FEATURES],
                    fit,
                    trees=int(cfg["trees"]),
                    penalty_scale=float(cfg["kernel"]),
                )
            )
        scores["specialist"] = retention(train, test)
        for identity, group in test.groupby("lineage_id"):
            other = train.loc[~train.lineage_id.eq(identity)]
            scores.loc[group.index, "unseen"] = retention(other, group)
        results.append(scores)
    result = pd.concat(results, ignore_index=True)
    values = result[[*MODELS, "gross_usd"]].to_numpy(float)
    if (
        not np.isfinite(values).all()
        or (values <= 0).any()
        or result.duplicated(["qid", "mode"]).any()
    ):
        raise ValueError("Incomplete paired replay")
    return result


def metrics(
    rows: pd.DataFrame,
    *,
    models: list[str] | None = None,
    challenger: str = "specialist",
    cluster: str = "lineage_id",
) -> pd.DataFrame:
    """Resample whole groups, paired across estimators. Deltas are challenger minus comparator."""
    methods = models or MODELS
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
        errors = to_log_target(pred) - to_log_target(actual)
        relative = 100 * (pred / actual - 1)
        codes, ids = pd.factorize(group[cluster])
        clusters = np.eye(len(ids))[codes]
        weights = np.random.default_rng(2027).multinomial(
            len(ids), np.ones(len(ids)) / len(ids), size=5000
        )
        rmse = np.sqrt(
            (weights @ (clusters.T @ errors**2)) / (weights @ clusters.sum(axis=0))[:, None]
        )
        delta = rmse[:, [methods.index(challenger)]] - rmse
        for i, key in enumerate(methods):
            lo, hi = np.quantile(delta[:, i], [0.025, 0.975])
            output.append(
                {
                    "slice": label,
                    "model": key,
                    "films": len(group),
                    "lineages": len(ids),
                    "log_rmse": np.sqrt(np.mean(errors[:, i] ** 2)),
                    "mdape": np.median(abs(relative[:, i])),
                    "bias": np.median(relative[:, i]),
                    "mae_m": np.mean(abs(pred[:, i] - actual[:, 0])) / 1e6,
                    "delta_low": lo,
                    "delta_high": hi,
                }
            )
    return pd.DataFrame(output)


def link_audit(history: pd.DataFrame, lineage: pd.DataFrame) -> pd.DataFrame:
    """Expose changed historical amounts separately from changes in ancillary fields."""
    clean = rebuild(history, lineage)
    details = clean[
        [
            "qid",
            "lineage_id",
            "year",
            "previous",
            "last_usd",
            "gap",
            "observations",
            "proxy_cost",
            "follow",
        ]
    ].copy()
    details["old_follow"] = history.follow.to_numpy()
    details["old_eligible_usd"] = np.where(
        history.new_series_world_n.gt(0), 25e6 * np.exp(history.new_series_world_latest), np.nan
    )
    details["change"] = ~np.isclose(
        details.last_usd, details.old_eligible_usd, atol=0.01, rtol=0, equal_nan=True
    )
    details["changed_block"] = ~np.isclose(clean[SERIES], history[SERIES], atol=1e-8, rtol=0).all(
        axis=1
    )
    return details


def run(directory: Path) -> None:
    inputs: dict[str, str] = {}

    def read(name: str, folder: str = "franchise") -> pd.DataFrame:
        path = directory / folder / (name + ".csv")
        inputs[str(path.relative_to(directory))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path, float_precision="round_trip")

    history, films, prior, reference = (
        read(name, "early") for name in ["history", "films", "predecessors", "predictions"]
    )
    lineage, routing, extra, folds = (
        read(name) for name in ["lineage", "routing", "supplements", "folds"]
    )
    slate = forecast(history, lineage, films, routing, prior, extra)
    if not (
        slate.qid.equals(reference.qid)
        and np.allclose(slate.original, reference.forecast_usd, rtol=0, atol=0.01)
    ):
        raise ValueError("Early baseline does not reproduce the archived estimates")
    comparison = replay(history, lineage, folds)
    report = metrics(comparison)
    out = directory / "franchise"
    for name, frame in [
        ("scenarios", slate),
        ("replay", comparison),
        ("metrics", report),
        ("link-audit", link_audit(history, lineage)),
    ]:
        frame.to_csv(out / (name + ".csv"), index=False)
    (out / "INPUTS.sha256").write_text(
        "".join(f"{digest}  {path}\n" for path, digest in inputs.items())
    )
    print(f"Scored {len(slate)} scenarios and {len(comparison)} paired cases in {out}")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "docs/internal")
