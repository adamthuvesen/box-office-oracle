"""Audit local Google Trends exports and compare search changes on matched films."""

import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from box_office.eval_windows import refuse_confirmation_years
from box_office.ml.franchise import cutoff
from box_office.ml.search_interest import changes, read_chart, replay
from box_office.ml.target import from_log_target, to_log_target


def load_search(folder: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    """Each export has a chart-specific scale. Do not mix absolute levels."""
    plan = json.loads((folder / "plan.json").read_text())
    inputs = {
        "lock.sha256": {"plan.json", "PROTOCOL.md"},
        "downloads.sha256": {
            f"exports/{i}-{k}.csv" for i in range(len(plan)) for k in ("web", "youtube")
        },
    }
    for manifest, expected in inputs.items():
        for line in (folder / manifest).read_text().splitlines():
            digest, name = line.split()
            if (
                name not in expected
                or hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest
            ):
                raise ValueError(f"Unexpected or changed input {name}")
            expected.remove(name)
        if expected:
            raise ValueError(f"Incomplete manifest {manifest}")
    past: list[dict[str, object]] = []
    live: dict[str, object] = {}
    for i, group in enumerate(plan):
        end = date.fromisoformat(group["end"])
        if end - timedelta(days=41) != date.fromisoformat(group["start"]):
            raise ValueError("Invalid group dates")
        terms = [t for _, t in group["items"]]
        charts = {
            k: read_chart(folder / "exports" / f"{i}-{k}.csv", terms, end)
            for k in ("web", "youtube")
        }
        for name, term in group["items"]:
            pair = {k: c[term] for k, c in charts.items()}
            if group["live"]:
                if name in live:
                    raise ValueError("Repeated slate title")
                live[name] = {
                    "query": term,
                    "start": group["start"],
                    "end": group["end"],
                    **{
                        k: {"before": t.preceding, "after": t.recent, "href": group[k]}
                        for k, t in pair.items()
                    },
                }
                continue
            past.append(
                {
                    "name": name,
                    "term": term,
                    "batch": i,
                    "window_end": end.isoformat(),
                    **changes(pair["web"], pair["youtube"]),
                    **{k + "_level": t.typical for k, t in pair.items()},
                    **{k + "_reference": charts[k]["movie trailers"].typical for k in charts},
                }
            )
    return pd.DataFrame(past), live


def paired(rows: pd.DataFrame, base: str, variant: str) -> dict[str, float]:
    """Resample entire brands together. Negative differences favor the challenger."""
    y = rows.gross_usd.to_numpy(float)[:, None]
    p = rows[[base, variant]].to_numpy(float)
    if not np.isfinite(y).all() or (y <= 0).any() or rows.brand.isna().any():
        raise ValueError("Invalid reference")
    squared = (to_log_target(p) - to_log_target(y)) ** 2
    rms = squared.mean(axis=0) ** 0.5
    ape = abs(p / y - 1)
    changed = abs(p[:, 1] - p[:, 0]) > 0.01
    ids, brands = pd.factorize(rows.brand)
    membership = np.eye(len(brands))[ids]
    draws = np.random.default_rng(2027).multinomial(
        len(brands), np.ones(len(brands)) / len(brands), size=5000
    )
    boot = np.sqrt((draws @ (membership.T @ squared)) / (draws @ membership.sum(axis=0))[:, None])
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


def earlier_fit(rows: pd.DataFrame, features: list[str]) -> pd.Series:
    """Secondary sensitivity check. Fit only on mature earlier observations."""
    refuse_confirmation_years(int(rows.year.max()))
    available = rows[features].notna().all(axis=1)
    mature = pd.to_datetime(rows.mature)
    if (mature.isna() | mature.lt(pd.to_datetime(rows.release))).any():
        raise ValueError("Invalid maturity date")
    out = rows.candidate.copy().astype(float)
    for year in sorted(rows.year.unique()):
        train = rows[available & (rows.year < year) & (mature < cutoff(int(year)))]
        test = rows[available & (rows.year == year)]
        if len(train) < 8 or test.empty:
            continue
        x = train[features].to_numpy(float) / 0.12
        y = to_log_target(train.gross_usd) - to_log_target(train.candidate)
        weights = np.linalg.solve(x.T @ x + 8 * np.eye(len(features)), x.T @ y.to_numpy())
        shift = np.clip(test[features].to_numpy(float) @ weights / 0.12, -0.12, 0.12)
        out.loc[test.index] = from_log_target(to_log_target(test.candidate) + shift)
    return out


def study(cases: pd.DataFrame, signals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    refuse_confirmation_years(int(cases.year.max()))
    if not pd.to_datetime(cases.release).dt.year.eq(cases.year).all():
        raise ValueError("Release year mismatch")
    history = cases.loc[~cases.year.isin([2020, 2021])].copy()
    if set(signals.name) != set(history.loc[history.rated.gt(0), "name"]):
        raise ValueError("Search records must match all and only eligible titles")
    rows = history.merge(signals, how="left", on="name", validate="1:1")
    rows["lead"] = (pd.to_datetime(rows.release) - pd.to_datetime(rows.window_end)).dt.days
    results: list[dict[str, object]] = []
    for base in ("candidate", "repeat_pool", "promo", "benchmark"):
        z = replay(rows, base)
        variants = [base, "web_usd", "youtube_usd", "both_usd", "agree_usd"]
        if base == "candidate":
            for keys in (["web"], ["youtube"], ["web", "youtube"]):
                name = "fit_" + "_".join(keys)
                z[name] = earlier_fit(z, keys)
                variants.append(name)
        groups = {
            "all": z,
            "observed": z[z.lead.notna()],
            "both_measurable": z[z.both.notna()],
            "fresh": z[z.lead.le(46)],
            "early": z[z.year <= 2019],
            "recent": z[z.year >= 2022],
            "large": z[z.cost >= 1e8],
            "animated": z[z.animated],
            "later": z[z.worldwide.notna()].assign(gross_usd=lambda t: t.worldwide),
        }
        for label, t in groups.items():
            if t.empty:
                continue
            for name in variants:
                results.append(
                    {"cohort": label, "base": base, "model": name, **paired(t, base, name)}
                )
        diff = (to_log_target(z[base]) - to_log_target(z.gross_usd)) ** 2 - (
            to_log_target(z.both_usd) - to_log_target(z.gross_usd)
        ) ** 2
        if len(z) > 6:
            trim = z.loc[diff.sort_values().index[3:-3]]
            for name in (base, "both_usd"):
                results.append(
                    {"cohort": "trim", "base": base, "model": name, **paired(trim, base, name)}
                )
    return replay(rows, "candidate"), pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    signals, live = load_search(args.folder)
    cases = pd.read_csv(args.cases, float_precision="round_trip")
    rows, results = study(cases, signals)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    (args.output / "interest.json").write_text(json.dumps(live, allow_nan=False))
    rows.to_csv(args.output / "paired.csv", index=False)
    results.to_csv(args.output / "results.csv", index=False)


if __name__ == "__main__":
    main()
