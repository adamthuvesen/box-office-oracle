"""Private, offline strength study. Use paired annual predictions from the retention study."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from box_office.eval_windows import ITERATION_END_YEAR, START_EVAL_YEAR, refuse_confirmation_years
from box_office.ml.franchise import MIN_COST, cutoff, forecast, rebuild, retention
from box_office.ml.research_metrics import franchise_metrics
from box_office.ml.strength import profiles, validate_paths

MODELS = ["original", "corrected", "last_usd", "specialist", "direct", "hierarchy", "without_brand"]


def _check(actual: pd.DataFrame, reference: pd.DataFrame, columns: list[str]) -> None:
    if not actual.qid.reset_index(drop=True).equals(
        reference.qid.reset_index(drop=True)
    ) or not np.allclose(actual[columns], reference[columns], atol=0.01, rtol=0):
        raise ValueError("Frozen comparison did not reproduce")


def backtest(rows: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct exact supported cases independently and verify outcomes and baseline."""
    refuse_confirmation_years(int(reference.year.max()))
    output = []
    if set(reference.year) != set(range(START_EVAL_YEAR, ITERATION_END_YEAR + 1)):
        raise ValueError("Incomplete annual replay")
    for year, annual in reference.groupby("year", sort=True):
        train = rows.loc[rows.first_date.lt(cutoff(int(annual.year.iloc[0])))]
        pool = rows.loc[rows.year.eq(year) & rows.previous_cost.gt(0)]
        proxy = pool.loc[pool.proxy_cost.ge(MIN_COST)]
        recorded = pool.loc[pool.cost.ge(MIN_COST)]
        test = pd.concat(
            [proxy.assign(cost=proxy.proxy_cost, mode="proxy"), recorded.assign(mode="recorded")],
            ignore_index=True,
        )
        test["specialist"] = retention(train, test)
        _check(test, annual, ["gross_usd", "last_usd", "cost", "specialist"])
        if (
            not test["mode"].equals(annual["mode"].reset_index(drop=True))
            or test.brand.isna().any()
        ):
            raise ValueError("Unexpected cohort or missing brand")
        result = annual.reset_index(drop=True).copy()
        result["brand"] = test.brand
        result["direct"] = retention(train, test, variant="direct")
        result["hierarchy"] = retention(train, test, variant="hierarchy")
        for brand, group in test.groupby("brand"):
            other = train.loc[~train.brand.eq(brand)]
            result.loc[group.index, "without_brand"] = retention(other, group, variant="hierarchy")
        output.append(result)
    return pd.concat(output, ignore_index=True)


def explorer(
    ratings: pd.DataFrame, paths: pd.DataFrame, slate: pd.DataFrame, results: pd.DataFrame
) -> str:
    """Standalone, offline view. Embed only aggregate metrics and public-facing names."""

    def context(level: str, name: str) -> str:
        links = paths.loc[paths[level].eq(name)]
        columns = {"brand": ["series"], "series": ["umbrella", "brand"], "umbrella": ["brand"]}
        labels = [
            str(value)
            for key in columns[level]
            for value in links[key].dropna().unique()
            if value != name or level == "brand"
        ]
        return " · ".join(labels) or "One recorded series"

    annotated = ratings.assign(
        context=[
            context(level, name) for level, name in zip(ratings.level, ratings.name, strict=True)
        ]
    )
    titled = slate.drop(columns=["qid", "previous", "lineage_id"]).copy()
    titled[["title", "scenario"]] = slate.qid.str.rsplit(" / ", n=1, expand=True)
    records = {
        k: json.loads(frame.to_json(orient="records"))
        for k, frame in [("ratings", annotated), ("slate", titled), ("metrics", results)]
    }
    template = Path(__file__).with_name("strength_report.html").read_text()
    return template.replace(
        "__RESEARCH_DATA__", json.dumps(records, allow_nan=False).replace("<", r"\u003c")
    )


def run(root: Path) -> None:
    out = root / "strength"
    hashes = {}

    def read(key: str) -> pd.DataFrame:
        path = root / (key + ".csv")
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path, float_precision="round_trip")

    history, films, prior = (read("early/" + n) for n in ["history", "films", "predecessors"])
    lineage, routing, extra, reference, baseline = (
        read("franchise/" + n) for n in ["lineage", "routing", "supplements", "replay", "scenarios"]
    )
    catalog, upcoming, signals, additional = (
        read("strength/" + n) for n in ["catalog", "upcoming", "signals", "additional"]
    )
    clean = rebuild(history, lineage)
    validate_paths(catalog, clean.qid)
    validate_paths(upcoming, films.qid)
    if (
        catalog.set_index("qid")
        .loc[lineage.loc[lineage.lineage_id.notna(), "qid"], "brand"]
        .isna()
        .any()
        or upcoming.brand.isna().any()
    ):
        raise ValueError("Unassigned franchise")
    paths = pd.concat([catalog, upcoming], ignore_index=True)
    links = prior.merge(upcoming, on="qid")
    reviewed = pd.concat([catalog, additional], ignore_index=True)
    checked = links.merge(reviewed.rename(columns={"qid": "prior_id"}), on="prior_id")
    if not set(links.loc[links.worldwide_usd.notna(), "prior_id"]).issubset(set(reviewed.qid)):
        raise ValueError("Unreviewed prior gross")
    # All cost scenarios sharing a lineage must follow the same path.
    routed = routing.merge(upcoming, on="qid", validate="one_to_one")
    if (
        routed.groupby("lineage_id")[["series", "brand", "umbrella"]]
        .nunique(dropna=False)
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Inconsistent scenario paths")
    if not checked.brand_x.eq(checked.brand_y).all():
        raise ValueError("Cross-brand scenario")
    features, ratings = profiles(clean, catalog, signals, clean)
    # Forward supplements never enter training, historical ranks or evaluation.
    supplements = (
        extra.dropna(subset=["worldwide_usd"])
        .rename(columns={"prior_id": "qid", "worldwide_usd": "gross_usd", "release": "first_date"})
        .copy()
    )
    validate_paths(additional, supplements.qid)
    supplements["first_date"] = pd.to_datetime(supplements.first_date)
    supplements["year"] = supplements.first_date.dt.year
    sources = ["qid", "year", "first_date", "gross_usd"]
    archive = pd.concat([clean[sources], supplements[sources]], ignore_index=True)
    signals = signals.set_index("qid").reindex(archive.qid).reset_index()
    future = films[["qid"]].assign(year=pd.to_datetime(films.release).dt.year)
    forward, latest = profiles(archive, pd.concat([paths, additional]), signals, future)
    full = pd.concat([features, forward], ignore_index=True)
    slate = forecast(history, lineage, films, routing, prior, extra, strength=full)
    _check(slate, baseline, ["original", "corrected", "specialist", "last_usd"])
    rows = clean.merge(features, on="qid").merge(catalog, on="qid")
    comparison = backtest(rows, reference)
    results = franchise_metrics(
        comparison, models=MODELS, challenger="hierarchy", cluster="brand"
    ).rename(columns={"lineages": "brands"})
    report = slate.merge(upcoming, on="qid").merge(forward, on="qid")
    if not np.isfinite(comparison[MODELS]).all().all():
        raise ValueError("Incomplete paired predictions")
    for key, frame in [
        ("scenarios", report),
        ("replay", comparison),
        ("metrics", results),
        ("ratings", latest),
        ("ratings_history", ratings),
        ("features", full),
    ]:
        frame.to_csv(out / (key + ".csv"), index=False)
    (out / "index.html").write_text(explorer(latest, reviewed, report, results))
    (out / "INPUTS.sha256").write_text("".join(f"{h}  {key}.csv\n" for key, h in hashes.items()))
    print(f"{len(latest)} ratings, {len(comparison)} paired cases, {len(slate)} scenarios")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "docs/internal")
