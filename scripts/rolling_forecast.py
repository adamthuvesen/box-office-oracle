"""Replay all release-relative checkpoints into a fresh private directory."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from box_office.ml.origins import LEADS
from box_office.ml.research_metrics import paired
from box_office.ml.rolling import MODELS, archive, evaluate, market
from box_office.ml.target import to_log_target


def metrics(rows: pd.DataFrame, model: str) -> dict[str, float]:
    """Pair by film and bootstrap by brand. Exclude ties from within-year ordering."""
    data = rows.assign(candidate=rows[model])
    p, y = data.candidate.to_numpy(float), data.gross_usd.to_numpy(float)
    err = to_log_target(p) - to_log_target(y)
    base = to_log_target(data.last_usd.to_numpy(float)) - to_log_target(y)
    diffs = np.sort(err**2 - base**2)
    a, b = np.triu_indices(len(y), 1)
    year = data.year.to_numpy()
    order = ((p[a] - p[b]) * (y[a] - y[b]))[year[a] == year[b]]
    pairs = order[order != 0]
    return paired(data, "last_usd", "candidate") | {
        "brands": data.brand.nunique(),
        "bias_pct": np.median(p / y - 1) * 100,
        "pair_n": len(pairs),
        "order_pct": 100 * (pairs > 0).mean() if len(pairs) else np.nan,
        "trimmed_mse_delta": diffs[3:-3].mean() if len(diffs) > 6 else np.nan,
    }


def score(panel: pd.DataFrame) -> pd.DataFrame:
    valid = panel.loc[panel.status.eq("eligible")]
    common = valid.groupby("qid").lead.nunique().eq(len(LEADS))
    records = []
    for lead, rows in valid.groupby("lead"):
        ordinary = rows.cohort.eq("development")
        slices = {
            "development": ordinary,
            "matched": ordinary & rows.qid.isin(common[common].index),
            "disruption": rows.cohort.eq("disruption"),
            "before_2020": ordinary & rows.year.lt(2020),
            "2022_23": ordinary & rows.year.ge(2022),
            "no_jan1": ordinary & ~rows.date_flag,
            "prior_500m": ordinary & rows.last_usd.ge(500e6),
            "animated": ordinary & rows.animated,
            "non_english": ordinary & rows.eng.eq(0),
            "core_2024_25": rows.cohort.eq("core") & rows.year.le(2025),
            "supplemental_2024_25": rows.cohort.eq("supplemental") & rows.year.le(2025),
            "provisional_2026": rows.year.eq(2026),
        }
        for label, mask in slices.items():
            group = rows.loc[mask]
            if group.empty:
                continue
            for model in ("last_usd", *MODELS):
                records.append(
                    {"lead": lead, "slice": label, "model": model, **metrics(group, model)}
                )
    return pd.DataFrame(records)


def replay(root: Path, out: Path, recent: Path | None = None) -> None:
    if out.exists():
        raise FileExistsError(out)
    paths = [
        root / "early/history.csv",
        root / "franchise/lineage.csv",
        root / "strength/catalog.csv",
    ]
    if recent is not None:
        paths.append(recent)

    def digest() -> str:
        return "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in paths
        )

    frozen = digest()
    inputs = [pd.read_csv(path, float_precision="round_trip") for path in paths]
    rows = archive(inputs[0], inputs[1], inputs[2])
    panel = pd.concat(
        [evaluate(rows, lead, inputs[3] if recent is not None else None) for lead in LEADS],
        ignore_index=True,
    )
    scores = score(panel)
    benchmarks = market(rows, panel)
    coverage = panel.groupby(["lead", "year", "cohort", "status"]).size().reset_index(name="n")
    if frozen != digest():
        raise ValueError("Source changed during replay")
    out.mkdir(parents=True)
    (out / "inputs.sha256").write_text(frozen)
    for name, table in (
        ("coverage", coverage),
        ("predictions", panel),
        ("scores", scores),
        ("market", benchmarks),
    ):
        table.to_csv(out / f"{name}.csv", index=False)
    print(f"{len(LEADS)} checkpoints saved in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/internal"))
    parser.add_argument("--recent", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    replay(args.root, args.out, args.recent)
