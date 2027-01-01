"""Early forecasts for commercial franchise films with a cost scenario.

The feature order and constant runtime slots preserve the fitted experiment's
kernel scales and XGBoost column sampling. Neither input accepts a runtime.
"""

import math

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from xgboost import XGBRegressor

from box_office.eval_windows import ITERATION_END_YEAR, refuse_confirmation_years
from box_office.ml.target import from_log_target, to_log_target

type Array = NDArray[np.float64]

GENRES = [
    "action",
    "adventure",
    "animation",
    "comedy",
    "crime",
    "drama",
    "family",
    "fantasy",
    "horror",
    "musical",
    "mystery",
    "romance",
    "science fiction",
    "superhero",
    "thriller",
    "war",
]
PEOPLE = [
    f"{role}_{key}"
    for role in ("actor", "writer", "director")
    for key in ("na", "n", "last5", "history", "gross")
] + ["lead_n"]
BASE = [
    "logb",
    "missing",
    "duration",
    "missrt",
    "eng",
    "country_us",
    "follow",
    "strength",
    "year",
    "adapt",
    "low",
    "high",
    "count",
    "summer",
    "winter",
    "P161",
    "P272",
    "P57",
]
ROLES = ("actor", "director", "lead", "series", "studio", "writer")
TRACK = sorted(
    [
        f"new_{role}_{key}"
        for role in ROLES
        for key in [
            "budget_latest",
            "budget_n",
            "budget_top",
            "budget_typ",
            "history_n",
            "recent_n",
            "scale_share",
            "world_latest",
            "world_n",
            "world_top",
            "world_typ",
        ]
    ]
    + ["new_series_years_since", "new_series_log_link"]
)
AUX = [
    f"new_{role}_gross_{key}" for role in ROLES for key in ("latest", "n", "recent", "top", "typ")
]
MARKET = [
    "new_" + key
    for key in [
        "budget_cheap",
        "country_au",
        "country_ca",
        "country_cn",
        "country_de",
        "country_es",
        "country_fr",
        "country_in",
        "country_jp",
        "country_kr",
        "country_uk",
        "imdb_animation",
        "imdb_biography",
        "imdb_documentary",
        "imdb_fantasy",
        "imdb_history",
        "imdb_music",
        "imdb_sci-fi",
        "imdb_sport",
        "imdb_western",
        "language_Q1321",
        "language_Q150",
        "language_Q1568",
        "language_Q188",
        "language_Q5287",
        "language_Q7850",
        "language_Q9176",
        "mth_cos",
        "mth_sin",
    ]
]
FEATURES = BASE + GENRES + PEOPLE + MARKET + TRACK + AUX
SERIES = [key for key in TRACK + AUX if key.startswith("new_series_")]
HISTORY = ["qid", "gross_usd", "anchor"] + [
    key for key in FEATURES if key not in {"duration", "missrt"}
]
SCENARIOS = [
    "qid",
    "as_of",
    "release",
    "budget_usd",
    "proxy_qid",
    "eng",
    "country_us",
    "adapt",
    *GENRES,
    *MARKET[1:-2],
]
PREVIOUS = ["qid", "prior_id", "release", "budget_usd", "worldwide_usd"]


def series_features(rows: pd.DataFrame, year: int) -> dict[str, float]:
    """Calendar-only entries affect recency but never replace the last known gross."""
    rows = rows.sort_values(["release", "prior_id"])
    gross = rows.worldwide_usd.dropna()
    if gross.empty:
        raise ValueError("An explicit prior worldwide gross is required")
    recent = rows.worldwide_usd[rows.release.dt.year.ge(year - 9)]

    def money(amount: float) -> float:
        return math.log(amount / 25e6) if pd.notna(amount) else 0.0

    block = {
        "history_n": math.log1p(len(rows)),
        "recent_n": math.log1p(len(recent)),
        "scale_share": (len(gross) + 0.8) / (len(rows) + 4),
        "years_since": year - int(rows.release.dt.year.max()),
        "log_link": math.log1p(len(rows)),
        "gross_recent": money(recent.max()),
    }
    for field, values in (("budget", rows.budget_usd.dropna()), ("world", gross), ("gross", gross)):
        block[field + "_n"] = math.log1p(len(values))
        block[field + "_typ"] = money(values.tail(5).median())
        block[field + "_top"] = money(values.max())
        block[field + "_latest"] = money(values.iloc[-1]) if len(values) else 0.0
    return {"new_series_" + k: v for k, v in block.items()} | {
        "follow": 1.0,
        "strength": math.log(gross.sum() / 1e8),
        "count": math.log1p(len(gross)),
    }


def _scenarios(history: pd.DataFrame, films: pd.DataFrame, prior: pd.DataFrame) -> pd.DataFrame:
    proxy = history.set_index("qid")
    if set(films.qid) & set(history.qid) or set(prior.qid) != set(films.qid):
        raise ValueError("Expected separate films and complete prior links")
    if prior.prior_id.isna().any() or prior.prior_id.isin(films.qid).any():
        raise ValueError("Invalid predecessor identity")
    prior = prior.assign(release=pd.to_datetime(prior.release, format="%Y-%m-%d"))
    amounts = prior[["budget_usd", "worldwide_usd"]]
    if (
        prior.release.isna().any()
        or (amounts.fillna(1) <= 0).any().any()
        or not np.isfinite(amounts.fillna(1)).all().all()
    ):
        raise ValueError("Expected dated predecessors and positive amounts or blanks")
    if amounts[prior.release.dt.year > ITERATION_END_YEAR].notna().any().any():
        raise ValueError("Later predecessors can supply dates only")
    output = []
    for film in films.to_dict("records"):
        day = pd.Timestamp(film.pop("release"))
        as_of = pd.Timestamp(film.pop("as_of"))
        budget = float(film.pop("budget_usd"))
        links = prior.loc[prior.qid.eq(film.pop("qid"))]
        donor = film.pop("proxy_qid")
        if donor not in proxy.index or donor not in set(links.prior_id):
            raise ValueError("Expected a historical collaborator proxy from this series")
        if not (
            day.year > 2026
            and as_of.year > ITERATION_END_YEAR
            and as_of < day
            and links.release.max() <= as_of
        ):
            raise ValueError("Expected an upcoming release and already released predecessors")
        if not math.isfinite(budget) or budget < 10e6:
            raise ValueError("Expected a commercial budget scenario")
        cost = math.log(budget / 40e6)
        month = day.month * math.pi / 6
        features = proxy.loc[
            donor, ["P161", "P272", "P57", *PEOPLE, *[k for k in TRACK + AUX if k not in SERIES]]
        ].to_dict()
        features.update(film)
        features.update(series_features(links, day.year))
        features.update(
            year=day.year,
            logb=cost,
            missing=0,
            low=0,
            high=max(cost - math.log(2), 0),
            summer=int(5 <= day.month <= 7),
            winter=int(day.month >= 11),
            new_budget_cheap=0,
            new_mth_sin=math.sin(month),
            new_mth_cos=math.cos(month),
        )
        output.append(features)
    return pd.DataFrame(output)


def _prior(frame: pd.DataFrame) -> Array:
    anchor = np.log(1e8) + 0.82 * frame.logb - 1.6 * frame.missing
    delta = (frame.logb + np.log(40 / 25) - frame.new_series_budget_latest).clip(-1.6, 1.6)
    delta = delta.where((frame.new_series_budget_n > 0) & (frame.missing == 0), 0)
    relevance = np.exp(-frame.new_series_years_since.clip(lower=2) / 15) * (
        frame.new_series_gross_n > 0
    )
    previous = (
        0.75 * frame.new_series_gross_latest
        + 0.25 * frame.new_series_gross_typ
        + np.log(25e6)
        + 0.4 * delta
    )
    series = (previous - anchor).clip(-2.2, 2.2) * relevance
    scale = frame[[f"new_{p}_gross_typ" for p in ROLES if p != "series"]].mean(axis=1) - 0.5
    collaborators = frame.missing * (np.log(25e6) + scale - anchor).clip(-2, 2)
    return (anchor + 0.75 * series + 0.7 * collaborators * (1 - relevance)).to_numpy(float)


def _kernel(frame: pd.DataFrame, n: int) -> Array:
    """Compare every film only to training rows, scaling from the first n rows."""

    def standard(columns: list[str]) -> Array:
        a = frame[columns].to_numpy(float)
        z = (a - a[:n].mean(axis=0)) / a[:n].std(axis=0).clip(0.30)
        return z.clip(-3, 3) / math.sqrt(len(columns))

    def dot(z: Array) -> Array:
        return z @ z[:n].T

    def radial(z: Array) -> Array:
        d = cdist(z, z[:n], "euclidean") * 1.65
        return np.asarray((1 + d) * np.exp(-d), dtype=np.float64)

    core = standard([k for k in BASE if k not in {"missrt", "summer", "winter"}])
    money = np.column_stack([frame.logb.clip(-4, 3) / 1.5, frame.missing * 1.6])
    pairs = radial(np.column_stack([money, frame.country_us, frame.eng]))
    series = standard([*SERIES, "follow", "strength", "count"])
    credits = standard([k for k in TRACK + AUX if k not in SERIES] + PEOPLE)
    market = standard(
        [k for k in MARKET if not k.startswith("new_imdb_")]
        + ["winter", "summer", "eng", "country_us"]
    )
    genre = standard(GENRES + [k for k in MARKET if k.startswith("new_imdb_")])
    base = 4 + dot(money) + radial(money) + 0.5 * dot(core) + 0.3 * radial(core)
    context = (
        0.45 * dot(credits)
        + 0.5 * radial(credits)
        + 0.3 * dot(series)
        + 0.35 * radial(series)
        + 0.16 * dot(market)
        + 0.15 * dot(genre)
        + 0.15 * radial(genre)
    )
    return base + context * (0.45 + 0.55 * pairs)


def predict_log(
    frame: pd.DataFrame, history: pd.DataFrame, *, trees: int = 419, penalty_scale: float = 1.0
) -> Array:
    """Fit on the history prefix. Annual replays use their archived hyperparameters."""
    refuse_confirmation_years(int(history.year.max()))
    n = len(history)
    y = to_log_target(history.gross_usd.to_numpy(float))
    small = history.gross_usd.le(5e6)
    large = history.missing.eq(0) & history.logb.ge(math.log(0.25) - 1e-10)
    prior = _prior(frame)
    kernel = _kernel(frame, n)
    quality = np.where(large, np.where(history.follow, 2.0, 1.0), 0.45)
    weights = np.where(small, 0.45, 1.0) * quality**0.6
    penalty = penalty_scale / weights
    alpha = np.zeros(n)
    for _ in range(4):
        alpha = solve(kernel[:n] + np.diag(penalty), y - prior[:n], assume_a="pos")
        penalty = penalty_scale / (weights * np.minimum(1.0, 0.9 / (abs(penalty * alpha) + 1e-8)))
    smooth = prior[n:] + kernel[n:] @ alpha
    tree = XGBRegressor(
        n_estimators=trees,
        objective="reg:squarederror",
        learning_rate=0.055,
        subsample=0.85,
        colsample_bytree=0.78,
        min_child_weight=4,
        reg_lambda=4,
        max_depth=4,
        random_state=41,
        n_jobs=2,
        tree_method="hist",
        device="cpu",
    )
    values = frame.to_numpy(dtype=np.float32)
    tree.fit(values[:n], y, sample_weight=np.where(small, 0.32, 1.0))
    correction = np.clip(
        0.55 * (to_log_target(history.gross_usd) - history.anchor).mean(), -0.55, 0.55
    )
    return 0.75 * smooth + 0.25 * tree.predict(values[n:]).astype(float) + correction


def forecast_early(history: pd.DataFrame, films: pd.DataFrame, prior: pd.DataFrame) -> pd.DataFrame:
    """Fit the frozen early recipe on development data, then score unlabeled scenarios."""
    for rows, columns, ids in [
        (history, HISTORY, ["qid"]),
        (films, SCENARIOS, ["qid"]),
        (prior, PREVIOUS, ["qid", "prior_id"]),
    ]:
        if (
            rows.empty
            or sorted(rows.columns) != sorted(columns)
            or rows.qid.isna().any()
            or rows.duplicated(ids).any()
        ):
            raise ValueError("Invalid early forecast schema or duplicate IDs")
    if not np.isfinite(history.year).all() or not history.year.mod(1).eq(0).all():
        raise ValueError("Invalid training year")
    refuse_confirmation_years(int(history.year.max()))
    if (
        not np.isfinite(history.gross_usd).all()
        or (history.gross_usd <= 0).any()
        or history.anchor.dropna().empty
        or not np.isfinite(history.anchor.dropna()).all()
    ):
        raise ValueError("Invalid historical outcomes or calibration anchors")
    future = _scenarios(history, films, prior)
    frame = pd.concat([history, future], ignore_index=True).assign(duration=110, missrt=1)[FEATURES]
    if not np.isfinite(frame.to_numpy(float)).all():
        raise ValueError("Missing or non-finite early features")
    usd = from_log_target(predict_log(frame, history))
    if not np.isfinite(usd).all() or (usd < 0).any():
        raise ValueError("Invalid early forecast")
    return pd.DataFrame({"qid": films.qid.to_numpy(), "forecast_usd": usd})
