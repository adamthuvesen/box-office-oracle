"""Small synthetic archive shared by the entry-point drive and timing tests."""

import sys
from pathlib import Path

import pandas as pd


def fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    history, dates, brands = [], [], []

    def add(key: str, day: str, series: str, gross: int) -> None:
        history.append(
            {
                "qid": key,
                "year": int(day[:4]),
                "gross_usd": gross * 1e6,
                "missing": 0,
                "logb": 0.0,
                "animation": 0,
                "new_imdb_animation": 0,
                "eng": 1,
            }
        )
        dates.append({"qid": key, "first_date": day, "lineage_id": series})
        brands.append({"qid": key, "brand": series})

    for i in range(22):
        add(f"a{i}", "1997-04-04", str(i), 100 + i)
        add(f"b{i}", "2003-05-01", str(i), 80 + i)
    add("spring", "2015-03-01", "0", 125)
    add("autumn", "2015-11-02", "0", 110)
    add("original", "2015-12-01", "", 150)
    return pd.DataFrame(history), pd.DataFrame(dates), pd.DataFrame(brands)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name, table in zip(
        ("early/history", "franchise/lineage", "strength/catalog"), fixture(), strict=True
    ):
        path = root / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
