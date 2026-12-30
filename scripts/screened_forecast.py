"""Offline research entry point. The reference is used only for parity checks."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from box_office.ml.screened import forecast
from box_office.ml.target import to_log_target

DIRECTORY = Path(__file__).resolve().parents[1] / "docs/internal/screened"


def run(directory: Path, *, check: bool) -> None:
    inputs = directory / "inputs.csv"
    if not inputs.is_file():
        raise FileNotFoundError(f"Missing private snapshot {inputs}. See docs/screened-forecast.md")
    predictions = forecast(pd.read_csv(inputs))
    if check:
        reference = pd.read_csv(directory / "reference.csv")
        keys = ["qid", "year"]
        if not reference[keys].equals(predictions[keys]) or not np.allclose(
            to_log_target(predictions.forecast_usd), reference.peer, rtol=0, atol=1e-8
        ):
            raise ValueError("Screened forecast differs from the frozen reference")
    write_predictions(directory, predictions)


def run_early(directory: Path) -> None:
    from box_office.ml.early import forecast_early

    history = pd.read_csv(directory / "history.csv", float_precision="round_trip")
    films = pd.read_csv(directory / "films.csv", float_precision="round_trip")
    prior = pd.read_csv(directory / "predecessors.csv", float_precision="round_trip")
    write_predictions(directory, forecast_early(history, films, prior))


def write_predictions(directory: Path, predictions: pd.DataFrame) -> None:
    output = directory / "predictions.csv"
    with NamedTemporaryFile(mode="w", dir=directory, delete_on_close=False) as temp:
        predictions.to_csv(temp, index=False)
        temp.close()
        Path(temp.name).replace(output)
    print(f"Forecast written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--early",
        action="store_true",
        help="Fit without runtime and forecast early franchise scenarios",
    )
    modes.add_argument("--check", action="store_true", help="Require parity before writing")
    try:
        args = parser.parse_args()
        if args.early:
            run_early(DIRECTORY.with_name("early"))
        else:
            run(DIRECTORY, check=args.check)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
