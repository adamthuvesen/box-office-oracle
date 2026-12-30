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
    output = directory / "predictions.csv"
    with NamedTemporaryFile(mode="w", dir=directory, delete_on_close=False) as temp:
        predictions.to_csv(temp, index=False)
        temp.close()
        Path(temp.name).replace(output)
    print(f"Screened four-week forecast {'verified and ' if check else ''}written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Require parity before writing")
    try:
        run(DIRECTORY, check=parser.parse_args().check)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
