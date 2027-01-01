"""Small synthetic ledger shared by fast tests and the isolated command drive."""

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from random import Random

from scripts.forecast_checkpoints import LEADS, MIN_PEERS


def snapshot(root: Path, opening: date, *, duplicate: bool = False, basis: str = "series") -> None:
    rng = Random(20261112)
    root.mkdir(exist_ok=True)
    film = {
        "qid": "Q1",
        "first": str(opening),
        "title": "Test film",
        "article": "Test film",
        "basis": basis,
        "baseline": 100,
        "combined": 115,
        "risk": 95,
    }
    created = datetime.combine(opening - timedelta(days=365), datetime.min.time(), UTC)
    pins = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in ("box_office/ml/demand_risk.py", "scripts/forecast_checkpoints.py")
    }
    start = {
        "created": created.isoformat(),
        "forecasts": [film] * (2 if duplicate else 1),
        "pins": pins,
    }
    pools = {
        str(k): [(rng.uniform(90, 110), rng.uniform(2, 3)) for _ in range(MIN_PEERS)] for k in LEADS
    }
    peers = {k: hashlib.sha256(json.dumps(v).encode()).hexdigest() for k, v in pools.items()}
    manifest = []
    for name, obj in [("start", start), ("peers", peers), ("pools", pools)]:
        path = root / f"{name}.json"
        data = json.dumps(obj, sort_keys=True).encode()
        path.write_bytes(data)
        manifest.append(f"{hashlib.sha256(data).hexdigest()}  {path.name}\n")
    (root / "inputs.sha256").write_text("".join(manifest))


if __name__ == "__main__":
    import sys

    dest = Path(sys.argv[1])
    dest.mkdir(parents=True)
    snapshot(dest, date(2010, 1, 1))
