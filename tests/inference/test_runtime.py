"""ModelRuntime keeps the loader's current model and the engine's artifacts in step."""

from pathlib import Path
from unittest.mock import MagicMock

import joblib
import pytest

from box_office.inference.app.predictor import PredictionEngine
from box_office.inference.app.runtime import ModelRuntime


def _point_loader_at(loader: MagicMock, arn: str, paths: dict[str, str], *, refreshed: bool):
    loader.refresh_model_if_needed.return_value = refreshed
    loader.get_current_model.return_value = (object(), {"ModelPackageArn": arn})
    loader.get_model_artifacts_paths.return_value = paths
    loader.get_data_fingerprint.return_value = None


def _write_artifacts(directory: Path) -> dict[str, str]:
    directory.mkdir()
    paths = {name: str(directory / f"{name}.pkl") for name in ("model", "preprocessor", "scaler")}
    for path in paths.values():
        joblib.dump(path, path)
    return paths


def test_failed_swap_never_serves_mixed_artifacts(tmp_path):
    old_paths = _write_artifacts(tmp_path / "old")
    new_paths = _write_artifacts(tmp_path / "new")
    loader = MagicMock()
    engine = PredictionEngine()
    runtime = ModelRuntime(loader, engine)

    _point_loader_at(loader, "arn:old", old_paths, refreshed=True)
    runtime.ensure_ready()

    Path(new_paths["scaler"]).write_bytes(b"not a pickle")
    _point_loader_at(loader, "arn:new", new_paths, refreshed=True)
    with pytest.raises(RuntimeError, match="Model loading failed"):
        runtime.ensure_ready()

    assert (engine.model, engine.scaler) == (old_paths["model"], old_paths["scaler"])
    info = engine.get_model_info()
    assert info is not None and info.model_id == "arn:old"

    # The loader's cache is valid again, but the engine still lacks the new model.
    loader.refresh_model_if_needed.return_value = False
    with pytest.raises(RuntimeError, match="Model loading failed"):
        runtime.ensure_ready()

    joblib.dump(new_paths["scaler"], new_paths["scaler"])
    runtime.ensure_ready()
    assert (engine.model, engine.scaler) == (new_paths["model"], new_paths["scaler"])
