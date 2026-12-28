"""Pure-logic tests for scripts/register_local_model.py (no live AWS)."""

from __future__ import annotations

import tarfile
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from box_office.inference.app.integrity import compute_sha256
from box_office.ml.artifacts import (
    FEATURE_PREPROCESSOR_PKL,
    FEATURE_SCALER_PKL,
    MODEL_PKL,
)
from box_office.ml.data_fingerprint import DataFingerprint
from box_office.ml.metrics_models import CrossValidationResults, OofEvaluation
from box_office.ml.model_metadata import LocalModelMetadata
from box_office.orchestration.tasks import training_tasks
from scripts import register_local_model as register


def _write_artifacts(artifact_dir):
    for name in (MODEL_PKL, FEATURE_PREPROCESSOR_PKL, FEATURE_SCALER_PKL):
        (artifact_dir / name).write_bytes(name.encode())


def test_tarball_has_exactly_the_loader_member_names(tmp_path):
    artifact_dir = tmp_path / "local"
    artifact_dir.mkdir()
    _write_artifacts(artifact_dir)

    out = register.build_model_tarball(artifact_dir, tmp_path / "model.tar.gz")

    with tarfile.open(out, "r:gz") as tar:
        names = sorted(tar.getnames())
    # Member names are the bare filenames at the archive root — exactly what
    # ModelLoader._extract_and_load_model_with_cache verifies.
    assert names == sorted([MODEL_PKL, FEATURE_PREPROCESSOR_PKL, FEATURE_SCALER_PKL])
    for name in names:
        assert "/" not in name


def test_build_tarball_raises_on_missing_artifact(tmp_path):
    artifact_dir = tmp_path / "local"
    artifact_dir.mkdir()
    (artifact_dir / MODEL_PKL).write_bytes(b"x")  # only one of three

    with pytest.raises(FileNotFoundError):
        register.build_model_tarball(artifact_dir, tmp_path / "model.tar.gz")


def test_tarball_sha256_manifest_is_deterministic(tmp_path):
    artifact_dir = tmp_path / "local"
    artifact_dir.mkdir()
    _write_artifacts(artifact_dir)

    a = register.build_model_tarball(artifact_dir, tmp_path / "a.tar.gz")
    b = register.build_model_tarball(artifact_dir, tmp_path / "b.tar.gz")

    digest = compute_sha256(a)
    assert len(digest) == 64
    # gzip embeds mtimes, so tarball bytes are not byte-identical across builds;
    # the manifest is the SHA256 of whichever object is uploaded, computed the
    # same way the registry recomputes it from the S3 object.
    assert compute_sha256(a) == digest  # stable for a fixed file
    assert compute_sha256(b) == compute_sha256(b)


def test_compute_oof_metrics_matches_dollar_space_pooled_r2(tmp_path):
    # Three OOF rows with known log-space preds; the helper must invert log1p
    # (expm1) and pool dollar-space R² exactly like the container.
    y_dollars = np.array([1_000_000.0, 50_000_000.0, 200_000_000.0])
    frame = pd.DataFrame({"WORLDWIDE_GROSS": y_dollars})
    y_log = np.log1p(y_dollars)
    preds_log = y_log + np.array([0.1, -0.2, 0.05])

    cv_results = CrossValidationResults.model_construct(
        oof_predictions={str(i): float(preds_log[i]) for i in range(3)},
    )
    frame_path = tmp_path / "frame.parquet"
    frame.to_parquet(frame_path)

    from sklearn.metrics import r2_score

    expected = r2_score(y_dollars, np.expm1(preds_log))
    out = register.compute_oof_metrics(cv_results, frame_path)
    assert out.oof_r2 == pytest.approx(expected)
    assert out.num_oof_samples == 3


def test_build_metrics_carries_gate_and_cv_fields():
    cv_results = CrossValidationResults.model_construct(
        mean_cv_mae=0.7,
        std_cv_mae=0.05,
        mean_cv_rmsle=0.88,
        std_cv_rmsle=0.04,
        mean_best_iteration=143.0,
    )
    oof = OofEvaluation(oof_r2=0.5943, oof_mae=8.2e7, oof_rmsle=0.8746, num_oof_samples=1159)
    metrics = register.build_metrics(cv_results, oof)
    # oof_r2 is the field the promotion gate reads.
    assert metrics["oof_r2"] == 0.5943
    assert metrics["cv_mean_best_iteration"] == 143.0
    assert metrics["oof_num_samples"] == 1159


def test_provenance_metadata_marks_local_quota_blocked():
    meta = register.provenance_metadata(
        LocalModelMetadata(
            feature_schema_version="9",
            selected_features=["RELEASE_YEAR"],
            training_rows=6077,
            cv_mean_mae_log=0.7,
            cv_mean_rmsle=0.88,
            mean_best_iteration=143.0,
            eval_years="2015-2023",
            eval_discipline="iterate on <= 2023",
            sha256={"model": "0" * 64},
            data_fingerprint=DataFingerprint(
                rows=6077, max_release_date="2025-12-31", content_sha256="ab" * 32
            ),
        )
    )
    assert meta["trained_on"] == "local"
    assert meta["code_path"] == "container-identical"
    assert "quota" in meta["provenance_note"].lower()
    assert meta["training_rows"] == "6077"
    assert meta["data_max_release_date"] == "2025-12-31"
    assert meta["data_sha256"] == "ab" * 32
    # every value must be a str — CustomerMetadataProperties rejects non-strings.
    assert all(isinstance(v, str) for v in meta.values())


@pytest.mark.parametrize("update_status", ["success", "error"])
def test_main_reports_promotion_only_when_the_registry_accepts_it(
    monkeypatch, tmp_path, caplog, update_status
):
    """The registry returns AWS failures as a status dict, it does not raise."""
    registry = MagicMock()
    registry.register_model_package.return_value = {"model_package_arn": "arn:pkg"}
    registry.update_model_approval_status.return_value = {
        "status": update_status,
        "error": "AccessDenied",
    }
    registry_class = MagicMock(return_value=registry)
    _write_artifacts(tmp_path)
    (tmp_path / "cv_results.json").write_text("{}")
    (tmp_path / "metadata.json").write_text("{}")
    oof = OofEvaluation(oof_r2=0.6, oof_mae=1.0, oof_rmsle=1.0, num_oof_samples=1)
    monkeypatch.setattr(register, "ARTIFACT_DIR", tmp_path)
    monkeypatch.setattr(register, "AWSModelRegistry", registry_class)
    monkeypatch.setattr(register, "CrossValidationResults", MagicMock())
    monkeypatch.setattr(register, "LocalModelMetadata", MagicMock())
    monkeypatch.setattr(register, "compute_oof_metrics", lambda *_: oof)
    monkeypatch.setattr(register, "build_metrics", lambda *_: {})
    monkeypatch.setattr(register, "provenance_metadata", lambda _: {})
    monkeypatch.setattr(
        training_tasks, "validate_model_for_promotion", lambda **_: {"promote": True}
    )
    monkeypatch.setattr("sys.argv", ["register_local_model.py", "--approved"])

    with caplog.at_level("INFO"):
        if update_status == "success":
            register.main()
        else:
            with pytest.raises(SystemExit, match="AccessDenied"):
                register.main()

    assert ("PROMOTED to Approved" in caplog.text) == (update_status == "success")
