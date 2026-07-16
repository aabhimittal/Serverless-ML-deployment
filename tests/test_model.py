"""Tests for the training and persistence layer."""

from __future__ import annotations

import pytest

from src import model
from src.config import FEATURE_NAMES


def test_train_reaches_reasonable_accuracy():
    result = model.train()
    # Iris + logistic regression should comfortably clear 0.85 on a hold-out set.
    assert result.accuracy >= 0.85
    assert result.n_train > result.n_test > 0


def test_save_and_load_roundtrip(tmp_path):
    result = model.train()
    path = tmp_path / "m.joblib"
    model.save(result.pipeline, path)
    assert path.exists()

    loaded = model.load(path)
    # Metadata survives serialisation.
    assert loaded.metadata_["feature_names"] == list(FEATURE_NAMES)
    # Predictions are identical after a round-trip.
    sample = [[5.1, 3.5, 1.4, 0.2]]
    assert list(loaded.predict(sample)) == list(result.pipeline.predict(sample))


def test_load_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        model.load(tmp_path / "does-not-exist.joblib")
