"""Model registry: concurrency, integrity, and failure handling.

The concurrency test here is the one that justifies replacing ``lru_cache``:
``lru_cache`` caches the *result* but holds no lock while computing it, so
simultaneous first-callers each run the loader. Deserialising a large model N
times at once doubles-or-worse peak memory at exactly the moment a cold-starting
container is closest to its memory ceiling.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import pytest

from src import config, registry
from src.validation import ModelUnavailableError


def test_model_is_loaded_exactly_once_under_concurrency():
    registry.reset()
    before = registry.load_count()

    barrier = threading.Barrier(16)
    errors: list[BaseException] = []

    def worker():
        try:
            barrier.wait(timeout=10)  # maximise the chance of a real race
            registry.get_model()
        except BaseException as exc:  # noqa: BLE001 - surfaced via assertion below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, f"threads raised: {errors}"
    assert registry.load_count() - before == 1


def test_concurrent_callers_all_receive_the_same_instance():
    registry.reset()
    results: list[object] = []
    lock = threading.Lock()

    def worker():
        model = registry.get_model()
        with lock:
            results.append(model)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert len(results) == 8
    assert all(m is results[0] for m in results)


def test_warm_path_does_not_reload():
    registry.reset()
    registry.get_model()
    count_after_first = registry.load_count()
    for _ in range(20):
        registry.get_model()
    assert registry.load_count() == count_after_first


def test_force_reload_bypasses_the_cache():
    registry.reset()
    registry.get_model()
    before = registry.load_count()
    registry.get_model(force_reload=True)
    assert registry.load_count() == before + 1


def test_reset_forces_a_fresh_load():
    registry.get_model()
    before = registry.load_count()
    registry.reset()
    registry.get_model()
    assert registry.load_count() == before + 1


# --------------------------------------------------------------------------- #
# Integrity verification
# --------------------------------------------------------------------------- #
def test_matching_checksum_allows_load():
    digest = hashlib.sha256(Path(config.MODEL_PATH).read_bytes()).hexdigest()
    os.environ["MODEL_SHA256"] = digest
    registry.reset()
    assert registry.get_model() is not None


def test_checksum_mismatch_refuses_to_load():
    """Loading a pickle is code execution; a wrong artifact must never run."""
    os.environ["MODEL_SHA256"] = "0" * 64
    registry.reset()
    with pytest.raises(ModelUnavailableError, match="integrity check"):
        registry.get_model()


def test_checksum_is_case_insensitive():
    digest = hashlib.sha256(Path(config.MODEL_PATH).read_bytes()).hexdigest()
    os.environ["MODEL_SHA256"] = digest.upper()
    registry.reset()
    assert registry.get_model() is not None


# --------------------------------------------------------------------------- #
# Missing / broken artifacts
# --------------------------------------------------------------------------- #
def test_missing_artifact_raises_model_unavailable(tmp_path):
    config.MODEL_PATH = tmp_path / "nope.joblib"
    registry.reset()
    with pytest.raises(ModelUnavailableError, match="not found"):
        registry.get_model()


def test_failed_load_is_not_cached(tmp_path):
    """A transient failure must not poison the container for its whole life."""
    missing = tmp_path / "missing.joblib"
    good = config.MODEL_PATH

    config.MODEL_PATH = missing
    registry.reset()
    with pytest.raises(ModelUnavailableError):
        registry.get_model()

    # Artifact becomes available: the next call must succeed, not replay the error.
    config.MODEL_PATH = good
    assert registry.get_model() is not None


def test_model_metadata_is_best_effort(tmp_path):
    config.MODEL_PATH = tmp_path / "gone.joblib"
    registry.reset()
    assert registry.model_metadata() == {}


# --------------------------------------------------------------------------- #
# S3 URI parsing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("uri", ["http://bucket/key", "bucket/key", "s3://", "s3://bucket", "s3:///key"])
def test_invalid_s3_uris_rejected(uri):
    with pytest.raises(ModelUnavailableError):
        registry._parse_s3_uri(uri)


def test_valid_s3_uri_parsed():
    bucket, key = registry._parse_s3_uri("s3://my-bucket/models/v3/model.joblib")
    assert bucket == "my-bucket"
    assert key == "models/v3/model.joblib"
