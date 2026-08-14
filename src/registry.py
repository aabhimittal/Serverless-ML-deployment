"""Model loading: thread-safe caching, optional S3 fetch, integrity checks.

Three production concerns are handled here that a bare ``joblib.load`` misses.

**1. Concurrent cold starts.** ``functools.lru_cache`` caches the *result* but
does not hold a lock while computing it. If two threads call it before either
finishes, both run the loader — deserialising a large model twice, doubling peak
memory at the worst possible moment (cold start, when you are closest to the
memory ceiling). Double-checked locking makes the load happen exactly once.

**2. Model provenance.** Loading a pickle is arbitrary code execution. If the
artifact comes from S3, an attacker who can write to that bucket owns your
runtime. ``MODEL_SHA256`` pins the exact expected artifact and the load is
refused on mismatch.

**3. Writable disk.** ``/tmp`` is the only writable path in Lambda (512 MB by
default) and it *persists across warm invocations*, so a downloaded model is
reused rather than re-fetched. The download is written to a temp file and
atomically renamed so a container that dies mid-download cannot leave a
truncated artifact that poisons every later invocation.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from . import config
from .observability import log
from .validation import ModelUnavailableError

_lock = threading.Lock()
_model: Any = None
_load_count = 0


def _sha256(path: Path) -> str:
    """Stream a file through SHA-256 (never read a model fully into memory twice)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ModelUnavailableError(f"MODEL_S3_URI must start with s3://, got {uri!r}.")
    remainder = uri[len("s3://") :]
    bucket, _, key = remainder.partition("/")
    if not bucket or not key:
        raise ModelUnavailableError(f"MODEL_S3_URI must be s3://bucket/key, got {uri!r}.")
    return bucket, key


def _download_from_s3(uri: str, destination: Path) -> Path:
    """Fetch the artifact from S3 into ``destination`` atomically.

    boto3 is imported lazily: it is present in the Lambda runtime but is not a
    declared dependency of this project, so local runs that never touch S3 do
    not need it installed.
    """
    try:
        import boto3
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ModelUnavailableError(
            "MODEL_S3_URI is set but boto3 is not installed."
        ) from exc

    bucket, key = _parse_s3_uri(uri)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Download to a sibling temp file, then rename. rename() is atomic within a
    # filesystem, so readers only ever observe a complete artifact.
    fd, tmp_name = tempfile.mkstemp(dir=str(destination.parent), suffix=".part")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        boto3.client("s3").download_file(bucket, key, str(tmp_path))
        shutil.move(str(tmp_path), str(destination))
    except Exception as exc:  # noqa: BLE001 - surface as a retryable 503
        tmp_path.unlink(missing_ok=True)
        raise ModelUnavailableError(f"Failed to download model from {uri}: {exc}") from exc
    return destination


def _verify_integrity(path: Path) -> None:
    expected = config.model_sha256()
    if not expected:
        return
    actual = _sha256(path)
    if actual != expected:
        raise ModelUnavailableError(
            "Model artifact failed integrity check: "
            f"expected sha256 {expected}, got {actual}. Refusing to load."
        )


def _resolve_artifact() -> Path:
    """Return a local path to the model artifact, downloading it if configured."""
    uri = config.model_s3_uri()
    if uri:
        # /tmp is the only writable location in Lambda and survives warm reuse.
        cache_path = Path(os.environ.get("MODEL_CACHE_DIR", "/tmp")) / "model.joblib"
        if not cache_path.exists():
            log("info", "Downloading model artifact", uri=uri, destination=str(cache_path))
            _download_from_s3(uri, cache_path)
        return cache_path
    return config.MODEL_PATH


def _load_artifact() -> Any:
    """Do the actual work of resolving, verifying, and deserialising the model."""
    from .model import load  # imported lazily to keep cold-start imports minimal

    path = _resolve_artifact()
    if not Path(path).exists():
        raise ModelUnavailableError(
            f"Model artifact not found at {path}. Run `python -m src.train` first."
        )
    _verify_integrity(Path(path))
    return load(path)


def get_model(force_reload: bool = False) -> Any:
    """Return the cached model, loading it at most once per container.

    Uses double-checked locking: the fast path (already loaded) takes no lock at
    all, so warm invocations pay nothing, while concurrent cold starts still
    load exactly once.
    """
    global _model, _load_count

    if _model is not None and not force_reload:
        return _model

    with _lock:
        # Re-check inside the lock: another thread may have loaded it while we
        # were blocked on acquiring the lock.
        if _model is None or force_reload:
            model = _load_artifact()
            _load_count += 1
            _model = model
    return _model


def reset() -> None:
    """Drop the cached model. Used by tests and by explicit reload endpoints."""
    global _model
    with _lock:
        _model = None


def load_count() -> int:
    """How many times the artifact has actually been deserialised (for tests)."""
    return _load_count


def model_metadata() -> dict[str, Any]:
    """Metadata of the currently-loaded model, or an empty dict if unavailable."""
    try:
        return dict(getattr(get_model(), "metadata_", {}))
    except Exception:  # noqa: BLE001 - metadata is best-effort
        return {}
