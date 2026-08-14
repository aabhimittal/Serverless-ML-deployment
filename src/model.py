"""Model training and persistence.

A deliberately small, dependency-light classifier (logistic regression on the
Iris dataset) so the focus stays on the *serverless deployment* mechanics rather
than the modelling. The model is a scikit-learn ``Pipeline`` (scaler + estimator)
so preprocessing travels with the estimator and cannot drift at serving time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__, config
from .config import FEATURE_NAMES, TARGET_NAMES
from .drift import compute_reference_stats


def _sklearn_version() -> str:
    """Record the training-time sklearn version.

    Unpickling a model built by a different sklearn version can warn or fail
    outright, so this is the first thing to check when a deploy starts throwing
    deserialisation errors.
    """
    import sklearn

    return str(sklearn.__version__)


@dataclass
class TrainResult:
    """Outcome of a training run, returned for logging and assertions in tests."""

    pipeline: Pipeline
    accuracy: float
    n_train: int
    n_test: int


def build_pipeline() -> Pipeline:
    """Construct the (untrained) preprocessing + estimator pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )


def train(test_size: float = 0.2, random_state: int = 42) -> TrainResult:
    """Train the classifier on the Iris dataset and report hold-out accuracy."""
    data = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=test_size,
        random_state=random_state,
        stratify=data.target,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    accuracy = float(pipeline.score(x_test, y_test))

    # Summarise the training distribution and ship it inside the artifact. The
    # serving path uses this to flag out-of-distribution inputs without ever
    # needing access to the training data. See src/drift.py.
    reference_stats = compute_reference_stats(x_train, FEATURE_NAMES)

    # Attach metadata so the serving layer can echo it back for observability.
    pipeline.metadata_ = {  # type: ignore[attr-defined]
        "model_version": __version__,
        "feature_names": list(FEATURE_NAMES),
        "target_names": list(TARGET_NAMES),
        "test_accuracy": accuracy,
        "n_train": int(len(x_train)),
        "trained_with_sklearn": _sklearn_version(),
        "reference_stats": reference_stats,
    }

    return TrainResult(
        pipeline=pipeline,
        accuracy=accuracy,
        n_train=len(x_train),
        n_test=len(x_test),
    )


def save(pipeline: Pipeline, path: Path | None = None) -> Path:
    """Serialise the trained pipeline to ``path`` (creating parent dirs)."""
    path = Path(path) if path is not None else config.MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load(path: Path | None = None) -> Pipeline:
    """Load a serialised pipeline. Raises ``FileNotFoundError`` if missing."""
    path = Path(path) if path is not None else config.MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python -m src.train` first."
        )
    return joblib.load(path)
