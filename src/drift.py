"""Input drift / out-of-distribution detection.

A classifier will happily return 99% confidence on an input that looks nothing
like anything it was trained on — that is the single most dangerous failure mode
of a deployed model, because it is silent. Nothing errors; you just get
confident nonsense.

The cheap, dependency-free defence is to record summary statistics of the
training distribution at train time, ship them inside the model artifact, and
compare each incoming feature value against them at serving time. Values many
standard deviations from the training mean are flagged.

This catches, in practice:
  * unit errors (millimetres sent where centimetres were expected),
  * upstream pipeline breakage (a column of zeros, a shifted column order),
  * genuine population drift accumulating over months.

It is intentionally *advisory*: requests are flagged, not rejected, because a
false positive that drops legitimate traffic is worse than a flagged prediction
the caller can choose to ignore. The `drift_detected` counter is emitted as a
CloudWatch metric so you can alarm on the *rate*, which is the real signal.
"""

from __future__ import annotations

from typing import Any

from . import config
from .config import FEATURE_NAMES

# Guard against a degenerate (constant) training feature producing div-by-zero
# or absurd z-scores.
_MIN_STD = 1e-9


def compute_reference_stats(x: Any, feature_names: tuple[str, ...] = FEATURE_NAMES) -> dict:
    """Summarise a training matrix into per-feature reference statistics.

    Stored in the model artifact so the serving path never needs the training
    data. Deliberately tiny (a few numbers per feature) so it costs nothing to
    ship and load.
    """
    import numpy as np

    array = np.asarray(x, dtype=float)
    stats: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(feature_names):
        column = array[:, idx]
        stats[name] = {
            "mean": float(np.mean(column)),
            "std": float(np.std(column)),
            "min": float(np.min(column)),
            "max": float(np.max(column)),
            "p01": float(np.percentile(column, 1)),
            "p99": float(np.percentile(column, 99)),
        }
    return stats


def score_instance(
    vector: list[float],
    reference: dict[str, dict[str, float]] | None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Compare one feature vector against the reference distribution.

    Returns a report with the maximum absolute z-score across features and the
    list of features that breached the threshold. If no reference statistics are
    available (e.g. a model trained before this feature existed), drift checking
    degrades gracefully to "not detected" rather than erroring.
    """
    if not reference:
        return {"drift_detected": False, "max_z_score": None, "flagged_features": []}

    limit = config.drift_z_threshold() if threshold is None else threshold

    flagged: list[dict[str, Any]] = []
    max_z = 0.0

    for name, value in zip(FEATURE_NAMES, vector, strict=True):
        stats = reference.get(name)
        if not stats:
            continue
        std = max(float(stats.get("std", 0.0)), _MIN_STD)
        mean = float(stats.get("mean", 0.0))
        z = abs(value - mean) / std
        max_z = max(max_z, z)
        if z > limit:
            flagged.append(
                {
                    "feature": name,
                    "value": value,
                    "z_score": round(z, 3),
                    "training_range": [stats.get("min"), stats.get("max")],
                }
            )

    return {
        "drift_detected": bool(flagged),
        "max_z_score": round(max_z, 3),
        "flagged_features": flagged,
    }


def summarise(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-instance drift reports into a batch-level summary."""
    drifted = [r for r in reports if r.get("drift_detected")]
    z_scores = [r["max_z_score"] for r in reports if r.get("max_z_score") is not None]
    return {
        "instances_flagged": len(drifted),
        "max_z_score": round(max(z_scores), 3) if z_scores else None,
    }
