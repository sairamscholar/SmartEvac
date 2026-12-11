"""SmartEvac integration entry point: detect_sensor_anomaly().

Scope: flags UNUSUAL COMBINATIONS of readings. It does NOT classify hazard level and
does NOT decide a sensor is faulty. Missing/stale/frozen/invalid checks stay in the
existing SmartEvac layer; the range guard here only stops the model scoring garbage.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from .config import FEATURES, MODEL_PATH, SCORABLE_RANGES

_HERE = Path(__file__).parent
EXPLAIN_Z = 3.0  # a feature is "deviating" if >3 robust std devs from the normal median
_REQUIRED_ARTIFACT_KEYS = (
    "model",
    "threshold",
    "extreme_bounds",
    "baseline_median",
    "baseline_scale",
)


def _check_metadata_sklearn_version(artifact_path: Path) -> None:
    """Verify sibling model_info.json version before invoking pickle/joblib."""
    info_path = artifact_path.parent / "model_info.json"
    if not info_path.exists():
        return
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    expected_version = info.get("sklearn_version")
    if isinstance(expected_version, str) and expected_version != sklearn.__version__:
        raise RuntimeError(
            f"Incompatible scikit-learn version: artifact built with {expected_version!r}, "
            f"runtime has {sklearn.__version__!r}"
        )


@lru_cache(maxsize=1)
def load_artifact(path: str | Path = MODEL_PATH) -> dict:
    """Lazily load and cache the Member 1 artifact, verifying sklearn compatibility."""
    candidate = Path(path)
    artifact_path = candidate if candidate.is_absolute() else _HERE / candidate
    if not artifact_path.exists():
        raise FileNotFoundError(f"Anomaly model artifact not found: {artifact_path}")
    _check_metadata_sklearn_version(artifact_path)
    artifact = joblib.load(artifact_path)
    if not isinstance(artifact, dict):
        raise ValueError("Anomaly model artifact must be a mapping")
    missing = [key for key in _REQUIRED_ARTIFACT_KEYS if key not in artifact]
    if missing:
        raise ValueError(f"Anomaly model artifact missing keys: {', '.join(missing)}")
    artifact_sklearn = artifact.get("sklearn_version")
    if artifact_sklearn != sklearn.__version__:
        raise RuntimeError(
            f"Incompatible scikit-learn version: artifact built with {artifact_sklearn!r}, "
            f"runtime has {sklearn.__version__!r}"
        )
    if not hasattr(artifact["model"], "score_samples"):
        raise ValueError("Anomaly model object does not implement score_samples()")
    return artifact


def _result(reading, **kw):
    base = {"sensor_id": reading.get("sensor_id"), "room_id": reading.get("room_id"),
            "timestamp": reading.get("timestamp"), "is_anomalous": None,
            "anomaly_score": None, "threshold": None, "status": None,
            "detected_by": None, "deviating_features": [], "pattern": None, "explanation": ""}
    base.update(kw)
    return base


def detect_sensor_anomaly(reading: dict, artifact: dict | None = None) -> dict:
    """Score one SmartEvac reading for unusual sensor-value patterns.

    Input: dict with sensor_id, room_id, timestamp, temperature, humidity, smoke,
           air_quality (id/room/timestamp are passed through, not used by the model).

    Returns dict:
      is_anomalous    bool | None   (None = not scored)
      anomaly_score   float | None  higher = more unusual; compare with `threshold`
      threshold       float | None  score above which a reading is flagged
      detected_by     "isolation_forest" (unusual combination) and/or "range_extreme"
                      (a single value far outside its normal range)
      status          "normal" | "anomalous" | "not_scored"
      deviating_features  list of {feature, value, robust_z} sorted by |z|
      pattern         "single_feature" | "multi_feature" | None  (hint only)
      explanation     plain-language text

    An anomaly means "unusual versus normal training behaviour". It may be a real
    emergency OR a sensor problem; this function does not decide which.
    """
    art = load_artifact() if artifact is None else artifact
    vals, problems = {}, []
    for f in FEATURES:
        v = reading.get(f)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            problems.append(f"{f} missing/non-numeric")
            continue
        lo, hi = SCORABLE_RANGES[f]
        if not lo <= v <= hi:
            problems.append(f"{f}={v} outside scorable range [{lo}, {hi}]")
        vals[f] = float(v)
    if problems:
        return _result(reading, status="not_scored",
                       explanation="Not scored (" + "; ".join(problems) +
                       "). Handle via the existing missing/invalid-reading checks.")

    row = pd.DataFrame([vals])[FEATURES]
    score = float(-art["model"].score_samples(row)[0])
    if_flag = score > art["threshold"]
    extreme = [f for f in FEATURES
               if not art["extreme_bounds"][f][0] <= vals[f] <= art["extreme_bounds"][f][1]]
    flagged = if_flag or bool(extreme)
    source = "+".join(s for s, on in (("isolation_forest", if_flag), ("range_extreme", bool(extreme))) if on)

    dev = []
    for f in FEATURES:
        z = (vals[f] - art["baseline_median"][f]) / max(art["baseline_scale"][f], 1e-9)
        if abs(z) > EXPLAIN_Z or f in extreme:
            dev.append({"feature": f, "value": vals[f], "robust_z": round(z, 1)})
    dev.sort(key=lambda d: -abs(d["robust_z"]))

    if not flagged:
        return _result(reading, is_anomalous=False, anomaly_score=round(score, 4),
                       threshold=round(art["threshold"], 4), status="normal",
                       explanation="Reading is consistent with normal training patterns.")

    if len(dev) >= 2:
        pattern = "multi_feature"
        why = "Several features are unusual together (" + ", ".join(d["feature"] for d in dev) + \
              "); this is consistent with a real event but could also be a shared fault."
    elif len(dev) == 1:
        pattern = "single_feature"
        why = f"Only {dev[0]['feature']} is far from normal while others look normal; " \
              "could be a localized event or a faulty sensor."
    else:
        pattern = None
        why = "No single value is extreme, but the combination of values is unusual."
    return _result(reading, is_anomalous=True, anomaly_score=round(score, 4),
                   threshold=round(art["threshold"], 4), status="anomalous",
                   detected_by=source, deviating_features=dev, pattern=pattern,
                   explanation=why + " Not a hazard level and not proof of sensor failure.")
