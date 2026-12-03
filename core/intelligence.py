"""Experimental hazard, anomaly, and sensor reliability assessments."""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Protocol

import numpy as np
from sklearn.ensemble import IsolationForest

from config import (
    FROZEN_READING_REPEAT_COUNT,
    HAZARD_THRESHOLDS,
    SENSOR_RELIABILITY_RANGES,
    SENSOR_STALE_AFTER_SECONDS,
)
from core.data import SensorReading, validate_sensor_reading_result

HazardLevel = Literal["LOW", "MEDIUM", "HIGH"]
AnomalyStatus = Literal["NORMAL", "ANOMALOUS", "NOT_ASSESSED"]
ReliabilityStatus = Literal["RELIABLE", "UNRELIABLE", "UNAVAILABLE"]
_FEATURE_FIELDS = ("smoke", "air_quality", "temperature", "humidity")


@dataclass(frozen=True)
class HazardClassification:
    """Hazard result independent of anomaly and sensor-reliability results."""

    location_id: str | None
    hazard_level: HazardLevel
    reason: str
    timestamp: str | None


@dataclass(frozen=True)
class AnomalyResult:
    """Statistical anomaly result; anomalous readings are not necessarily faults."""

    status: AnomalyStatus
    reason: str
    score: float | None = None


@dataclass(frozen=True)
class SensorReliabilityResult:
    """Deterministic data-quality checks for a sensor reading."""

    status: ReliabilityStatus
    issues: tuple[str, ...]


@dataclass(frozen=True)
class IntelligenceOutput:
    """Source-independent intelligence fields for one configured sensor location."""

    location_id: str
    hazard_level: HazardLevel
    hazard_reason: str
    anomaly_status: AnomalyStatus
    sensor_reliability: SensorReliabilityResult
    timestamp: str | None
    data_available: bool
    sensor_id: str
    anomaly_reason: str


class AnomalyDetector(Protocol):
    """Interface for statistical anomaly assessment."""

    def assess(self, reading: Mapping[str, object] | None) -> AnomalyResult:
        """Return anomaly status and an explanation for a reading."""
        ...


def classify_hazard(
    reading: Mapping[str, object],
    *,
    location_id: str | None = None,
    thresholds: Mapping[str, float] | None = None,
    sensor_registry: Mapping[str, str] | None = None,
) -> HazardClassification:
    """Classify environmental readings using configurable demo thresholds.

    Incomplete or invalid readings produce HIGH as a conservative unknown-state
    classification; this does not assert that a hazard has been observed.
    """
    configured_thresholds = (
        HAZARD_THRESHOLDS if thresholds is None else thresholds
    )
    _validate_hazard_thresholds(configured_thresholds)

    if not isinstance(reading, Mapping):
        reading = {}
    resolved_location = location_id
    if resolved_location is None:
        candidate_location = reading.get("room_id", reading.get("location_id"))
        if isinstance(candidate_location, str) and candidate_location.strip():
            resolved_location = candidate_location

    timestamp = _valid_timestamp(reading.get("timestamp"))
    validation = validate_sensor_reading_result(reading, sensor_registry)
    if not validation.valid:
        reason = (
            f"Invalid or missing sensor data ({validation.error}); conservatively "
            "classified HIGH because environmental hazard cannot be ruled out."
        )
        return HazardClassification(
            location_id=resolved_location,
            hazard_level="HIGH",
            reason=reason,
            timestamp=timestamp,
        )

    values = {field: float(reading[field]) for field in ("smoke", "air_quality", "temperature")}
    invalid_ranges = [
        f"{field} is outside its configured demonstration range"
        for field, value in values.items()
        if not _within_configured_range(field, value, SENSOR_RELIABILITY_RANGES)
    ]
    if invalid_ranges:
        return HazardClassification(
            location_id=resolved_location,
            hazard_level="HIGH",
            reason=(
                f"{'; '.join(invalid_ranges)}; conservatively classified HIGH "
                "because the measurement is not trustworthy."
            ),
            timestamp=timestamp,
        )

    signal_names = {
        "smoke": "smoke",
        "air_quality": "air quality",
        "temperature": "temperature",
    }
    medium_signals = [
        field
        for field in signal_names
        if values[field] >= configured_thresholds[f"{field}_medium"]
    ]
    high_signals = [
        field
        for field in signal_names
        if values[field] >= configured_thresholds[f"{field}_high"]
    ]
    if high_signals:
        hazard_level: HazardLevel = "HIGH"
        reason = "High demonstration threshold reached for " + ", ".join(
            f"{signal_names[field]} ({values[field]:g})" for field in high_signals
        ) + "."
    elif len(medium_signals) >= configured_thresholds[
        "combined_medium_signals_for_high"
    ]:
        hazard_level = "HIGH"
        reason = (
            "Combined elevated readings reached the configured HIGH rule for "
            + ", ".join(signal_names[field] for field in medium_signals)
            + "."
        )
    elif medium_signals:
        hazard_level = "MEDIUM"
        reason = "Medium demonstration threshold reached for " + ", ".join(
            f"{signal_names[field]} ({values[field]:g})"
            for field in medium_signals
        ) + "."
    else:
        hazard_level = "LOW"
        reason = (
            "All available environmental readings are below the configured "
            "medium demonstration thresholds."
        )

    if timestamp is None:
        reason += " The timestamp is missing or invalid, so data freshness is unknown."
    return HazardClassification(
        location_id=resolved_location,
        hazard_level=hazard_level,
        reason=reason,
        timestamp=timestamp,
    )


def generate_demo_normal_training_data(
    sample_count: int = 256,
    random_state: int = 42,
) -> list[dict[str, object]]:
    """Build reproducible synthetic normal examples for Isolation Forest training."""
    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise ValueError("sample_count must be an integer")
    if sample_count < 2:
        raise ValueError("sample_count must be at least 2")
    random = np.random.default_rng(random_state)
    samples = np.column_stack(
        (
            np.maximum(random.normal(8.0, 2.0, sample_count), 0.0),
            np.maximum(random.normal(65.0, 12.0, sample_count), 0.0),
            random.normal(22.0, 2.0, sample_count),
            np.clip(random.normal(45.0, 6.0, sample_count), 0.0, 100.0),
        )
    )
    return [
        {
            "sensor_id": "DEMO-TRAINING",
            "room_id": "DEMO",
            **dict(zip(_FEATURE_FIELDS, sample, strict=True)),
            "timestamp": "2026-01-01T00:00:00+00:00",
        }
        for sample in samples
    ]


class IsolationForestAnomalyDetector:
    """Isolation Forest trained on uncalibrated synthetic normal examples."""

    def __init__(
        self,
        training_readings: Iterable[Mapping[str, object]] | None = None,
        *,
        random_state: int = 42,
        contamination: float = 0.03,
        min_training_samples: int = 20,
    ) -> None:
        if not 0 < contamination <= 0.5:
            raise ValueError("contamination must be greater than 0 and at most 0.5")
        if min_training_samples < 2:
            raise ValueError("min_training_samples must be at least 2")
        self.random_state = random_state
        self.contamination = contamination
        self.min_training_samples = min_training_samples
        self.model: IsolationForest | None = None
        self.training_error: str | None = None
        self.fit(
            generate_demo_normal_training_data(random_state=random_state)
            if training_readings is None
            else training_readings
        )

    def fit(self, training_readings: Iterable[Mapping[str, object]]) -> bool:
        """Fit the model, recording expected data/model errors without crashing."""
        feature_rows: list[list[float]] = []
        for index, reading in enumerate(training_readings):
            features, error = _extract_features(reading)
            if error is not None:
                self.training_error = f"Training reading {index}: {error}"
                self.model = None
                return False
            feature_rows.append(features)
        if len(feature_rows) < self.min_training_samples:
            self.training_error = (
                f"At least {self.min_training_samples} valid training readings are "
                f"required; received {len(feature_rows)}."
            )
            self.model = None
            return False
        try:
            self.model = IsolationForest(
                n_estimators=100,
                contamination=self.contamination,
                random_state=self.random_state,
                n_jobs=1,
            ).fit(np.asarray(feature_rows, dtype=float))
        except (ValueError, RuntimeError) as error:
            self.model = None
            self.training_error = f"Isolation Forest training failed: {error}"
            return False
        self.training_error = None
        return True

    def assess(self, reading: Mapping[str, object] | None) -> AnomalyResult:
        """Return an anomaly result without equating unusual values with faults."""
        if reading is None:
            return AnomalyResult(
                "NOT_ASSESSED",
                "No reading is available for statistical assessment.",
            )
        features, error = _extract_features(reading)
        if error is not None:
            return AnomalyResult(
                "NOT_ASSESSED",
                f"Reading not assessed because {error}.",
            )
        if self.model is None:
            reason = self.training_error or "The anomaly model is not trained."
            return AnomalyResult("NOT_ASSESSED", reason)
        try:
            score = float(self.model.decision_function([features])[0])
            prediction = int(self.model.predict([features])[0])
        except (ValueError, RuntimeError) as error:
            return AnomalyResult(
                "NOT_ASSESSED",
                f"Isolation Forest assessment failed: {error}",
            )
        if prediction == -1:
            return AnomalyResult(
                "ANOMALOUS",
                "Statistically unusual relative to the synthetic demonstration "
                "training data; this does not establish sensor malfunction.",
                score,
            )
        return AnomalyResult(
            "NORMAL",
            "Within the learned synthetic demonstration distribution; this is "
            "not a hazard assessment.",
            score,
        )


def assess_sensor_reliability(
    reading: Mapping[str, object] | None,
    *,
    previous_readings: Sequence[Mapping[str, object]] = (),
    now: datetime | None = None,
    sensor_registry: Mapping[str, str] | None = None,
    value_ranges: Mapping[str, tuple[float, float]] | None = None,
    stale_after_seconds: int | None = None,
    frozen_repeat_count: int | None = None,
) -> SensorReliabilityResult:
    """Check completeness, configured ranges, age, and repeated frozen values."""
    if reading is None:
        return SensorReliabilityResult(
            "UNAVAILABLE",
            ("No current sensor reading is available.",),
        )
    current_time = datetime.now(timezone.utc) if now is None else now
    if current_time.tzinfo is None or current_time.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    max_age = (
        SENSOR_STALE_AFTER_SECONDS
        if stale_after_seconds is None
        else stale_after_seconds
    )
    repeat_count = (
        FROZEN_READING_REPEAT_COUNT
        if frozen_repeat_count is None
        else frozen_repeat_count
    )
    if max_age < 0:
        raise ValueError("stale_after_seconds cannot be negative")
    if repeat_count < 2:
        raise ValueError("frozen_repeat_count must be at least 2")
    configured_ranges = (
        SENSOR_RELIABILITY_RANGES if value_ranges is None else value_ranges
    )

    issues: list[str] = []
    validation = validate_sensor_reading_result(reading, sensor_registry)
    if not validation.valid and validation.error is not None:
        issues.append(validation.error)

    for field, (minimum, maximum) in configured_ranges.items():
        value = reading.get(field)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and not minimum <= value <= maximum
        ):
            issues.append(
                f"{field} is outside the configured demonstration range "
                f"({minimum:g} to {maximum:g})."
            )

    timestamp = _valid_timestamp(reading.get("timestamp"))
    if timestamp is not None:
        reading_time = datetime.fromisoformat(timestamp).astimezone(timezone.utc)
        age_seconds = (current_time.astimezone(timezone.utc) - reading_time).total_seconds()
        if age_seconds < 0:
            issues.append("Reading timestamp is in the future.")
        elif age_seconds > max_age:
            issues.append(f"Reading is stale ({age_seconds:.0f} seconds old).")

    repeated = [*previous_readings, reading][-repeat_count:]
    if len(repeated) == repeat_count and all(
        validate_sensor_reading_result(item, sensor_registry).valid
        for item in repeated
    ):
        feature_rows = [_extract_features(item)[0] for item in repeated]
        timestamps = [item["timestamp"] for item in repeated]
        if (
            all(row == feature_rows[0] for row in feature_rows[1:])
            and len(set(timestamps)) == repeat_count
        ):
            issues.append(
                f"All readings repeat the same values across {repeat_count} "
                "distinct timestamps."
            )

    status: ReliabilityStatus = "UNRELIABLE" if issues else "RELIABLE"
    return SensorReliabilityResult(status=status, issues=tuple(issues))


def build_intelligence_outputs(
    sensor_registry: Mapping[str, str],
    latest_readings: Mapping[str, Mapping[str, object]],
    anomaly_detector: AnomalyDetector,
    *,
    reading_history: Mapping[str, Sequence[Mapping[str, object]]] | None = None,
    now: datetime | None = None,
    thresholds: Mapping[str, float] | None = None,
) -> list[IntelligenceOutput]:
    """Combine independent assessments into one output per configured sensor."""
    histories = {} if reading_history is None else reading_history
    outputs: list[IntelligenceOutput] = []
    for sensor_id, location_id in sorted(sensor_registry.items()):
        reading = latest_readings.get(sensor_id)
        hazard = classify_hazard(
            {} if reading is None else reading,
            location_id=location_id,
            thresholds=thresholds,
            sensor_registry=sensor_registry,
        )
        anomaly = anomaly_detector.assess(reading)
        reliability = assess_sensor_reliability(
            reading,
            previous_readings=histories.get(sensor_id, ()),
            now=now,
            sensor_registry=sensor_registry,
        )
        validation = (
            validate_sensor_reading_result(reading, sensor_registry)
            if reading is not None
            else None
        )
        outputs.append(
            IntelligenceOutput(
                location_id=location_id,
                hazard_level=hazard.hazard_level,
                hazard_reason=hazard.reason,
                anomaly_status=anomaly.status,
                sensor_reliability=reliability,
                timestamp=hazard.timestamp,
                data_available=validation is not None and validation.valid,
                sensor_id=sensor_id,
                anomaly_reason=anomaly.reason,
            )
        )
    return outputs


def _validate_hazard_thresholds(thresholds: Mapping[str, float]) -> None:
    required = (
        "smoke_medium",
        "smoke_high",
        "air_quality_medium",
        "air_quality_high",
        "temperature_medium",
        "temperature_high",
        "combined_medium_signals_for_high",
    )
    for name in required:
        value = thresholds.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"Hazard threshold {name} must be a finite number")
    for field in ("smoke", "air_quality", "temperature"):
        if thresholds[f"{field}_medium"] >= thresholds[f"{field}_high"]:
            raise ValueError(f"{field} medium threshold must be below its high threshold")
    combined_count = thresholds["combined_medium_signals_for_high"]
    if (
        not isinstance(combined_count, int)
        or combined_count < 2
        or combined_count > 3
    ):
        raise ValueError(
            "combined_medium_signals_for_high must be an integer from 2 to 3"
        )


def _within_configured_range(
    field: str,
    value: float,
    value_ranges: Mapping[str, tuple[float, float]],
) -> bool:
    limits = value_ranges.get(field)
    return limits is None or limits[0] <= value <= limits[1]


def _extract_features(
    reading: Mapping[str, object],
) -> tuple[list[float], str | None]:
    if not isinstance(reading, Mapping):
        return [], "the reading is not an object"
    features: list[float] = []
    for field in _FEATURE_FIELDS:
        value = reading.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [], f"{field} is missing or is not numeric"
        if not math.isfinite(value):
            return [], f"{field} is not finite"
        features.append(float(value))
    return features, None


def _valid_timestamp(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return value
