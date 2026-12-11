"""Experimental hazard, anomaly, and sensor reliability assessments."""

import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal, Protocol

import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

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


_HAZARD_SEVERITY: dict[HazardLevel, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


@dataclass(frozen=True)
class HazardClassification:
    """Hazard result independent of anomaly and sensor-reliability results."""

    location_id: str | None
    hazard_level: HazardLevel
    reason: str
    timestamp: str | None
    classifier_name: str | None = None
    is_fallback: bool = False
    confidence: float | None = None


@dataclass(frozen=True)
class AnomalyResult:
    """Statistical anomaly result; anomalous readings are not necessarily faults."""

    status: AnomalyStatus
    reason: str
    score: float | None = None
    threshold: float | None = None
    detected_by: str | None = None
    pattern: str | None = None
    deviating_features: tuple[dict[str, object], ...] = ()
    detector_name: str | None = None
    is_fallback: bool = False


@dataclass(frozen=True)
class SensorReliabilityResult:
    """Deterministic data-quality checks for a sensor reading."""

    status: ReliabilityStatus
    issues: tuple[str, ...]


@dataclass(frozen=True)
class HazardModelEvaluation:
    """Held-out test metrics for the provisional ML hazard classifier."""

    accuracy: float
    macro_f1: float
    train_count: int
    test_count: int
    per_class_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion_matrix: dict[str, dict[str, int]] = field(default_factory=dict)
    dataset_note: str = (
        "Synthetic correlated demonstration dataset; not validated on physical fire experiments."
    )


@dataclass(frozen=True)
class ModelHealthStatus:
    """Operational lifecycle telemetry for an AI/ML model component."""

    component: str
    model_name: str
    model_version: str
    lifecycle_status: Literal["PRIMARY", "PROVISIONAL", "FALLBACK", "UNAVAILABLE"]
    last_success_at: str | None
    failure_reason: str | None
    last_latency_ms: float | None
    validation_note: str


@dataclass(frozen=True)
class AnomalyModelEvaluation:
    """Held-out evaluation metrics for the Isolation Forest anomaly detector."""

    normal_specificity: float
    anomaly_recall: float
    train_count: int
    test_count: int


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
    anomaly_score: float | None = None
    anomaly_threshold: float | None = None
    anomaly_detected_by: str | None = None
    anomaly_pattern: str | None = None
    anomaly_detector_name: str | None = None
    anomaly_is_fallback: bool = False
    hazard_classifier_name: str | None = None
    hazard_is_fallback: bool = False
    hazard_confidence: float | None = None


class HazardClassifier(Protocol):
    """Interface for environmental hazard classification."""

    def classify(
        self,
        reading: Mapping[str, object],
        *,
        location_id: str | None = None,
        sensor_registry: Mapping[str, str] | None = None,
    ) -> HazardClassification:
        """Return a hazard classification for a single sensor reading."""
        ...


class AnomalyDetector(Protocol):
    """Interface for statistical anomaly assessment."""

    def assess(self, reading: Mapping[str, object] | None) -> AnomalyResult:
        """Return anomaly status and an explanation for a reading."""
        ...


def generate_demo_hazard_training_data(
    sample_count: int = 900,
    random_state: int = 42,
) -> tuple[list[dict[str, object]], list[HazardLevel]]:
    """Build a synthetic demonstration dataset with correlated LOW/MEDIUM/HIGH examples.

    Values are illustrative synthetic combinations only and do not represent
    calibrated physical fire-safety measurements.
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise ValueError("sample_count must be an integer")
    if sample_count < 30:
        raise ValueError("sample_count must be at least 30")

    rng = np.random.default_rng(random_state)
    per_class = sample_count // 3
    remainder = sample_count - per_class * 3
    counts = {
        "LOW": per_class + (1 if remainder > 0 else 0),
        "MEDIUM": per_class + (1 if remainder > 1 else 0),
        "HIGH": per_class,
    }

    readings: list[dict[str, object]] = []
    labels: list[HazardLevel] = []

    def _append_samples(
        smoke_arr: np.ndarray,
        aq_arr: np.ndarray,
        temp_arr: np.ndarray,
        hum_arr: np.ndarray,
        label: HazardLevel,
    ) -> None:
        for s, aq, t, h in zip(smoke_arr, aq_arr, temp_arr, hum_arr, strict=True):
            readings.append(
                {
                    "sensor_id": "DEMO-HAZARD",
                    "room_id": "DEMO",
                    "smoke": float(np.clip(s, 0.0, 490.0)),
                    "air_quality": float(np.clip(aq, 0.0, 990.0)),
                    "temperature": float(np.clip(t, -20.0, 140.0)),
                    "humidity": float(np.clip(h, 5.0, 98.0)),
                    "timestamp": "2026-01-01T00:00:00+00:00",
                }
            )
            labels.append(label)

    # LOW: clean baseline with mild indoor correlation (warmer -> slightly drier).
    n_low = counts["LOW"]
    low_temp = rng.uniform(18.0, 27.5, n_low)
    low_smoke = rng.uniform(0.5, 16.5, n_low)
    low_aq = 42.0 + low_smoke * 1.8 + rng.normal(0.0, 8.0, n_low)
    low_hum = 56.0 - (low_temp - 20.0) * 1.1 + rng.normal(0.0, 5.0, n_low)
    _append_samples(low_smoke, low_aq, low_temp, low_hum, "LOW")

    # MEDIUM: single-signal moderate elevations (early smoke, poor air, or warm air).
    n_med = counts["MEDIUM"]
    med_modes = rng.integers(0, 3, n_med)
    med_smoke = np.where(
        med_modes == 0,
        rng.uniform(19.5, 45.0, n_med),
        rng.uniform(3.0, 17.0, n_med),
    )
    med_aq = np.where(
        med_modes == 1,
        rng.uniform(100.0, 145.0, n_med),
        rng.uniform(48.0, 88.0, n_med),
    )
    med_temp = np.where(
        med_modes == 2,
        rng.uniform(30.0, 38.5, n_med),
        rng.uniform(19.0, 27.5, n_med),
    )
    med_hum = 48.0 - (med_temp - 22.0) * 0.8 + rng.normal(0.0, 5.0, n_med)
    _append_samples(med_smoke, med_aq, med_temp, med_hum, "MEDIUM")

    # HIGH: severe single-signal fire/smoke or combined multi-signal escalation.
    n_high = counts["HIGH"]
    high_modes = rng.integers(0, 5, n_high)
    high_smoke = np.where(
        high_modes == 0,
        rng.uniform(49.5, 180.0, n_high),
        np.where(
            (high_modes == 3) | (high_modes == 4),
            rng.uniform(20.0, 48.0, n_high),
            rng.uniform(4.0, 17.0, n_high),
        ),
    )
    high_aq = np.where(
        high_modes == 1,
        rng.uniform(150.0, 420.0, n_high),
        np.where(
            high_modes == 4,
            rng.uniform(100.0, 165.0, n_high),
            rng.uniform(50.0, 92.0, n_high),
        ),
    )
    high_temp = np.where(
        high_modes == 2,
        rng.uniform(40.0, 85.0, n_high),
        np.where(
            high_modes == 3,
            rng.uniform(29.5, 42.0, n_high),
            rng.uniform(19.5, 27.5, n_high),
        ),
    )
    high_hum = 42.0 - (high_temp - 24.0) * 0.6 + rng.normal(0.0, 6.0, n_high)
    _append_samples(high_smoke, high_aq, high_temp, high_hum, "HIGH")

    return readings, labels


class MlHazardClassifier:
    """Provisional scikit-learn Random Forest hazard classifier with deterministic safety fallback."""

    PRIMARY_NAME = "Provisional ML Hazard Classifier (Random Forest + Threshold Guard)"
    FALLBACK_NAME = "Fallback Deterministic Threshold Classifier"

    def __init__(
        self,
        training_readings: Iterable[Mapping[str, object]] | None = None,
        training_labels: Sequence[HazardLevel] | None = None,
        *,
        random_state: int = 42,
        test_size: float = 0.25,
    ) -> None:
        if not 0.1 <= test_size <= 0.5:
            raise ValueError("test_size must be between 0.1 and 0.5")
        self.random_state = random_state
        self.test_size = test_size
        self.model: RandomForestClassifier | None = None
        self.evaluation: HazardModelEvaluation | None = None
        self.training_error: str | None = None
        self._inference_error: str | None = None
        self._last_success_at: str | None = None
        self._last_latency_ms: float | None = None
        self._use_safety_floor: bool = (
            training_readings is None or training_labels is None
        )
        self.is_provisional: bool = True
        if training_readings is None or training_labels is None:
            readings, labels = generate_demo_hazard_training_data(
                random_state=random_state
            )
        else:
            readings = list(training_readings)
            labels = list(training_labels)
        self.fit(readings, labels)

    @property
    def is_fallback_active(self) -> bool:
        """Return whether the ML classifier is unavailable and deterministic fallback is active."""
        return self.model is None or self._inference_error is not None

    @property
    def load_error(self) -> str | None:
        """Return training or inference error details when fallback is active."""
        return self._inference_error or self.training_error

    @property
    def active_classifier_name(self) -> str:
        """Return the identifier of the active hazard classification path."""
        return self.FALLBACK_NAME if self.is_fallback_active else self.PRIMARY_NAME

    def fit(
        self,
        readings: Sequence[Mapping[str, object]],
        labels: Sequence[HazardLevel],
    ) -> bool:
        """Train and evaluate on a stratified train/test split without leakage."""
        if len(readings) != len(labels):
            self.training_error = "Training readings and labels must have equal length."
            self.model = None
            return False
        feature_rows: list[list[float]] = []
        valid_labels: list[HazardLevel] = []
        for index, (reading, label) in enumerate(zip(readings, labels, strict=True)):
            features, error = _extract_features(reading)
            if error is not None:
                self.training_error = f"Training reading {index}: {error}"
                self.model = None
                return False
            if label not in ("LOW", "MEDIUM", "HIGH"):
                self.training_error = f"Invalid hazard label at {index}: {label!r}"
                self.model = None
                return False
            feature_rows.append(features)
            valid_labels.append(label)
        if len(feature_rows) < 12 or len(set(valid_labels)) < 2:
            self.training_error = "Insufficient labeled training data for hazard classifier."
            self.model = None
            return False

        x_all = np.asarray(feature_rows, dtype=float)
        y_all = np.asarray(valid_labels)
        x_train, x_test, y_train, y_test = train_test_split(
            x_all,
            y_all,
            test_size=self.test_size,
            stratify=y_all,
            random_state=self.random_state,
        )
        classifier = RandomForestClassifier(
            n_estimators=120,
            max_depth=10,
            random_state=self.random_state,
            n_jobs=1,
        )
        classifier.fit(x_train, y_train)
        y_pred = classifier.predict(x_test)
        labels_order = ("LOW", "MEDIUM", "HIGH")
        precisions, recalls, f1s, supports = precision_recall_fscore_support(
            y_test,
            y_pred,
            labels=list(labels_order),
            zero_division=0,
        )
        per_class = {
            lbl: {
                "precision": float(precisions[i]),
                "recall": float(recalls[i]),
                "f1": float(f1s[i]),
                "support": int(supports[i]),
            }
            for i, lbl in enumerate(labels_order)
        }
        cm_raw = confusion_matrix(y_test, y_pred, labels=list(labels_order))
        cm_dict = {
            actual: {
                predicted: int(cm_raw[r, c])
                for c, predicted in enumerate(labels_order)
            }
            for r, actual in enumerate(labels_order)
        }
        self.model = classifier
        self.evaluation = HazardModelEvaluation(
            accuracy=float(accuracy_score(y_test, y_pred)),
            macro_f1=float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            train_count=int(len(x_train)),
            test_count=int(len(x_test)),
            per_class_metrics=per_class,
            confusion_matrix=cm_dict,
        )
        self.training_error = None
        self._inference_error = None
        return True

    def health_status(self) -> ModelHealthStatus:
        """Return structured model health metadata for operational monitoring."""
        lifecycle: Literal["PRIMARY", "PROVISIONAL", "FALLBACK", "UNAVAILABLE"] = (
            "FALLBACK"
            if self.is_fallback_active
            else ("PROVISIONAL" if self.is_provisional else "PRIMARY")
        )
        return ModelHealthStatus(
            component="Environmental Hazard Classifier",
            model_name=self.active_classifier_name,
            model_version=f"sklearn-{sklearn.__version__}-rf-provisional",
            lifecycle_status=lifecycle,
            last_success_at=self._last_success_at,
            failure_reason=self.load_error,
            last_latency_ms=self._last_latency_ms,
            validation_note=(
                "Synthetic demonstration dataset only (n=900, stratified 75/25 split); "
                "awaiting Member 2 final validated submission."
            ),
        )

    def classify(
        self,
        reading: Mapping[str, object],
        *,
        location_id: str | None = None,
        sensor_registry: Mapping[str, str] | None = None,
    ) -> HazardClassification:
        """Classify hazard using the trained ML model with conservative fallback."""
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
            return HazardClassification(
                location_id=resolved_location,
                hazard_level="HIGH",
                reason=(
                    f"Invalid or missing sensor data ({validation.error}); "
                    "conservatively classified HIGH because environmental hazard "
                    "cannot be ruled out."
                ),
                timestamp=timestamp,
                classifier_name=self.active_classifier_name,
                is_fallback=self.is_fallback_active,
            )

        for field in ("smoke", "air_quality", "temperature"):
            if not _within_configured_range(
                field, float(reading[field]), SENSOR_RELIABILITY_RANGES
            ):
                return HazardClassification(
                    location_id=resolved_location,
                    hazard_level="HIGH",
                    reason=(
                        f"{field} is outside its configured demonstration range; "
                        "conservatively classified HIGH because the measurement is "
                        "not trustworthy."
                    ),
                    timestamp=timestamp,
                    classifier_name=self.active_classifier_name,
                    is_fallback=self.is_fallback_active,
                )

        if self.model is None:
            fallback = classify_hazard(
                reading,
                location_id=resolved_location,
                thresholds=HAZARD_THRESHOLDS,
                sensor_registry=sensor_registry,
            )
            return HazardClassification(
                location_id=fallback.location_id,
                hazard_level=fallback.hazard_level,
                reason=(
                    f"[Deterministic threshold fallback active: "
                    f"{self.training_error or 'ML hazard model unavailable'}] "
                    f"{fallback.reason}"
                ),
                timestamp=fallback.timestamp,
                classifier_name=self.FALLBACK_NAME,
                is_fallback=True,
            )

        features, _ = _extract_features(reading)
        feature_array = np.asarray([features], dtype=float)
        started = time.perf_counter()
        try:
            predicted = str(self.model.predict(feature_array)[0])
            probabilities = self.model.predict_proba(feature_array)[0]
            class_probs = dict(
                zip((str(c) for c in self.model.classes_), probabilities, strict=True)
            )
            confidence = float(class_probs.get(predicted, 0.0))
        except (ValueError, RuntimeError, TypeError, AttributeError) as error:
            self._inference_error = f"ML hazard inference failed: {error}"
            fallback = classify_hazard(
                reading,
                location_id=resolved_location,
                thresholds=HAZARD_THRESHOLDS,
                sensor_registry=sensor_registry,
            )
            return HazardClassification(
                location_id=fallback.location_id,
                hazard_level=fallback.hazard_level,
                reason=(
                    f"[Deterministic threshold fallback active: {self._inference_error}] "
                    f"{fallback.reason}"
                ),
                timestamp=fallback.timestamp,
                classifier_name=self.FALLBACK_NAME,
                is_fallback=True,
            )
        self._last_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        self._last_success_at = datetime.now(timezone.utc).isoformat()

        hazard_level: HazardLevel = (
            predicted if predicted in ("LOW", "MEDIUM", "HIGH") else "HIGH"  # type: ignore[assignment]
        )
        reason = (
            f"ML hazard classification ({hazard_level}, confidence {confidence:.0%}) "
            f"from smoke={features[0]:g}, air_quality={features[1]:g}, "
            f"temperature={features[2]:g}, humidity={features[3]:g}."
        )
        if self._use_safety_floor:
            threshold_result = classify_hazard(
                reading,
                location_id=resolved_location,
                thresholds=HAZARD_THRESHOLDS,
                sensor_registry=sensor_registry,
            )
            if (
                _HAZARD_SEVERITY[threshold_result.hazard_level]
                > _HAZARD_SEVERITY[hazard_level]
            ):
                reason = (
                    f"Deterministic safety threshold guard escalated ML prediction "
                    f"({hazard_level}, confidence {confidence:.0%}) to "
                    f"{threshold_result.hazard_level}: {threshold_result.reason} "
                    f"(from smoke={features[0]:g}, air_quality={features[1]:g}, "
                    f"temperature={features[2]:g}, humidity={features[3]:g})."
                )
                hazard_level = threshold_result.hazard_level
        if timestamp is None:
            reason += " The timestamp is missing or invalid, so data freshness is unknown."
        return HazardClassification(
            location_id=resolved_location,
            hazard_level=hazard_level,
            reason=reason,
            timestamp=timestamp,
            classifier_name=self.PRIMARY_NAME,
            is_fallback=False,
            confidence=confidence,
        )


@lru_cache(maxsize=1)
def get_default_hazard_classifier() -> MlHazardClassifier:
    """Return the cached provisional ML hazard classifier."""
    return MlHazardClassifier()


def load_hazard_classifier() -> HazardClassifier:
    """Standardized factory slot for Member 2 integration (falls back to provisional RF)."""
    try:
        from ai_models.member2_hazard import get_hazard_classifier as _member2_loader  # type: ignore[import-not-found]

        return _member2_loader()
    except ImportError:
        return MlHazardClassifier()


def classify_hazard(
    reading: Mapping[str, object],
    *,
    location_id: str | None = None,
    thresholds: Mapping[str, float] | None = None,
    sensor_registry: Mapping[str, str] | None = None,
    classifier: HazardClassifier | None = None,
) -> HazardClassification:
    """Classify environmental readings using the provisional ML model or explicit thresholds.

    When `thresholds` is None and no custom `classifier` is supplied, uses the
    trained provisional `MlHazardClassifier`. Explicit `thresholds` remain
    supported for rule-override checks. Incomplete or invalid readings always
    produce HIGH as a conservative unknown-state classification.
    """
    if thresholds is None:
        active_classifier = (
            get_default_hazard_classifier() if classifier is None else classifier
        )
        return active_classifier.classify(
            reading,
            location_id=location_id,
            sensor_registry=sensor_registry,
        )

    configured_thresholds = thresholds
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
        classifier_name="Deterministic Threshold Classifier (HAZARD_THRESHOLDS)",
        is_fallback=False,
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
    temperature = random.normal(22.0, 2.0, sample_count)
    smoke = np.maximum(random.normal(8.0, 2.0, sample_count), 0.0)
    air_quality = np.maximum(50.0 + smoke * 1.8 + random.normal(0.0, 10.0, sample_count), 0.0)
    humidity = np.clip(48.0 - (temperature - 22.0) * 1.0 + random.normal(0.0, 5.0, sample_count), 0.0, 100.0)
    samples = np.column_stack((smoke, air_quality, temperature, humidity))
    return [
        {
            "sensor_id": "DEMO-TRAINING",
            "room_id": "DEMO",
            **dict(zip(_FEATURE_FIELDS, sample, strict=True)),
            "timestamp": "2026-01-01T00:00:00+00:00",
        }
        for sample in samples
    ]


def generate_demo_anomalous_validation_data(
    sample_count: int = 60,
    random_state: int = 99,
) -> list[dict[str, object]]:
    """Build held-out synthetic unusual sensor combinations for evaluation only."""
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) or sample_count < 3:
        raise ValueError("sample_count must be an integer >= 3")
    rng = np.random.default_rng(random_state)
    modes = rng.integers(0, 3, sample_count)
    smoke = np.where(modes == 0, rng.uniform(120.0, 350.0, sample_count), rng.uniform(0.0, 15.0, sample_count))
    air_quality = np.where(modes == 1, rng.uniform(350.0, 850.0, sample_count), rng.uniform(5.0, 80.0, sample_count))
    temperature = np.where(modes == 0, rng.uniform(-10.0, 5.0, sample_count), rng.uniform(55.0, 110.0, sample_count))
    humidity = np.where(modes == 2, rng.uniform(92.0, 100.0, sample_count), rng.uniform(2.0, 12.0, sample_count))
    samples = np.column_stack((smoke, air_quality, temperature, humidity))
    return [
        {
            "sensor_id": "DEMO-ANOMALY-VAL",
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
        self.evaluation: AnomalyModelEvaluation | None = None
        self.fit(
            generate_demo_normal_training_data(random_state=random_state)
            if training_readings is None
            else training_readings
        )
        if training_readings is None and self.model is not None:
            self.evaluation = self.evaluate()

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
        self._inference_error = None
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

    def evaluate(
        self,
        normal_validation_readings: Sequence[Mapping[str, object]] | None = None,
        anomalous_validation_readings: Sequence[Mapping[str, object]] | None = None,
    ) -> AnomalyModelEvaluation:
        """Evaluate on held-out synthetic normal and anomalous readings (no leakage)."""
        normal_val = (
            generate_demo_normal_training_data(sample_count=80, random_state=self.random_state + 101)
            if normal_validation_readings is None
            else normal_validation_readings
        )
        anomaly_val = (
            generate_demo_anomalous_validation_data(sample_count=60, random_state=self.random_state + 202)
            if anomalous_validation_readings is None
            else anomalous_validation_readings
        )
        normal_correct = sum(
            1 for r in normal_val if self.assess(r).status == "NORMAL"
        )
        anomaly_correct = sum(
            1 for r in anomaly_val if self.assess(r).status == "ANOMALOUS"
        )
        return AnomalyModelEvaluation(
            normal_specificity=normal_correct / max(len(normal_val), 1),
            anomaly_recall=anomaly_correct / max(len(anomaly_val), 1),
            train_count=256,
            test_count=len(normal_val) + len(anomaly_val),
        )


class Member1AnomalyDetector:
    """SmartEvac adapter for Member 1's Isolation Forest + extreme-value detector.

    Lazily loads the Member 1 artifact, verifies scikit-learn compatibility, and
    falls back cleanly to `IsolationForestAnomalyDetector` without hiding fallback
    status if the artifact is missing, corrupt, or incompatible.
    """

    PRIMARY_NAME = "Member 1 Hybrid Isolation Forest (smartevac_anomaly)"
    FALLBACK_NAME = "Fallback IsolationForestAnomalyDetector"

    def __init__(
        self,
        *,
        artifact_path: object | None = None,
        fallback_detector: AnomalyDetector | None = None,
    ) -> None:
        self._artifact_path = artifact_path
        self._fallback_detector = fallback_detector
        self._artifact: dict | None = None
        self._load_error: str | None = None
        self._using_fallback: bool = False
        self._last_success_at: str | None = None
        self._last_latency_ms: float | None = None

    @property
    def active_detector_name(self) -> str:
        """Return the identifier of the detector currently serving assessments."""
        return self.FALLBACK_NAME if self._using_fallback else self.PRIMARY_NAME

    @property
    def is_fallback_active(self) -> bool:
        """Return whether an artifact/runtime failure activated the fallback detector."""
        return self._using_fallback

    @property
    def load_error(self) -> str | None:
        """Return the loading or compatibility error message when fallback is active."""
        return self._load_error

    @property
    def threshold(self) -> float | None:
        """Return the active calibrated threshold when the Member 1 artifact is loaded."""
        if self._artifact is None:
            return None
        raw_threshold = self._artifact.get("threshold")
        return round(float(raw_threshold), 4) if raw_threshold is not None else None

    @property
    def evaluation(self) -> AnomalyModelEvaluation | None:
        """Expose fallback evaluation metrics only when the fallback detector is active."""
        if not self._using_fallback:
            return None
        return getattr(self._fallback_detector, "evaluation", None)

    def ensure_loaded(self) -> bool:
        """Lazily load and verify the Member 1 artifact, activating fallback on error."""
        if self._artifact is not None:
            return True
        if self._using_fallback:
            return False
        try:
            from ai_models.member1_anomaly.anomaly_detector import load_artifact

            artifact = (
                load_artifact()
                if self._artifact_path is None
                else load_artifact(self._artifact_path)
            )
        except (
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            ImportError,
            EOFError,
        ) as error:
            self._activate_fallback(f"Member 1 model unavailable: {error}")
            return False
        self._artifact = artifact
        self._load_error = None
        return True

    def _activate_fallback(self, reason: str) -> None:
        self._artifact = None
        self._load_error = reason
        self._using_fallback = True
        if self._fallback_detector is None:
            self._fallback_detector = IsolationForestAnomalyDetector()

    def _fallback_assess(self, reading: Mapping[str, object] | None) -> AnomalyResult:
        assert self._fallback_detector is not None
        fallback = self._fallback_detector.assess(reading)
        return AnomalyResult(
            status=fallback.status,
            reason=f"[Fallback detector active: {self._load_error}] {fallback.reason}",
            score=fallback.score,
            threshold=fallback.threshold,
            detected_by=fallback.detected_by,
            pattern=fallback.pattern,
            deviating_features=fallback.deviating_features,
            detector_name=self.FALLBACK_NAME,
            is_fallback=True,
        )

    def assess(self, reading: Mapping[str, object] | None) -> AnomalyResult:
        """Score a SmartEvac sensor reading without classifying hazard or faults."""
        if not self.ensure_loaded():
            return self._fallback_assess(reading)
        if reading is None:
            return AnomalyResult(
                status="NOT_ASSESSED",
                reason="No reading is available for statistical assessment.",
                detector_name=self.PRIMARY_NAME,
                is_fallback=False,
            )
        if not isinstance(reading, Mapping):
            return AnomalyResult(
                status="NOT_ASSESSED",
                reason="Reading not assessed because the reading is not an object.",
                detector_name=self.PRIMARY_NAME,
                is_fallback=False,
            )

        payload = {
            "sensor_id": reading.get("sensor_id"),
            "room_id": reading.get("room_id"),
            "timestamp": reading.get("timestamp"),
            "temperature": reading.get("temperature"),
            "humidity": reading.get("humidity"),
            "smoke": reading.get("smoke"),
            "air_quality": reading.get("air_quality"),
        }
        started = time.perf_counter()
        try:
            from ai_models.member1_anomaly.anomaly_detector import detect_sensor_anomaly

            raw = detect_sensor_anomaly(payload, artifact=self._artifact)
        except (
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            ImportError,
        ) as error:
            self._activate_fallback(f"Member 1 inference failed: {error}")
            return self._fallback_assess(reading)
        self._last_latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        self._last_success_at = datetime.now(timezone.utc).isoformat()

        status_map: dict[object, AnomalyStatus] = {
            "normal": "NORMAL",
            "anomalous": "ANOMALOUS",
            "not_scored": "NOT_ASSESSED",
        }
        mapped_status = status_map.get(raw.get("status"), "NOT_ASSESSED")
        return AnomalyResult(
            status=mapped_status,
            reason=str(raw.get("explanation") or "No anomaly explanation provided."),
            score=raw.get("anomaly_score"),
            threshold=raw.get("threshold"),
            detected_by=raw.get("detected_by"),
            pattern=raw.get("pattern"),
            deviating_features=tuple(raw.get("deviating_features") or ()),
            detector_name=self.PRIMARY_NAME,
            is_fallback=False,
        )

    def health_status(self) -> ModelHealthStatus:
        """Return structured lifecycle status for Member 1 anomaly detection."""
        self.ensure_loaded()
        version = (
            f"sklearn-{self._artifact.get('sklearn_version', 'unknown')}"
            if self._artifact is not None
            else f"sklearn-{sklearn.__version__}-fallback"
        )
        return ModelHealthStatus(
            component="Statistical Anomaly Detector",
            model_name=self.active_detector_name,
            model_version=version,
            lifecycle_status="FALLBACK" if self.is_fallback_active else "PRIMARY",
            last_success_at=self._last_success_at,
            failure_reason=self.load_error,
            last_latency_ms=self._last_latency_ms,
            validation_note=(
                "Synthetic training/calibration data (smartevac_anomaly); "
                "flags statistical anomalies only, never hazard level or faults."
            ),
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
    hazard_classifier: HazardClassifier | None = None,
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
            classifier=hazard_classifier,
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
                anomaly_score=anomaly.score,
                anomaly_threshold=anomaly.threshold,
                anomaly_detected_by=anomaly.detected_by,
                anomaly_pattern=anomaly.pattern,
                anomaly_detector_name=anomaly.detector_name,
                anomaly_is_fallback=anomaly.is_fallback,
                hazard_classifier_name=hazard.classifier_name,
                hazard_is_fallback=hazard.is_fallback,
                hazard_confidence=hazard.confidence,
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
