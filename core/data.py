"""Sensor reading simulation, validation, and SQLite persistence."""

import math
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, TypedDict

from config import FROZEN_READING_REPEAT_COUNT, SENSOR_STALE_AFTER_SECONDS

DataSource = Literal["SIMULATION", "HARDWARE"]
MessageEventStatus = Literal["ACCEPTED", "DUPLICATE", "REJECTED"]

class SensorReading(TypedDict):
    sensor_id: str
    room_id: str
    smoke: float
    air_quality: float
    temperature: float
    humidity: float
    timestamp: str


SimulationScenario = Literal[
    "normal",
    "smoke_increasing",
    "temperature_increasing",
    "combined_increasing",
    "missing_values",
    "invalid_values",
    "smoke_classroom",
    "high_hazard_lab",
    "high_hazard_corridor",
    "sensor_missing",
    "sensor_invalid",
    "stale_sensor",
    "frozen_sensor",
    "no_safe_route",
]

SIMULATION_SCENARIOS: dict[SimulationScenario, str] = {
    "normal": "Normal building conditions",
    "smoke_increasing": "Gradually increasing smoke",
    "temperature_increasing": "Increasing temperature",
    "combined_increasing": "Combined smoke and temperature increase",
    "missing_values": "Missing values (validation test)",
    "invalid_values": "Invalid values (validation test)",
    "smoke_classroom": "Smoke increase in one classroom",
    "high_hazard_lab": "High hazard in a laboratory",
    "high_hazard_corridor": "High hazard in a corridor",
    "sensor_missing": "One sensor missing or unavailable",
    "sensor_invalid": "One sensor producing invalid readings",
    "stale_sensor": "Stale sensor data (>120s old)",
    "frozen_sensor": "Frozen sensor readings (repeated identical values)",
    "no_safe_route": "No safe route available",
}

_TARGETED_SCENARIOS = {
    "smoke_classroom",
    "high_hazard_lab",
    "high_hazard_corridor",
    "sensor_missing",
    "sensor_invalid",
    "stale_sensor",
    "frozen_sensor",
    "no_safe_route",
}

_REQUIRED_FIELDS = (
    "sensor_id",
    "room_id",
    "smoke",
    "air_quality",
    "temperature",
    "humidity",
    "timestamp",
)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a sensor reading."""

    valid: bool
    error: str | None = None


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of accepting a reading into SQLite."""

    accepted: bool
    row_id: int | None = None
    error: str | None = None
    duplicate: bool = False


def create_sensor_reading(
    sensor_id: str,
    room_id: str,
    smoke: float,
    air_quality: float,
    temperature: float,
    humidity: float,
    timestamp: str | None = None,
) -> SensorReading:
    """Create a reading in the shared sensor format."""
    reading: SensorReading = {
        "sensor_id": sensor_id,
        "room_id": room_id,
        "smoke": smoke,
        "air_quality": air_quality,
        "temperature": temperature,
        "humidity": humidity,
        "timestamp": (
            timestamp
            if timestamp is not None
            else datetime.now(timezone.utc).isoformat()
        ),
    }
    validate_sensor_reading(reading)
    return reading


def generate_simulated_readings(
    sensor_registry: Mapping[str, str],
    scenario: SimulationScenario = "normal",
    step: int = 0,
    timestamp: str | None = None,
    target_location: str | None = None,
) -> list[dict[str, object]]:
    """Generate clearly synthetic readings for configured sensor locations.

    Numeric values are illustrative only and are not calibrated sensor units.
    """
    if scenario not in SIMULATION_SCENARIOS:
        raise ValueError(f"Unknown simulation scenario: {scenario}")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("Simulation step must be a non-negative integer")
    if scenario in _TARGETED_SCENARIOS and target_location is None:
        raise ValueError(f"Scenario {scenario!r} requires a target location")
    if target_location is not None and target_location not in sensor_registry.values():
        raise ValueError(f"No configured sensor is mapped to {target_location!r}")

    base_time = (
        datetime.fromisoformat(timestamp)
        if timestamp is not None
        else datetime.now(timezone.utc)
    )
    if base_time.tzinfo is None or base_time.utcoffset() is None:
        raise ValueError("Simulation timestamp must include a timezone")
    generated_at = base_time.isoformat()
    readings: list[dict[str, object]] = []
    for index, (sensor_id, location_id) in enumerate(sorted(sensor_registry.items())):
        smoke = 3.0 + index
        air_quality = 60.0 + index * 2
        temperature = 21.0 + index * 0.3
        humidity = 45.0 + index

        is_target = location_id == target_location
        if scenario == "frozen_sensor" and is_target:
            for offset in range(FROZEN_READING_REPEAT_COUNT - 1, -1, -1):
                frozen_ts = (base_time - timedelta(seconds=offset)).isoformat()
                readings.append(
                    {
                        "sensor_id": sensor_id,
                        "room_id": location_id,
                        "smoke": smoke,
                        "air_quality": air_quality,
                        "temperature": temperature,
                        "humidity": humidity,
                        "timestamp": frozen_ts,
                    }
                )
            continue

        humidity += (step % 10) * 0.1
        increase = step + 1
        escalate_location = target_location is None or is_target
        if scenario in ("smoke_increasing", "combined_increasing") and escalate_location:
            smoke += 8.0 * increase
        if scenario in ("temperature_increasing", "combined_increasing") and escalate_location:
            temperature += 1.5 * increase
        if scenario == "smoke_classroom" and is_target:
            smoke += 25.0
        elif scenario == "no_safe_route":
            smoke += 60.0
        elif scenario in {"high_hazard_lab", "high_hazard_corridor"} and is_target:
            smoke += 60.0

        reading_timestamp = (
            (base_time - timedelta(seconds=SENSOR_STALE_AFTER_SECONDS + 60)).isoformat()
            if scenario == "stale_sensor" and is_target
            else generated_at
        )
        reading: dict[str, object] = {
            "sensor_id": sensor_id,
            "room_id": location_id,
            "smoke": smoke,
            "air_quality": air_quality,
            "temperature": temperature,
            "humidity": humidity,
            "timestamp": reading_timestamp,
        }
        if scenario == "missing_values" and target_location is None:
            del reading["humidity"]
        elif scenario == "invalid_values" and target_location is None:
            reading["smoke"] = "not-a-number"
        elif scenario == "sensor_missing" and is_target:
            del reading["humidity"]
        elif scenario == "sensor_invalid" and is_target:
            reading["smoke"] = "not-a-number"
        readings.append(reading)
    return readings


def validate_sensor_reading_result(
    reading: Mapping[str, object],
    sensor_registry: Mapping[str, str] | None = None,
) -> ValidationResult:
    """Return whether a reading is valid, including a reason when rejected."""
    error = _sensor_reading_error(reading, sensor_registry)
    return ValidationResult(valid=error is None, error=error)


def validate_sensor_reading(
    reading: Mapping[str, object],
    sensor_registry: Mapping[str, str] | None = None,
) -> None:
    """Raise ValueError when a reading is incomplete, invalid, or unregistered."""
    result = validate_sensor_reading_result(reading, sensor_registry)
    if not result.valid:
        raise ValueError(result.error)


def _sensor_reading_error(
    reading: Mapping[str, object],
    sensor_registry: Mapping[str, str] | None,
) -> str | None:
    if not isinstance(reading, Mapping):
        return "Sensor reading must be an object"

    missing = [field for field in _REQUIRED_FIELDS if field not in reading]
    if missing:
        return f"Missing required fields: {', '.join(missing)}"

    for field in ("sensor_id", "room_id"):
        value = reading[field]
        if not isinstance(value, str) or not value.strip():
            return f"{field} must be a non-empty string"

    for field in ("smoke", "air_quality", "temperature", "humidity"):
        value = reading[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{field} must be a number"
        if not math.isfinite(value):
            return f"{field} must be finite"
        if field in ("smoke", "air_quality") and value < 0:
            return f"{field} cannot be negative"
    if not 0 <= reading["humidity"] <= 100:
        return "humidity must be between 0 and 100"

    timestamp = reading["timestamp"]
    if not isinstance(timestamp, str):
        return "timestamp must be an ISO-8601 string"
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp)
    except ValueError:
        return "timestamp must be a valid ISO-8601 string"
    if parsed_timestamp.tzinfo is None or parsed_timestamp.utcoffset() is None:
        return "timestamp must include a timezone"

    if sensor_registry is not None:
        sensor_id = reading["sensor_id"]
        if sensor_id not in sensor_registry:
            return f"Unknown sensor_id: {sensor_id}"
        if sensor_registry[sensor_id] != reading["room_id"]:
            return (
                f"Sensor {sensor_id} is registered at "
                f"{sensor_registry[sensor_id]}, not {reading['room_id']}"
            )
    return None


def initialize_database(database_path: Path) -> None:
    """Create the sensor readings table and index if they do not exist."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database_path)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sensor_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sensor_id TEXT NOT NULL,
                    room_id TEXT NOT NULL,
                    smoke REAL NOT NULL,
                    air_quality REAL NOT NULL,
                    temperature REAL NOT NULL,
                    humidity REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'SIMULATION',
                    message_key TEXT,
                    session_id TEXT
                )
                """
            )
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(sensor_readings)"
                )
            }
            if "source" not in columns:
                connection.execute(
                    """
                    ALTER TABLE sensor_readings
                    ADD COLUMN source TEXT NOT NULL DEFAULT 'SIMULATION'
                    """
                )
            if "message_key" not in columns:
                connection.execute(
                    "ALTER TABLE sensor_readings ADD COLUMN message_key TEXT"
                )
            if "session_id" not in columns:
                connection.execute(
                    "ALTER TABLE sensor_readings ADD COLUMN session_id TEXT"
                )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sensor_readings_source_session
                ON sensor_readings (source, session_id, id)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sensor_readings_sensor_id_id
                ON sensor_readings (sensor_id, id)
                """
            )
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS
                    idx_sensor_readings_source_message_key
                ON sensor_readings (source, message_key)
                WHERE message_key IS NOT NULL
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sensor_message_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sensor_id TEXT,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    detail TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_sensor_message_events_source_id
                ON sensor_message_events (source, id)
                """
            )


def store_sensor_reading(
    database_path: Path,
    reading: Mapping[str, object],
    sensor_registry: Mapping[str, str] | None = None,
    *,
    source: DataSource = "SIMULATION",
    message_key: str | None = None,
    session_id: str | None = None,
) -> int:
    """Validate and store a reading with parameterized SQL; return its row ID."""
    validate_sensor_reading(reading, sensor_registry)
    _validate_ingestion_metadata(source, message_key)
    initialize_database(database_path)
    with closing(sqlite3.connect(database_path)) as connection:
        with connection:
            return _insert_sensor_reading(
                connection,
                reading,
                source,
                message_key,
                session_id=session_id if source == "SIMULATION" else None,
            )


def ingest_sensor_reading(
    database_path: Path,
    reading: Mapping[str, object],
    sensor_registry: Mapping[str, str],
    *,
    source: DataSource = "SIMULATION",
    message_key: str | None = None,
    session_id: str | None = None,
) -> IngestionResult:
    """Validate a source-independent reading and persist it when accepted."""
    _validate_ingestion_metadata(source, message_key)
    validation = validate_sensor_reading_result(reading, sensor_registry)
    if not validation.valid:
        return IngestionResult(accepted=False, error=validation.error)
    initialize_database(database_path)
    with closing(sqlite3.connect(database_path)) as connection:
        with connection:
            if message_key is not None:
                existing = connection.execute(
                    """
                    SELECT id FROM sensor_readings
                    WHERE source = ? AND message_key = ?
                    """,
                    (source, message_key),
                ).fetchone()
                if existing is not None:
                    return IngestionResult(
                        accepted=False,
                        error="Duplicate sensor message was already ingested.",
                        duplicate=True,
                    )
            try:
                row_id = _insert_sensor_reading(
                    connection,
                    reading,
                    source,
                    message_key,
                    session_id=session_id if source == "SIMULATION" else None,
                )
            except sqlite3.IntegrityError:
                if message_key is None:
                    raise
                existing = connection.execute(
                    """
                    SELECT id FROM sensor_readings
                    WHERE source = ? AND message_key = ?
                    """,
                    (source, message_key),
                ).fetchone()
                if existing is None:
                    raise
                return IngestionResult(
                    accepted=False,
                    error="Duplicate sensor message was already ingested.",
                    duplicate=True,
                )
    return IngestionResult(accepted=True, row_id=row_id)


def ingest_sensor_readings_batch(
    database_path: Path,
    readings: list[Mapping[str, object]],
    sensor_registry: Mapping[str, str],
    *,
    source: DataSource = "SIMULATION",
    session_id: str | None = None,
) -> list[IngestionResult]:
    """Validate and atomically commit valid readings in one transaction."""
    _validate_ingestion_metadata(source, None)
    validated: list[tuple[Mapping[str, object], ValidationResult]] = [
        (reading, validate_sensor_reading_result(reading, sensor_registry))
        for reading in readings
    ]
    accepted_readings = [r for r, v in validated if v.valid]
    if not accepted_readings:
        return [IngestionResult(accepted=False, error=v.error) for _, v in validated]
    initialize_database(database_path)
    scoped_session = session_id if source == "SIMULATION" else None
    results: list[IngestionResult] = []
    with closing(sqlite3.connect(database_path)) as connection:
        with connection:
            for reading, validation in validated:
                if not validation.valid:
                    results.append(IngestionResult(accepted=False, error=validation.error))
                    continue
                row_id = _insert_sensor_reading(
                    connection,
                    reading,
                    source,
                    None,
                    session_id=scoped_session,
                )
                results.append(IngestionResult(accepted=True, row_id=row_id))
    return results


def get_latest_sensor_readings(
    database_path: Path,
    source: DataSource | None = "SIMULATION",
    *,
    session_id: str | None = None,
) -> dict[str, SensorReading]:
    """Return latest readings for one source (and optional SIMULATION session_id)."""
    _validate_source(source)
    if not database_path.exists():
        return {}
    initialize_database(database_path)
    with closing(sqlite3.connect(database_path)) as connection:
        query = """
            SELECT id, sensor_id, room_id, smoke, air_quality, temperature, humidity, timestamp
            FROM sensor_readings
        """
        clauses: list[str] = []
        parameters: list[str] = []
        if source is not None:
            clauses.append("source = ?")
            parameters.append(source)
        if session_id is not None and source == "SIMULATION":
            clauses.append("session_id = ?")
            parameters.append(session_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        rows = connection.execute(query + " ORDER BY id", tuple(parameters)).fetchall()

    latest: dict[str, tuple[datetime, int, SensorReading]] = {}
    for row in rows:
        reading = _row_to_reading(row[1:])
        timestamp = datetime.fromisoformat(reading["timestamp"]).astimezone(timezone.utc)
        current = latest.get(reading["sensor_id"])
        if current is None or (timestamp, row[0]) > (current[0], current[1]):
            latest[reading["sensor_id"]] = (timestamp, row[0], reading)
    return {sensor_id: entry[2] for sensor_id, entry in latest.items()}


def get_sensor_history(
    database_path: Path,
    sensor_id: str,
    sensor_registry: Mapping[str, str] | None = None,
    limit: int = 100,
    source: DataSource | None = "SIMULATION",
    *,
    session_id: str | None = None,
) -> list[SensorReading]:
    """Return one source's history oldest-first (SIMULATION by default)."""
    _validate_source(source)
    if not isinstance(sensor_id, str) or not sensor_id.strip():
        raise ValueError("sensor_id must be a non-empty string")
    if sensor_registry is not None and sensor_id not in sensor_registry:
        raise ValueError(f"Unknown sensor_id: {sensor_id}")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    if not database_path.exists():
        return []
    initialize_database(database_path)

    with closing(sqlite3.connect(database_path)) as connection:
        query = """
            SELECT sensor_id, room_id, smoke, air_quality, temperature, humidity, timestamp
            FROM sensor_readings
            WHERE sensor_id = ?
        """
        parameters: list[object] = [sensor_id]
        if source is not None:
            query += " AND source = ?"
            parameters.append(source)
        if session_id is not None and source == "SIMULATION":
            query += " AND session_id = ?"
            parameters.append(session_id)
        query += " ORDER BY julianday(timestamp) DESC, id DESC LIMIT ?"
        parameters.append(limit)
        rows = connection.execute(query, tuple(parameters)).fetchall()
    return [_row_to_reading(row) for row in reversed(rows)]


def load_sensor_readings(
    database_path: Path,
    source: DataSource | None = "SIMULATION",
    *,
    session_id: str | None = None,
    limit: int = 2000,
) -> list[SensorReading]:
    """Return bounded one source's readings oldest-first (SIMULATION by default)."""
    _validate_source(source)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    if not database_path.exists():
        return []
    initialize_database(database_path)
    with closing(sqlite3.connect(database_path)) as connection:
        query = """
            SELECT sensor_id, room_id, smoke, air_quality, temperature, humidity, timestamp
            FROM sensor_readings
        """
        clauses: list[str] = []
        parameters: list[object] = []
        if source is not None:
            clauses.append("source = ?")
            parameters.append(source)
        if session_id is not None and source == "SIMULATION":
            clauses.append("session_id = ?")
            parameters.append(session_id)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        rows = connection.execute(
            query + " ORDER BY julianday(timestamp) DESC, id DESC LIMIT ?",
            (*parameters, limit),
        ).fetchall()
    return [_row_to_reading(row) for row in reversed(rows)]


def record_sensor_message_event(
    database_path: Path,
    *,
    sensor_id: str | None,
    source: DataSource,
    status: MessageEventStatus,
    received_at: str,
    detail: str,
) -> int:
    """Persist bounded metadata about a received or rejected source message."""
    _validate_ingestion_metadata(source, None)
    if status not in ("ACCEPTED", "DUPLICATE", "REJECTED"):
        raise ValueError("Invalid sensor message event status")
    if sensor_id is not None and (
        not isinstance(sensor_id, str) or not sensor_id.strip()
    ):
        raise ValueError("sensor_id must be non-empty when provided")
    if not isinstance(detail, str) or not detail.strip():
        raise ValueError("Event detail must be a non-empty string")
    if not isinstance(received_at, str):
        raise ValueError("received_at must be a timezone-aware ISO-8601 timestamp")
    try:
        event_timestamp = datetime.fromisoformat(received_at)
    except ValueError as error:
        raise ValueError(
            "received_at must be a timezone-aware ISO-8601 timestamp"
        ) from error
    if event_timestamp.tzinfo is None or event_timestamp.utcoffset() is None:
        raise ValueError("received_at must be a timezone-aware ISO-8601 timestamp")
    initialize_database(database_path)
    with closing(sqlite3.connect(database_path)) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO sensor_message_events
                    (sensor_id, source, status, received_at, detail)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sensor_id, source, status, received_at, detail[:1000]),
            )
            return int(cursor.lastrowid)


def get_sensor_message_events(
    database_path: Path,
    *,
    source: DataSource | None = None,
    limit: int = 50,
) -> list[dict[str, object]]:
    """Return recent message event metadata oldest-first for the requested source."""
    _validate_source(source)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    if not database_path.exists():
        return []
    initialize_database(database_path)
    query = """
        SELECT sensor_id, source, status, received_at, detail
        FROM sensor_message_events
    """
    parameters: tuple[object, ...] = ()
    if source is not None:
        query += " WHERE source = ?"
        parameters = (source,)
    query += " ORDER BY id DESC LIMIT ?"
    parameters += (limit,)
    with closing(sqlite3.connect(database_path)) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [
        {
            "sensor_id": row[0],
            "source": row[1],
            "status": row[2],
            "received_at": row[3],
            "detail": row[4],
        }
        for row in reversed(rows)
    ]


def _insert_sensor_reading(
    connection: sqlite3.Connection,
    reading: Mapping[str, object],
    source: DataSource,
    message_key: str | None,
    *,
    session_id: str | None = None,
) -> int:
    cursor = connection.execute(
        """
        INSERT INTO sensor_readings
            (sensor_id, room_id, smoke, air_quality, temperature, humidity,
             timestamp, source, message_key, session_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            *(reading[field] for field in _REQUIRED_FIELDS),
            source,
            message_key,
            session_id,
        ),
    )
    return int(cursor.lastrowid)


def _validate_ingestion_metadata(
    source: str,
    message_key: str | None,
) -> None:
    if source not in ("SIMULATION", "HARDWARE"):
        raise ValueError("source must be 'SIMULATION' or 'HARDWARE'")
    if message_key is not None and (
        not isinstance(message_key, str) or not message_key.strip()
    ):
        raise ValueError("message_key must be a non-empty string when provided")


def _validate_source(source: str | None) -> None:
    if source is not None and source not in ("SIMULATION", "HARDWARE"):
        raise ValueError("source must be 'SIMULATION', 'HARDWARE', or None")


def _row_to_reading(row: tuple[object, ...]) -> SensorReading:
    return {
        "sensor_id": row[0],
        "room_id": row[1],
        "smoke": row[2],
        "air_quality": row[3],
        "temperature": row[4],
        "humidity": row[5],
        "timestamp": row[6],
    }
