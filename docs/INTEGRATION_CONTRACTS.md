# SmartEvac Team Integration Contracts

This document records the **actual implemented interfaces, schemas, and integration points** in the SmartEvac codebase. It separates **Stable** system contracts (already enforced across tests and runtime) from **Provisional** defaults (illustrative coordinates, experimental thresholds, and proposed MQTT settings intended for replacement by teammate deliverables).

---

## Discipline Ownership Summary

| Discipline | Owned / Future Deliverables | Primary Integration Targets |
|---|---|---|
| **Civil Engineering** | Measured floorplan, room geometry, connectivity, exits, sensor placement | [`config/building.json`](../config/building.json), [`core/building.py`](../core/building.py) |
| **EEE** | ESP32 firmware, physical sensors, broker publishing, sensor/room IDs | [`config.py`](../config.py), [`core/hardware.py`](../core/hardware.py) |
| **AI/ML 1** | Environmental hazard classification model / logic | [`core/intelligence.py`](../core/intelligence.py) (`classify_hazard`) |
| **AI/ML 2** | Anomaly detection & sensor reliability assessment | [`core/intelligence.py`](../core/intelligence.py) (`AnomalyDetector`, `assess_sensor_reliability`) |
| **CSE (System)** | Data validation, SQLite persistence, routing, dashboard, simulation fallback | [`core/data.py`](../core/data.py), [`core/routing.py`](../core/routing.py), [`app.py`](../app.py) |

---

## 1. Building Configuration Interface (Civil Engineering)

- **Location**: [`config/building.json`](../config/building.json) (loaded via `BUILDING_CONFIG_PATH` in [`config.py`](../config.py)), validated and converted by [`core/building.py`](../core/building.py).
- **Status**: Schema **Stable**; current coordinates and node dimensions in `config/building.json` are **Provisional** schematic units.

### Actual Functions ([`core/building.py`](../core/building.py))
- `load_building_config(config_path: Path) -> dict[str, Any]`
- `build_graph(config: dict[str, Any]) -> nx.Graph`
- `find_disconnected_components(graph: nx.Graph) -> list[set[str]]`
- `get_emergency_exits(graph: nx.Graph) -> list[dict[str, Any]]`
- `get_room_locations(graph: nx.Graph) -> list[dict[str, Any]]`
- `get_sensor_locations(graph: nx.Graph) -> list[dict[str, Any]]`
- `get_sensor_registry(graph: nx.Graph) -> dict[str, str]`
- `apply_runtime_blockages(graph: nx.Graph, *, blocked_exits: Iterable[str] = (), blocked_passages: Iterable[str | tuple[str, str]] = ()) -> nx.Graph`

### JSON Schema & Validation Rules
- **Root object**:
  - `name` (required, non-empty `str`)
  - `coordinate_note` (optional `str`)
  - `floorplan` (required `dict`):
    - `outer_boundary` (required, `list[{"x": number, "y": number}]`, length >= 4)
    - `courtyard_boundary` (optional, `list[{"x": number, "y": number}]`, length >= 4 if present)
    - `display_room_size` (required, `{"width": number > 0, "height": number > 0}`)
  - `nodes` (required, non-empty `list[dict]`):
    - `id` (required, unique non-empty `str`)
    - `name` (required, non-empty `str`)
    - `type` (required, non-empty `str`; room types recognized by `ROOM_TYPES` are `classroom`, `room`, `laboratory`, `faculty_room`, `staff_room`, `storage_room`, `common_area`; circulation/special types are `corridor`, `intersection`, `courtyard`, `exit`)
    - `coordinates` (required, `{"x": finite number, "y": finite number}`)
    - `sensor_ids` (optional, `list[str]`; each `sensor_id` must map uniquely to one location)
    - `available`, `safe`, `status` (optional exit metadata checked by routing)
  - `edges` (required, `list[dict]`):
    - `source` (required, valid node `id`)
    - `target` (required, valid node `id`, `source != target`)
    - `distance` (optional, finite non-negative number; otherwise Euclidean distance from node `coordinates`, fallback `1.0`)
    - `available`, `safe`, `unsafe`, `status` (optional passage metadata checked by routing)

### How Civil Integrates
Replace [`config/building.json`](../config/building.json) with measured floorplan coordinates, room nodes, corridor edges, exits, and `sensor_ids`. No Python code changes are required if the JSON satisfies `load_building_config`.

---

## 2. Sensor Reading & Ingestion Interface (Shared / CSE)

- **Location**: [`core/data.py`](../core/data.py)
- **Status**: **Stable**

### Data Structures
```python
DataSource = Literal["SIMULATION", "HARDWARE"]
MessageEventStatus = Literal["ACCEPTED", "DUPLICATE", "REJECTED"]

class SensorReading(TypedDict):
    sensor_id: str
    room_id: str
    smoke: float
    air_quality: float
    temperature: float
    humidity: float
    timestamp: str  # timezone-aware ISO-8601 string

@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    error: str | None = None

@dataclass(frozen=True)
class IngestionResult:
    accepted: bool
    row_id: int | None = None
    error: str | None = None
    duplicate: bool = False
```

### Actual Functions ([`core/data.py`](../core/data.py))
- `create_sensor_reading(sensor_id, room_id, smoke, air_quality, temperature, humidity, timestamp=None) -> SensorReading`
- `validate_sensor_reading_result(reading: Mapping[str, object], sensor_registry: Mapping[str, str] | None = None) -> ValidationResult`
- `validate_sensor_reading(reading: Mapping[str, object], sensor_registry: Mapping[str, str] | None = None) -> None`
- `ingest_sensor_reading(database_path: Path, reading: Mapping[str, object], sensor_registry: Mapping[str, str], *, source: DataSource = "SIMULATION", message_key: str | None = None) -> IngestionResult`

### Validation Rules
- All 7 fields (`sensor_id`, `room_id`, `smoke`, `air_quality`, `temperature`, `humidity`, `timestamp`) must be present.
- Numeric fields reject `bool` and non-finite (`NaN`/`Inf`) values; `smoke >= 0`, `air_quality >= 0`, `0 <= humidity <= 100`.
- `timestamp` must parse via `datetime.fromisoformat` and include timezone info (`tzinfo` and `utcoffset()` not `None`).
- When `sensor_registry` is provided, `sensor_id` must be registered and `reading["room_id"] == sensor_registry[sensor_id]`.

---

## 3. Database Source Separation (CSE)

- **Location**: [`core/data.py`](../core/data.py), database path `DATABASE_PATH` (`data/smartevac.sqlite3` in [`config.py`](../config.py)).
- **Status**: **Stable**

### Schema & Isolation Rules
- `sensor_readings` stores `source TEXT NOT NULL DEFAULT 'SIMULATION'` (`"SIMULATION"` or `"HARDWARE"`) and `message_key TEXT` with unique partial index `idx_sensor_readings_source_message_key ON sensor_readings (source, message_key) WHERE message_key IS NOT NULL`.
- `sensor_message_events` records bounded MQTT/source event metadata (`sensor_id`, `source`, `status`, `received_at`, `detail`).
- `get_latest_sensor_readings(database_path: Path, source: DataSource | None = "SIMULATION") -> dict[str, SensorReading]`
- `get_sensor_history(database_path: Path, sensor_id: str, sensor_registry: Mapping[str, str] | None = None, limit: int = 100, source: DataSource | None = "SIMULATION") -> list[SensorReading]`
- `SIMULATION` and `HARDWARE` rows are never mixed in dashboard queries: simulation mode reads `source="SIMULATION"`, hardware/offline mode reads `source="HARDWARE"`.

---

## 4. MQTT Hardware Interface (EEE)

- **Location**: [`config.py`](../config.py), [`core/hardware.py`](../core/hardware.py)
- **Status**: Receiver lifecycle and validation are **Stable**; broker host, topic strings, and JSON payload layout are **Provisional** until EEE finalizes ESP32 firmware.

### Broker & Topic Configuration ([`config.py`](../config.py))
- `MQTT_BROKER_HOST` (`SMARTEVAC_MQTT_HOST`, default `"127.0.0.1"`)
- `MQTT_BROKER_PORT` (`SMARTEVAC_MQTT_PORT`, default `1883`)
- `MQTT_SENSOR_TOPIC` (`SMARTEVAC_MQTT_SENSOR_TOPIC`, default `"smartevac/sensors/+/reading"`, single `+` wildcard, no `#`)
- `MQTT_INDICATOR_TOPIC` (`SMARTEVAC_MQTT_INDICATOR_TOPIC`, default `"smartevac/indicators/command"`)
- `MQTT_USERNAME` / `MQTT_PASSWORD` (`SMARTEVAC_MQTT_USERNAME`, `SMARTEVAC_MQTT_PASSWORD`)
- `MQTT_COMMUNICATION_TIMEOUT_SECONDS` (equals `SENSOR_STALE_AFTER_SECONDS = 120`)

### Inbound Payload Schema
Publish UTF-8 JSON to `smartevac/sensors/{sensor_id}/reading`:
```json
{
  "sensor_id": "S01",
  "room_id": "R01",
  "smoke": 12.0,
  "air_quality": 60.0,
  "temperature": 22.5,
  "humidity": 45.0,
  "timestamp": "2026-12-04T18:00:00+00:00"
}
```
- `room_id` is **optional** in MQTT payloads; if omitted, `parse_mqtt_sensor_message` resolves it from `sensor_registry` (`config/building.json`). If provided, it must match `sensor_registry[sensor_id]`.
- Topic `+` segment must match payload `sensor_id`.

### Actual Functions & Classes ([`core/hardware.py`](../core/hardware.py))
- `parse_mqtt_sensor_message(payload: bytes | str, topic: str, sensor_registry: Mapping[str, str], *, topic_filter: str = MQTT_SENSOR_TOPIC) -> dict[str, object]`
- `MqttSensorReceiver(database_path: Path, sensor_registry: Mapping[str, str], ...)`
  - `.start() -> bool`, `.stop() -> None`, `.snapshot(now: datetime | None = None) -> MqttReceiverSnapshot`, `.publish(topic: str, payload: str) -> None`
- `SimulatedExitIndicatorAdapter` / `MqttExitIndicatorAdapter`
  - Emits `ExitIndicatorCommand(state, exit_id, route_nodes, created_at, simulated, detail)` where `state` is `"NORMAL" | "ROUTE_UPDATED" | "NO_SAFE_ROUTE" | "COMMUNICATION_FAILURE"`.

### How EEE Integrates
1. Configure `sensor_ids` in `config/building.json` to match physical ESP32 `sensor_id` values.
2. Point ESP32 firmware at the Mosquitto broker (`SMARTEVAC_MQTT_HOST` / `PORT`) and publish the JSON payload above (or adapt payload field names in `parse_mqtt_sensor_message` inside `core/hardware.py` without changing downstream modules).

---

## 5. Intelligence Interfaces (AI/ML 1 & AI/ML 2)

- **Location**: [`core/intelligence.py`](../core/intelligence.py), [`config.py`](../config.py)
- **Status**: Output dataclasses and `AnomalyDetector` protocol are **Stable**; `HAZARD_THRESHOLDS`, `SENSOR_RELIABILITY_RANGES`, and synthetic Isolation Forest training data are **Provisional**.

### Shared Output Dataclasses
```python
HazardLevel = Literal["LOW", "MEDIUM", "HIGH"]
AnomalyStatus = Literal["NORMAL", "ANOMALOUS", "NOT_ASSESSED"]
ReliabilityStatus = Literal["RELIABLE", "UNRELIABLE", "UNAVAILABLE"]

@dataclass(frozen=True)
class HazardClassification:
    location_id: str | None
    hazard_level: HazardLevel
    reason: str
    timestamp: str | None

@dataclass(frozen=True)
class AnomalyResult:
    status: AnomalyStatus
    reason: str
    score: float | None = None

@dataclass(frozen=True)
class SensorReliabilityResult:
    status: ReliabilityStatus
    issues: tuple[str, ...]

@dataclass(frozen=True)
class IntelligenceOutput:
    location_id: str
    hazard_level: HazardLevel
    hazard_reason: str
    anomaly_status: AnomalyStatus
    sensor_reliability: SensorReliabilityResult
    timestamp: str | None
    data_available: bool
    sensor_id: str
    anomaly_reason: str
```

### A. Hazard Classification (Provisional; Future AI/ML Lead #2)
- **Protocol & Implementation**:
  ```python
  class HazardClassifier(Protocol):
      def classify(
          self,
          reading: Mapping[str, object],
          *,
          location_id: str | None = None,
          sensor_registry: Mapping[str, str] | None = None,
      ) -> HazardClassification: ...
  ```
  Default provisional class: `MlHazardClassifier` (Random Forest trained on `generate_demo_hazard_training_data` with deterministic `HAZARD_THRESHOLDS` safety guard and deterministic fallback when unavailable, cached via `get_hazard_classifier()` in [`app.py`](../app.py); held-out metrics stored in `.evaluation: HazardModelEvaluation`).
- **Function**: `classify_hazard(reading: Mapping[str, object], *, location_id: str | None = None, thresholds: Mapping[str, float] | None = None, sensor_registry: Mapping[str, str] | None = None, classifier: HazardClassifier | None = None) -> HazardClassification`
- **Behaviour**: Uses `MlHazardClassifier` by default; explicit `thresholds` remain supported for rule overrides. Missing, invalid, or out-of-range inputs always return conservative `"HIGH"`.
- **How Member 2 Integrates**: Place Member 2's package under `ai_models/member2_hazard/`, wrap it with an adapter implementing `HazardClassifier` (`.classify(...) -> HazardClassification`, plus optional `.active_classifier_name`, `.is_fallback_active`, `.is_provisional`, `.evaluation`) preserving `MlHazardClassifier` / `HAZARD_THRESHOLDS` as fallback, and return it from `get_hazard_classifier()`.

### B. Anomaly Detection (AI/ML Lead #1)
- **Package & Adapter**: [`ai_models/member1_anomaly/`](../ai_models/member1_anomaly/) (`detect_sensor_anomaly`, `load_artifact`) wrapped by `Member1AnomalyDetector` in [`core/intelligence.py`](../core/intelligence.py).
- **Protocol & Implementation**:
  ```python
  class AnomalyDetector(Protocol):
      def assess(self, reading: Mapping[str, object] | None) -> AnomalyResult: ...
  ```
  Default class: `Member1AnomalyDetector` (cached via `get_anomaly_detector()` in [`app.py`](../app.py)), with `IsolationForestAnomalyDetector` retained as an explicit fallback if the model artifact is unavailable or incompatible with the installed `scikit-learn` runtime.
- **How AI/ML Integrates**: `Member1AnomalyDetector.assess(reading)` returns `AnomalyResult` preserving score, calibrated threshold, detection source (`isolation_forest`, `range_extreme`), `single_feature` / `multi_feature` pattern, and plain-language explanation. Anomaly status never classifies hazard levels, declares sensors physically faulty, or blocks routes by itself.

### C. Sensor Reliability (AI/ML 2)
- **Function**: `assess_sensor_reliability(reading: Mapping[str, object] | None, *, previous_readings: Sequence[Mapping[str, object]] = (), now: datetime | None = None, sensor_registry: Mapping[str, str] | None = None, value_ranges: Mapping[str, tuple[float, float]] | None = None, stale_after_seconds: int | None = None, frozen_repeat_count: int | None = None) -> SensorReliabilityResult`
- **Current Rules**: Returns `"UNAVAILABLE"` when `reading is None`; `"UNRELIABLE"` on validation error, out-of-range values (`SENSOR_RELIABILITY_RANGES`), future timestamps, age `> 120s` (`SENSOR_STALE_AFTER_SECONDS`), or `5` identical readings across distinct timestamps (`FROZEN_READING_REPEAT_COUNT`).
- **How AI/ML 2 Integrates**: Extend or replace `assess_sensor_reliability` while returning `SensorReliabilityResult(status, issues)`.

### Unified Intelligence Aggregator
- `build_intelligence_outputs(sensor_registry: Mapping[str, str], latest_readings: Mapping[str, Mapping[str, object]], anomaly_detector: AnomalyDetector, *, reading_history: Mapping[str, Sequence[Mapping[str, object]]] | None = None, now: datetime | None = None, thresholds: Mapping[str, float] | None = None) -> list[IntelligenceOutput]`

---

## 6. Routing Interface (CSE)

- **Location**: [`core/routing.py`](../core/routing.py)
- **Status**: **Stable** (`ROUTE_DISTANCE_WEIGHT = 1.0` and `ROUTE_MEDIUM_HAZARD_PENALTY = 25.0` in [`config.py`](../config.py) are **Provisional** demonstration weights).

### Function & Result Structure
```python
@dataclass(frozen=True)
class HazardAwareRoute:
    start_location: str
    available: bool
    selected_exit: str | None
    route_nodes: tuple[str, ...]
    total_cost: float | None
    explanation: str
    blocked_locations: dict[str, str] = field(default_factory=dict)
    avoided_exits: dict[str, str] = field(default_factory=dict)
    blocked_passages: dict[str, str] = field(default_factory=dict)
    unassessed_locations: dict[str, str] = field(default_factory=dict)

def find_hazard_aware_route(
    graph: nx.Graph,
    start: str,
    intelligence_outputs: Iterable[object],
) -> HazardAwareRoute: ...
```
- Blocks `HIGH` hazard, `UNRELIABLE` sensors, `data_available=False`, missing-intelligence monitored nodes, unavailable exits, and unsafe/blocked passages.
- Retains a blocked `start` node solely as origin so occupants can exit without re-entering it.
- Leaves unmonitored nodes traversable and records them in `unassessed_locations`.

---

## 7. Simulation Fallback Behaviour

When EEE hardware, Civil floorplans, or AI/ML models are unavailable:
- **Building**: Default schematic O-shaped building loads from [`config/building.json`](../config/building.json).
- **Sensors**: `generate_simulated_readings(sensor_registry, scenario="normal", step=0, timestamp=None, target_location=None)` in [`core/data.py`](../core/data.py) feeds the identical validation, SQLite (`source="SIMULATION"`), intelligence, and routing pipeline as live hardware.
- **MQTT**: `OFFLINE` and `SIMULATION` modes never require a broker; `HARDWARE` mode reports broker unavailability cleanly without crashing or falling back silently to fake data.
- **Intelligence**: Built-in threshold classifier, synthetic-seeded `IsolationForestAnomalyDetector`, and deterministic reliability checks remain active by default.
