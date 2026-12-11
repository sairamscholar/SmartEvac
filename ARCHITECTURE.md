# SmartEvac — System Architecture

## 1. Architectural Overview

SmartEvac uses a modular single-process Python architecture backed by SQLite, NetworkX, Scikit-learn, Plotly, and Paho-MQTT, orchestrated cleanly around an **atomic snapshot boundary (`core/snapshot.py`)** consumed by the Streamlit presentation layer (`app.py`).

```text
  [Simulation Generator] ──(SIMULATION + optional session_id)──┐
                                                               ▼
  [MQTT Receiver (paho-mqtt)] ──(HARDWARE)──► [Validation & SQLite (core/data.py)]
                                                               │
                                                               ▼
                                          [Three Independent Intelligence Engines]
                                           ├── Member 1 Anomaly Adapter (PRIMARY / FALLBACK)
                                           ├── Hazard Classifier Slot (PROVISIONAL / GUARD)
                                           └── Sensor Reliability Checks (Freshness, Freeze, Range)
                                                               │
                                                               ▼
                                          [Routing Engine (core/routing.py)]
                                           ├── Primary Route + Separated RouteStatus
                                           ├── Alternative Exit Route
                                           └── Multi-Room Egress Matrix
                                                               │
                                                               ▼
                                          [Atomic DashboardSnapshot (core/snapshot.py)]
                                           └── Header · KPIs · Digital Twin · Inspector · Tabs · Replay · Reports
```

---

## 2. Core Layer Boundaries

### 2.1 Building Model (`config/building.json`, `core/building.py`)
- Single authoritative building configuration shared identically by NetworkX graph routing and the Plotly floor-plan renderer.
- Validates node uniqueness, required exits (`>= 2`), coordinate structure, room types (`ROOM_TYPES`), and graph connectivity.
- `apply_runtime_blockages()` returns a non-mutating copy of the base graph excluding operator-blocked exits and passages.

### 2.2 Telemetry & Persistence (`core/data.py`)
- **Strict Validation**: Enforces required keys (`sensor_id`, `room_id`, `smoke`, `air_quality`, `temperature`, `humidity`, `timestamp`, `source`), rejects `NaN`/`Inf`, rejects naive timestamps without timezone offsets, validates registry membership (`sensor_id -> room_id`), and enforces `SENSOR_RELIABILITY_RANGES`.
- **Source & Session Isolation**:
  - `SIMULATION` and `HARDWARE` rows share schema accountability with an indexed `source` column (`CHECK (source IN ('SIMULATION', 'HARDWARE'))`) and nullable `session_id`.
  - Interactive multi-user sessions initialized via **Initialize Demonstration** scope `SIMULATION` reads/writes cleanly to a session UUID while keeping unscoped/other-session telemetry intact. `HARDWARE` ignores `session_id`.
- **Transactional Batch Writes**: `ingest_sensor_readings_batch()` commits valid rows atomically inside a SQLite transaction, logging rejected rows cleanly without partial commits.

### 2.3 Intelligence Independence (`core/intelligence.py`, `ai_models/member1_anomaly/`)
Three independent signals never overwrite each other:
1. **Member 1 Anomaly (`Member1AnomalyDetector`)**: Wraps `ai_models/member1_anomaly.detect_sensor_anomaly()`. Performs a sibling `model_info.json` scikit-learn version check (`sklearn.__version__`) **before** invoking `joblib.load()`, preventing Cython `_tree.Tree.__cinit__` deserialization crashes across mismatched wheels. Falls back cleanly to `IsolationForestAnomalyDetector` while exposing failure details in `ModelHealthStatus`.
2. **Hazard Classification (`load_hazard_classifier()`)**: Standardized integration boundary currently populated by the provisional Random Forest (`MlHazardClassifier`) plus deterministic threshold safety guard (`HAZARD_THRESHOLDS`). Tracks held-out synthetic metrics, per-class P/R/F1, and 3x3 confusion matrix.
3. **Sensor Reliability (`assess_sensor_reliability()`)**: Evaluates missing readings, `> 120s` staleness, frozen sequences (`>= 5` consecutive unchanged vectors), and numeric validity. Untrusted sensors are prevented from being treated as confirmed safe (`LOW`), regardless of raw model score.

### 2.4 Evacuation Routing (`core/routing.py`)
- **Edge Costs**: Uses `distance * 1.0` plus `25.0` schematic cost per `MEDIUM` hazard node traversed (`HIGH` and `UNRELIABLE`/`UNAVAILABLE` monitored nodes are excluded except as an uncertain origin to permit departure without re-entry).
- **Separated `RouteStatus` Classifications**:
  - `ROUTE_AVAILABLE`: Path exists; origin and every node along the path are monitored, `RELIABLE`, and `LOW` hazard.
  - `CONDITIONAL_ROUTE`: Path exists, but involves `origin_uncertain`, `uses_medium_hazard_locations`, or `uses_unassessed_locations` (unmonitored corridors/intersections/exits). Never labeled unconditionally safe.
  - `NO_ELIGIBLE_ROUTE`: At least some monitored reliability exists, or explicit constraints block all egress paths.
  - `DATA_UNAVAILABLE`: All monitored locations lack current/reliable data and no path can be safely resolved.

### 2.5 Hardware Connectivity (`core/hardware.py`)
- Non-blocking `MqttSensorReceiver` parses topic (`smartevac/sensors/+/reading`), deduplicates duplicate readings by `(sensor_id, timestamp)` without rejecting valid duplicates silently, and records `accepted_count`, `duplicate_count`, and `rejected_count`.
- `SimulatedExitIndicatorAdapter` maintains state separation (`NORMAL`, `ROUTE_UPDATED`, `CONDITIONAL_ROUTE`, `NO_SAFE_ROUTE`, `DATA_UNAVAILABLE`, `COMMUNICATION_FAILURE`), explicitly marking physical delivery unverified when no hardware indicator broker is confirmed.

### 2.6 Atomic UI Snapshots & Exports (`core/snapshot.py`, `app.py`)
- Every Streamlit rerun assembles a single immutable `DashboardSnapshot` before rendering any operational panel, eliminating intermediate multi-stage UI drift (**DEF-006**).
- Bounded read-only replay frames (`_snapshot_replay_history`, up to 30 frames) allow inspecting historical simulation states without modifying SQLite or live telemetry.
- Pre-widget `_pending_ui_sync` staging guarantees scenario reset and sensor-filter restore actions synchronize dropdowns and multiselect widgets cleanly before widget instantiation.
