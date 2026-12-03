# SmartEvac

SmartEvac is an academic proof-of-concept foundation for an AI-driven,
single-floor emergency exit guidance prototype. It is not a certified fire
detection or life-safety system.

## Setup

Use Python 3.10 or newer. From the project root, create and activate a virtual
environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents script activation, run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

With the environment activated:

```powershell
streamlit run app.py
```

The dashboard loads an illustrative connectivity model from
`config/building.json` and displays clearly labelled simulated sensor readings.
Physical sensors and certified emergency route guidance are not assumed to be
connected. MQTT hardware mode is optional and requires a configured broker and
firmware that follows the proposed message contract below.
Environmental classification, anomaly detection, and route costs use
experimental demonstration data and assumptions only. Replace the temporary
building model with verified floor-plan and connectivity information before
using it for further development.

The current O-shaped model includes a central courtyard, room and corridor
nodes, explicit graph connections, and schematic Plotly floor-plan boundaries.
Coordinates and displayed room footprints are temporary visual units, not
building measurements. Sensor locations can be assigned with optional
`sensor_ids` on a node; seven illustrative sensors include classroom,
laboratory, and one temporary north-corridor location to demonstrate a corridor
hazard scenario.

The dashboard is organized into system overview, building visualization, sensor
monitoring, environmental intelligence, and evacuation guidance. The building
view is the main visual, with location hazard/reliability colors, installed
sensor outlines, blocked-node marks, a route overlay, and a legend.

The scenario selector offers normal conditions, a classroom smoke increase, a
laboratory HIGH hazard, a corridor HIGH hazard, a missing sensor input, an
invalid sensor input, and a no-safe-route demonstration. Applying a scenario is
an explicit action: generated readings pass through the existing validation
and SQLite ingestion functions, then current stored readings feed intelligence
and routing. Rejected missing/invalid readings are not stored; the dashboard
shows their validation errors and treats the affected sensor as unavailable
for the active session without erasing its valid history. Ordinary reruns do
not add records. Use “Restore normal conditions” to apply fresh normal
readings. All scenario values remain uncalibrated SIMULATED data, not hardware
measurements.

### Repeatable demonstration

1. Select **SIMULATION**, then choose **Restore normal conditions**. Confirm
   seven accepted readings, LOW/reliable sensor results, and an available
   recommended route.
2. Apply **Smoke increase in one classroom** and inspect the building and
   intelligence tabs for the target classroom's MEDIUM result.
3. Apply **High hazard in a laboratory**, then **High hazard in a corridor**.
   The lab scenario should leave an alternative route; the corridor scenario
   should show **NO SAFE ROUTE AVAILABLE**.
4. Apply **One sensor missing or unavailable** and **One sensor producing
   invalid readings** separately. In each, check the validation warning and
   unavailable sensor state; rejected values are not stored.
5. Apply **No safe route available** and verify the explicit route warning and
   simulated indicator state.
6. To demonstrate source separation, switch to **HARDWARE** and connect only
   when a broker is intentionally available. Without live sensor publishers,
   the dashboard reports unavailable hardware and does not fall back to
   simulated values. Switch to **OFFLINE** to confirm hardware is not used.
7. Return to **SIMULATION** and restore normal conditions before concluding.

The simulation figures are demonstration inputs, not measurements. Applying
one scenario appends readings to SQLite; selecting a different scenario
supersedes them as the latest per-sensor readings. Historical rows remain in
their source-specific history. The SQLite database is local runtime state, not
part of the source deliverable.

## MQTT and hardware integration

No teammate-provided ESP32 firmware, circuit/schematic, pin assignments, or
agreed MQTT payload/topic contract were present in the workspace. Therefore,
this integration uses a proposed configurable MQTT contract only; it does not
include pin-specific firmware or claim any physical sensor/LED operation.

The default broker is `127.0.0.1:1883`. Configure it with
`SMARTEVAC_MQTT_HOST`, `SMARTEVAC_MQTT_PORT`, and optionally
`SMARTEVAC_MQTT_USERNAME` / `SMARTEVAC_MQTT_PASSWORD`. The default sensor
subscription is `smartevac/sensors/+/reading`; a device should publish to
`smartevac/sensors/{sensor_id}/reading` using a JSON object such as:

```json
{
  "sensor_id": "S01",
  "smoke": 12,
  "air_quality": 60,
  "temperature": 22.5,
  "humidity": 45,
  "timestamp": "2026-12-04T00:00:00+00:00"
}
```

`sensor_id`, all four numeric measurements, and a timezone-aware ISO-8601
timestamp are required. `room_id` may be included but must match the configured
registry; if omitted, the receiver maps it from `config/building.json`.
Malformed JSON, unknown sensors, mismatched topics/locations, and invalid
readings are reported and not inserted. Delayed valid messages are retained in
hardware history but marked stale and excluded from current route intelligence.
Repeated identical messages are deduplicated persistently. SQLite stores
`SIMULATION` and `HARDWARE` as separate sources; existing rows are migrated as
`SIMULATION`, so old simulator values cannot appear as current hardware data.

Choose **SIMULATION**, **HARDWARE**, or **OFFLINE** in the dashboard. Hardware
mode starts MQTT only when **Connect / reconnect to MQTT** is selected, reports
broker and per-sensor status, and uses only currently communicating hardware
readings. Broker loss or sensor timeouts make those locations unavailable to
the route safety assessment. Offline mode stops an active receiver and does not
use simulated readings. Scenario generation remains available in simulation
mode only. Broker settings are configurable through environment variables;
the topic filter can be overridden with `SMARTEVAC_MQTT_SENSOR_TOPIC`.

The simulated exit-indicator adapter reports normal, updated-route,
no-safe-route, and communication-failure states. `core.hardware` also provides
a configurable MQTT command adapter using `SMARTEVAC_MQTT_INDICATOR_TOPIC`,
but no physical indicator or agreed output message contract was supplied, so
the dashboard does not publish to an assumed device. A successful broker
publish would not prove that an LED physically activated.

Validation status: the software tests and Streamlit AppTest run locally, and
the proposed MQTT receiver has been exercised against a local Mosquitto broker
with synthetic messages. No ESP32 board, sensor, circuit, or LED was available
for physical verification.

SQLite tables are created automatically when the first reading or message event
is recorded. Rejected-message logs retain only bounded metadata, not raw payloads.
The database file is ignored by version control and is not included in the project.

The intelligence layer uses experimental thresholds from `config.py`: one
HIGH-threshold signal, or two MEDIUM-threshold signals together, produce HIGH;
one MEDIUM signal produces MEDIUM; otherwise readings classify LOW. Missing,
invalid, or out-of-range environmental inputs classify HIGH as an unknown
condition, not as confirmation of an observed hazard. These rules are not
certified safety limits. The demonstration thresholds are smoke 20/50, air
quality 100/150, and temperature 30/40 for MEDIUM/HIGH respectively; two
MEDIUM signals also produce HIGH. Values have no hardware calibration or
validated units. The Isolation Forest uses a fixed seed and synthetic normal
demonstration data; its anomaly result is not a sensor-fault diagnosis.
Reliability separately checks validity, broad demonstration ranges, readings
older than 120 seconds, and five identical readings at distinct timestamps.

## Demonstration routing policy

The evacuation guidance section recalculates a minimum-cost route from the
selected building location to the eligible configured exit with the lowest
Dijkstra cost whenever the dashboard reruns. Confirmed HIGH locations and
monitored locations with missing data or reliability other than `RELIABLE` are
excluded. MEDIUM locations
remain traversable with a penalty. LOW locations are traversable. Anomaly status
does not determine route safety. An unavailable/unsafe exit or explicitly
unavailable/unsafe passage can be marked in building configuration edge/node
metadata and will be excluded.

Route costs use an edge's configured `distance` attribute when present;
otherwise schematic node-coordinate distance is used. If a graph has no
coordinates, the fallback distance is 1.0. Distance is multiplied by 1.0 and
each MEDIUM location traversed adds 25.0 demonstration cost units. These values
are configurable in `config.py`, are not experimentally validated, and are not
real-world travel distances or safety weights.

Only monitored locations with current reliable intelligence are classified as
LOW/MEDIUM/HIGH by the routing policy. Unmonitored locations are explicitly
reported as UNASSESSED and remain traversable because the prototype has no data
to assess them; they are not confirmed safe. A blocked or unknown starting
location is allowed only as the route origin to permit leaving it, and cannot
be re-entered. These assumptions can leave undetected hazards or produce
unrealistic paths. This routing prototype is academic only and must not be used
to direct a real evacuation.

## Test

```powershell
python -m pytest
```

## Architecture

- `app.py`: Streamlit dashboard entry point.
- `config.py` and `config/building.json`: central paths and replaceable model.
- `core/data.py`: simulator, shared reading format, validation results,
  source-independent ingestion, and SQLite storage/history queries.
- `core/intelligence.py`: separate experimental hazard classification,
  Isolation Forest anomaly detection, reliability checks, and unified outputs.
- `config.py`: experimental hazard thresholds and broad reliability input ranges;
  none are certified limits or sensor calibration values.
- `core/building.py`: building configuration validation, graph construction,
  connectivity checks, and room, exit, and sensor location lookup.
- `core/routing.py`: legacy unweighted route lookup plus Dijkstra routing with
  demonstration hazard exclusions, route costs, and current-intelligence
  recalculation.
- `core/hardware.py`: Paho MQTT receiver, source-separated validated ingestion,
  duplicate/staleness reporting, and simulated/future MQTT indicator adapters.
- `tests/`: focused tests for the foundational data, building, and routing code.

Data flow: SIMULATION generator or MQTT receiver → shared validation and
source-labelled SQLite storage → independent hazard, anomaly, and reliability
assessments → hazard-aware route calculation → Streamlit visualization and
simulated indicator state. The modules stay in one Python application, and
both inputs use the same sensor-reading structure downstream.
