# SmartEvac — Operator User Guide

## 1. Getting Started (`SIMULATION` Mode)

1. Launch the dashboard (`streamlit run app.py`) and review the academic disclaimer banner and top `Snapshot ID · UTC` timestamp.
2. If prior simulation records in SQLite are older than `120s`, click **Initialize Demonstration (isolated fresh session)** under the scenario controls to start a fresh, session-isolated baseline across all `7` sensors (`S01`–`S07`) without deleting historical records.
3. Toggle **Theme** (`Dark` / `Light`) in the top-right corner at any time; your active scenario, sensor filter, and session state remain intact.

---

## 2. Running Preset Emergency Scenarios

Expand **Scenario demonstration centre — preset emergency demonstrations**:

1. **Scenario 1 — Normal Building Operation**: Restores baseline readings across all 7 monitored nodes and clears scenario blockages.
2. **Scenario 2 — Smoke Hazard**: Injects elevated smoke in a chosen room/corridor (`Smoke Hazard`) and highlights hazard indicators on the Digital Twin.
3. **Scenario 3 — Escalating Emergency**: Starts at `Stage 1 (Moderate)` and enables **Advance escalation stage** (`Stage 2 (Worsening)` -> `Stage 3 (Critical HIGH)`) to observe progressive rerouting.
4. **Scenario 4 — Blocked Emergency Exit**: Blocks `EXIT-N`, `EXIT-S`, or any passage at runtime and triggers alternative exit selection.
5. **Scenario 5 — Sensor Failure**: Demonstrates missing, invalid, stale, or frozen telemetry handling (`UNTRUSTED` / conservative avoidance).
6. **Scenario 6 — Combined Emergency**: Combines a critical environmental hazard, a degraded sensor, and an exit blockage simultaneously; use **Critical (No Eligible Route)** or **Reroute South** presets.

Click **Reset scenario** or **Restore normal conditions** at any time to synchronize controls back to `Normal Building Operation` and clear temporary blockages.

---

## 3. Reading the Dashboard Panels

- **Live Building Digital Twin**: Displays hazard colors paired with non-color shape markers (`LOW` circle, `MEDIUM` triangle-up, `HIGH` octagon, `UNRELIABLE` triangle-down, `UNASSESSED` dotted open square), **Start location** ring, **Selected exit** green diamond, active **Blue** route arrows, dashed **Alternative route**, and **Red X** blocked overlays.
- **Location Inspector**: Select any room, corridor, intersection, or exit below the map to view sensor readings, hazard tier, anomaly score, reliability status, and routing role.
- **Evacuation Guidance**: Shows separated route classifications (`ROUTE_AVAILABLE`, `CONDITIONAL_ROUTE` with uncertainty disclosure, or `NO_ELIGIBLE_ROUTE`), alternative routes, and the **Multi-room route analysis** table across all monitored/egress spaces.
- **Tabs**:
  - **Environmental monitoring**: Filter by time window (`UTC`) and sensors (`Filter sensors / rooms`), inspect Smoke / AQ / Temperature / Humidity trends against `Medium`/`High` lines, and review normalized **Room comparison (% medium threshold)** bars.
  - **Sensor monitoring & history**: Inspect current reliability table and historical UTC records per sensor.
  - **Environmental intelligence**: View **Model health & synthetic evaluation metrics** (Member 1 `PRIMARY`/`FALLBACK`, Provisional Hazard `P/R/F1` & `3x3` confusion matrix) and expand individual sensors to inspect threshold feature values.
  - **Incident & activity timeline**: Export **Simulation Report (CSV)** or **Simulation Report (PDF)**, inspect **Emergency Replay** snapshots (read-only), and audit session events vs historical hardware MQTT events.

---

## 4. `HARDWARE` and `OFFLINE` Modes

Switch **Operating mode** to **HARDWARE** only when an authorized MQTT broker matching `docs/INTEGRATION_CONTRACTS.md` is reachable. Packet statistics (`accepted`, `duplicate`, `rejected`) and last arrival UTC timestamp appear automatically; exit indicator telemetry clearly distinguishes simulated/commanded states from unverified physical hardware actuation.
