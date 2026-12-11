# SmartEvac — Changelog

## Release Candidate (`feat/autonomous-qa-release`)

### Fixed Defects
- **DEF-001**: Pinned verified dependencies (`scikit-learn==1.9.1`, `joblib==1.6.0`, `streamlit==1.68.0`, `plotly==7.2.0`, `networkx==3.7`, `pandas==3.1.2`, `numpy==2.5.5`, `paho-mqtt==2.2.0`, `pytest==9.2.0`) in `requirements.txt` and added `_check_metadata_sklearn_version()` preflight validation before `joblib.load()` in `ai_models/member1_anomaly/anomaly_detector.py` with explicit `ModelHealthStatus` fallback reporting.
- **DEF-002**: Added standardized `load_hazard_classifier()` integration slot, `ModelHealthStatus` lifecycle telemetry, and per-class Precision/Recall/F1 + `3x3` confusion matrix reporting on synthetic held-out splits in `core/intelligence.py`.
- **DEF-003**: Separated `RouteStatus` (`ROUTE_AVAILABLE`, `CONDITIONAL_ROUTE`, `NO_ELIGIBLE_ROUTE`, `DATA_UNAVAILABLE`), `origin_uncertain`, `uses_unassessed_locations`, and exit-indicator `CONDITIONAL_ROUTE` / `DATA_UNAVAILABLE` states in `core/routing.py` and `core/hardware.py`.
- **DEF-004**: Replaced unvalidated `"shelter-in-place / external intervention"` strings with explicit `"NO ELIGIBLE ROUTE IDENTIFIED"` and academic proof-of-concept disclaimers across `app.py`.
- **DEF-005**: Fixed `Restore normal conditions` and `Reset scenario` state synchronization via `_pending_ui_sync` applied prior to widget instantiation plus `st.rerun()`.
- **DEF-006**: Added atomic `DashboardSnapshot` assembly (`core/snapshot.py`) so KPIs, digital twin, routing, intelligence, and timeline always render the same snapshot version without multi-stage bleed.
- **DEF-007**: Added **Initialize Demonstration (isolated fresh session)** button and `session_id`-scoped `SIMULATION` SQLite reads/writes in `core/data.py` so stale startup telemetry clears per session without erasing historical DB rows.
- **DEF-008**: Fixed empty `Filter sensors / rooms` behavior to display an explicit empty state + **Select all sensors** button instead of falling back silently to all charts.
- **DEF-009 / AUD-003**: Removed global 4s simulation polling interrupts while preserving delta-triggered 4s live polling strictly scoped to active `HARDWARE` connections (`_hardware_live_poll_fragment`), plus automatic TLS `tls_set()` on port `8883` and `SMARTEVAC_ALLOW_PUBLIC_HARDWARE_CONTROLS`.
- **DEF-010**: Eliminated `"EXIT EXIT-N"` duplicate label, standardized UTC timezone labels, normalized room comparison bar charts (`% Med. threshold`), and removed internal phase copy.
- **AUD-001 / AUD-002 / AUD-004 / AUD-005**: Fixed `360px` Digital Twin `FAC01`/`EXIT-N` halo & courtyard box positioning; removed PDF `multi_room_routes[:16]` truncation and Unicode `?` substitution (`_normalize_pdf_text`); tightened UI test route assertions; added bar-chart legend breathing room (`b=122`, `y=-0.34`).

### Added Features
- **Feature A — Multi-Room Route Analysis (`compute_multi_room_routes`)**: Deterministic all-room egress table inside `Evacuation guidance`.
- **Feature B — Emergency Replay**: Bounded read-only snapshot history inspector inside `Incident & activity timeline`.
- **Feature C & D — Model Health & Explainable Intelligence**: Primary/Provisional/Fallback lifecycle telemetry, latency tracking, confusion matrix, and per-sensor feature threshold comparisons.
- **Feature E — Simulation Reports**: Built-in **CSV** (`simulation_report_csv`) and **PDF 1.4** (`simulation_report_pdf`) download buttons.
- **Feature F — Hardware Packet & State Clarity**: MQTT `accepted_count` / `duplicate_count` / `rejected_count` counters and simulated vs physical indicator clarity.
