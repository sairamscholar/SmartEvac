# SmartEvac — AI-Driven Smart Emergency Evacuation Prototype

> **ACADEMIC PROOF OF CONCEPT ONLY**: SmartEvac is an academic multidisciplinary software prototype integrating environmental telemetry monitoring, Isolation Forest anomaly detection, provisional hazard classification, deterministic sensor reliability gating, dynamic Dijkstra routing, an interactive digital twin, and controlled emergency scenario simulation. **It is not a certified fire detection or life-safety system and must not be used to direct actual emergency evacuations.**

---

## Key Capabilities

- **Live Single-Floor Digital Twin (`config/building.json`)**: Interactive Plotly visualization of the 24-node O-shaped academic floor plan (`R01`–`R06`, `LAB01`–`LAB02`, `FAC01`, `STF01`, `STO01`, `COM01`, corridors `C-N`/`C-S`/`C-E`/`C-W`/`C-COURT`, intersections, central courtyard, `EXIT-N`, and `EXIT-S`) with non-color hazard/reliability markers, origin & exit halos, primary & alternative route overlays, and blocked passage/exit indicators.
- **Independent Three-Layer Intelligence (`core/intelligence.py`)**:
  1. **Member 1 Anomaly Detection (`ai_models/member1_anomaly/`)**: Hybrid Isolation Forest + extreme-value detector evaluating unusual combinations of `temperature`, `humidity`, `smoke`, and `air_quality` (`NORMAL`, `ANOMALOUS`, `NOT_ASSESSED`) with scikit-learn version preflight validation and automatic fallback.
  2. **Provisional Hazard Classification**: Synthetic-trained Random Forest + deterministic threshold safety guard (`LOW`, `MEDIUM`, `HIGH`), replaceable cleanly via `load_hazard_classifier()` when Member 2 submits their final model.
  3. **Deterministic Sensor Reliability**: Independent freshness (`> 120s` stale threshold), range, NaN/Inf, missing-field, and frozen-repeat (`>= 5`) checks separating telemetry trust (`RELIABLE` vs `UNRELIABLE` / `UNAVAILABLE`) from hazard severity.
- **Hazard-Aware Routing & Multi-Room Matrix (`core/routing.py`)**: Deterministic Dijkstra path selection supporting runtime exit/passage blockages, explicit route state separation (`ROUTE_AVAILABLE`, `CONDITIONAL_ROUTE`, `NO_ELIGIBLE_ROUTE`, `DATA_UNAVAILABLE`), origin uncertainty disclosures, alternative exit calculation, and all-room egress matrix analysis.
- **Atomic Snapshot State & Emergency Replay (`core/snapshot.py`)**: Centralized `DashboardSnapshot` consumed uniformly across header KPIs, routing, digital twin, alerts, environmental trends, and timeline, plus read-only snapshot history replay and **CSV / PDF simulation report export**.
- **Session-Isolated Simulation & Hardware MQTT Separation (`core/data.py`, `core/hardware.py`)**: Strict `SIMULATION` vs `HARDWARE` vs `OFFLINE` data segregation, transactional SQLite batch ingestion, optional public session isolation via **Initialize Demonstration**, and hardware MQTT packet accounting (`accepted`, `duplicate`, `rejected`).
- **Dual Enterprise Themes & Responsive Layout (`app.py`)**: Graphite & Teal Dark and Light themes verified across `360px`, `390px`, `768px`, `1366px`, and `1920px` viewports.

---

## Quick Start (Local Development)

Requires **Python 3.14** (verified on `3.14.6` with pinned dependencies in `requirements.txt`):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Verification

```powershell
.\.venv\Scripts\python.exe -m py_compile app.py config.py core\*.py ai_models\member1_anomaly\*.py tests\*.py
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified regression suite: **`115 passed`** (`tests/test_core.py`, `tests/test_hardware.py`, `tests/test_qa_release.py`).

---

## Repository Structure

| Path | Responsibility |
|---|---|
| `app.py` | Streamlit Command Centre UI, Graphite & Teal Dual Theme CSS, digital twin rendering, interactive scenario controls, tabs, and replay |
| `config.py` | Runtime configuration, experimental hazard thresholds, sensor sanity bounds, schematic routing weights, and MQTT defaults |
| `config/building.json` | Single authoritative schematic building topology (24 nodes, edges, coordinates, exits, sensor mapping) |
| `core/building.py` | JSON validation, NetworkX graph construction, connectivity verification, runtime blockage application |
| `core/data.py` | Telemetry schema validation, transactional SQLite ingestion, `SIMULATION` session isolation, stale/history queries |
| `core/intelligence.py` | Member 1 anomaly adapter + fallback, provisional RF hazard classifier + guard, reliability checks, lifecycle `ModelHealthStatus` |
| `core/routing.py` | `RouteStatus` model, hazard-aware Dijkstra routing, uncertainty flags, alternative routes, `compute_multi_room_routes` |
| `core/hardware.py` | Paho-MQTT non-blocking subscriber, JSON topic validation, packet counters, `SimulatedExitIndicatorAdapter` |
| `core/snapshot.py` | Atomic `DashboardSnapshot` assembler and pure-Python CSV / PDF simulation report generator |
| `ai_models/member1_anomaly/` | Integrated Member 1 Isolation Forest model artifact (`sklearn 1.9.1`), preflight check, configuration, and synthetic training/eval scripts |
| `tests/` | Automated unit, integration, AppTest UI, MQTT, defect regression, and performance tests (`115` tests) |
| `docs/INTEGRATION_CONTRACTS.md` | Cross-team schemas and replacement boundaries (Civil, EEE, AI/ML 1, AI/ML 2) |

---

## Documentation Index

- [Architecture Specification](ARCHITECTURE.md)
- [Implementation Plan](IMPLEMENTATION_PLAN.md)
- [Defect Register (DEF-001 to DEF-010)](DEFECT_REGISTER.md)
- [Test Plan](TEST_PLAN.md) & [Test Report](TEST_REPORT.md)
- [ML Model Validation & Limitations](MODEL_VALIDATION.md)
- [Known Limitations](KNOWN_LIMITATIONS.md)
- [Deployment Guide](DEPLOYMENT_GUIDE.md)
- [Operator User Guide](USER_GUIDE.md)
- [Changelog](CHANGELOG.md)
