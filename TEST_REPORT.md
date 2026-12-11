# SmartEvac — Independent Release Audit Test & Coverage Report

**Branch Audited:** `feat/autonomous-qa-release`  
**Audit Environment:** Clean temporary Python `3.14.6` virtual environment built from pinned `requirements.txt` (`pip check`: `No broken requirements found.`)  
**Status:** **CONDITIONAL GO — SOFTWARE VERIFIED (`118/118` TESTS PASSING); CLOUD DEPLOYMENT REQUIRES PYTHON 3.14 SETTING**

---

## 1. Clean Environment & Dependency Verification

- Installed `requirements.txt` cleanly into an isolated temporary Python `3.14.6` environment (`%TEMP%\smartevac-audit-venv`):
  - `streamlit==1.68.0`, `networkx==3.7`, `plotly==7.2.0`, `pandas==3.1.2`, `numpy==2.5.5`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `paho-mqtt==2.2.0`, `pytest==9.2.0`
  - `pip check` result: **`No broken requirements found.`**
- Direct Member 1 inference verification (`ai_models/member1_anomaly/model/isolation_forest.joblib`):
  - Runtime `scikit-learn 1.9.1` matched artifact metadata (`sklearn_version == "1.9.1"`).
  - `Member1AnomalyDetector` active detector: **`Member 1 Hybrid Isolation Forest (smartevac_anomaly)`** (`is_fallback_active = False`, `lifecycle_status = 'PRIMARY'`, measured latency `61.68 ms`).
  - Verified outputs: Normal reading (`score=0.3895`, `threshold=0.6049`, `NORMAL`), Extreme smoke `450.0` (`ANOMALOUS`, `detected_by='range_extreme'`, `pattern='single_feature'`).

---

## 2. Full Regression Suite & Code Coverage (Clean Python 3.14 Venv)

Executed after final code edits (`py_compile` + `coverage run -m pytest -v --durations=10`):

- **`python -m py_compile`**: Exit code `0` across all modules and test suites.
- **Full Pytest Suite**: **`118 passed in 190.41s (0:03:10)`** (`0` failed, `0` skipped, `0` errors).
  - `tests/test_core.py`: `90 passed` (10 route-status assertions tightened cleanly to require `"CONDITIONAL ROUTE"` or `"ROUTE AVAILABLE"` context alongside the selected exit).
  - `tests/test_hardware.py`: `18 passed`
  - `tests/test_qa_release.py`: `10 passed` (including custom disconnected/simultaneous-blockage routing fixtures, rapid transition snapshot consistency, TLS port `8883` + public hardware lock gate, freshness 119s/121s boundaries, and multi-page PDF export validation).

### Per-Module Statement Coverage

| Module | Statements | Missed | Coverage | Note |
|---|---:|---:|---:|---|
| `ai_models/member1_anomaly/__init__.py` | 2 | 0 | **100%** | Package entry point |
| `ai_models/member1_anomaly/config.py` | 7 | 0 | **100%** | Package configuration |
| `core/routing.py` | 221 | 12 | **95%** | Critical routing (`>= 90%` met) |
| `core/snapshot.py` | 143 | 7 | **95%** | Atomic snapshot & PDF/CSV exports (`>= 90%` met) |
| `ai_models/member1_anomaly/anomaly_detector.py` | 82 | 7 | **91%** | Model loading, preflight, inference (`>= 90%` met) |
| `core/data.py` | 307 | 30 | **90%** | Validation, SQLite DB, simulation & sessions (`>= 90%` met) |
| `core/intelligence.py` | 504 | 52 | **90%** | Reliability, M1 adapter, provisional RF & guard (`>= 90%` met) |
| `app.py` | 1459 | 169 | **88%** | Streamlit Command Centre UI |
| `core/hardware.py` | 352 | 45 | **87%** | Paho MQTT client network callbacks & adapters |
| `core/building.py` | 129 | 18 | **86%** | Building JSON schema validation branches |
| Offline training/eval scripts (`demo_examples.py`, `evaluate.py`, `generate_data.py`, `train.py`) | 101 | 101 | **0%** | Non-runtime offline M1 scripts |
| **TOTAL (All Measured Files)** | **3307** | **441** | **87%** | Critical runtime target (`>=90%` on routing, telemetry, reliability, model integration, DB/sim, snapshots) achieved |

---

## 3. Concurrent Browser Isolation & Export Audit (`http://localhost:8512`)

Verified live via two simultaneous Chromium subagent sessions served from the clean Python `3.14` venv:

- **Session A (`46a65bb33996`)**: Executed `Combined Emergency` (held cleanly >5s without interference), `Reset scenario`, `Escalating Emergency` Stages 1 -> 2 -> 3, and `Smoke Hazard` (`R01`), then exported both CSV and PDF reports. All `8` Emergency Replay frames matched Session A transitions chronologically without mixed-stage leakage.
- **Session B (`f12c5ee2f935`)**: Simultaneously initialized and held `7 / 7` operational sensors, `0` active hazards, `0` blocked exits, active `EXIT-N` route, and Session B-only timeline events throughout the entire concurrent run.
- **Export Inspection**:
  - CSV (`smartevac_report_SNAP-0011-89B6AA.csv`, `4512` bytes) verified directly: matched `Session ID: 46a65bb33996`, `Scenario 2 — Smoke Hazard`, `S01 smoke=28.0 / MEDIUM`, `Member 1 PRIMARY (sklearn-1.9.1)`, UTC timestamp, and multi-room paths.
  - Initial PDF (`smartevac_report_SNAP-0012-F470A9.pdf`, `4031` bytes) inspection uncovered two formatting bugs (`multi_room_routes[:16]` truncation and Unicode em-dash `?` substitution), both fixed in `core/snapshot.py` (`AUD-002`) and regression-tested cleanly (`118/118`).

---

## 4. Responsive Dual-Theme Browser QA

- Viewports verified cleanly (`0` console errors, `0` Streamlit exceptions, `0` horizontal overflow): `1920x1080` (Dark), `1366x768` (Dark & Light), `768x1024` (Light), `390x844` (Light), `360x800` (Dark & Light).
- Verified `AUD-001` fix at `360x800`: `FAC01` label sits cleanly below its marker with zero overlap against `EXIT-N` or the green Selected Exit diamond halo, and `CENTRAL OPEN / COURTYARD` sits cleanly inside the courtyard box.
