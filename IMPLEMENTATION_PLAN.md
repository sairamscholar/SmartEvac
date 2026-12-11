# SmartEvac — Implementation Plan & Completed Execution Record

## Phase Breakdown & Verified Status

| Phase | Scope | Key Modules Modified / Created | Status |
|---|---|---|---|
| **Phase 0** | Protected backup & baseline inspection | Tag `backup/pre-autonomous-baseline` at `master` (`e960eff`), branch `feat/autonomous-qa-release` | Completed |
| **Phase 1** | Root-cause reproduction of `DEF-001` through `DEF-010` | Reproduced `_tree.Tree.__reduce__()` 3-arg tuple vs 4-arg Cython mismatch; verified absence of Member 2 files; audited UI state & text | Completed |
| **Phase 2** | Dependency pinning & ML lifecycle hardening (`DEF-001`, `DEF-002`, Features C/D) | `requirements.txt`, `ai_models/member1_anomaly/anomaly_detector.py`, `core/intelligence.py` | Completed |
| **Phase 3** | Routing `RouteStatus`, multi-room matrix, DB session isolation, snapshot & report engine (`DEF-003`, `DEF-006`, `DEF-007`, Features A/E/F) | `core/routing.py`, `core/data.py`, `core/hardware.py`, `core/snapshot.py` | Completed |
| **Phase 4 & 5** | Streamlit Command Centre UI sync, empty sensor filter, non-color map cues, replay, model health UI, CSV/PDF download, dual-theme & responsive CSS (`DEF-004`–`DEF-010`, Features A–F) | `app.py` | Completed |
| **Phase 6** | Comprehensive automated regression & benchmark suite | `tests/test_core.py` (DEF-003 expectation alignment), `tests/test_qa_release.py` (`115` total tests passing) | Completed |
| **Phase 7** | Live Chromium QA across `360px`–`1920px` viewports, Dark & Light themes, visual defect resolution & re-verification | `app.py` (KPI wrap, Light expander immediate contrast & `<code>` pills, chart title spacing, 360px Digital Twin label separation) | Completed |
| **Phase 8** | Full technical & operational documentation + clean release branch commit | All 11 root markdown documents (`README.md`, `ARCHITECTURE.md`, `DEFECT_REGISTER.md`, etc.) | Completed |

---

## Replacement Readiness for Pending Team Contributions

- **Member 2 Hazard Model (`ai_models/member2_hazard/`)**: Plug into `load_hazard_classifier()` inside `core/intelligence.py` implementing `.classify(reading)`, `.health_status()`, and `.evaluation`, preserving the threshold safety guard.
- **Civil Building Geometry**: Update `config/building.json` preserving node IDs, connectivity, and sensor bindings validated automatically by `core/building.load_building_config()`.
- **EEE ESP32 Telemetry / Indicators**: Publish JSON readings matching `docs/INTEGRATION_CONTRACTS.md` to `smartevac/sensors/+/reading` using `source="HARDWARE"`.
