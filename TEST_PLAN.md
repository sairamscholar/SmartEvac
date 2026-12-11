# SmartEvac — Verification & Test Plan

## 1. Objectives

Validate functional correctness, schema/telemetry validation, AI/ML separation and fallback resilience, hazard-aware routing determinism, SQLite source/session isolation, Streamlit UI interaction, cross-theme/responsive layout (`360px`–`1920px`), and latency bounds prior to release staging.

## 2. Test Layers & Responsibilities

| Layer | Suite / File | Coverage Focus |
|---|---|---|
| **Static Compilation** | `python -m py_compile` | Syntax & import sanity across `app.py`, `config.py`, `core/*.py`, `ai_models/member1_anomaly/*.py`, `tests/*.py` |
| **Core, Building, Data & Intelligence** | `tests/test_core.py` | Validation bounds, SQLite round-trips & migrations, graph connectivity, route selection & penalties, Member 1 integration & fallback, provisional hazard classifier, 3-way separation, AppTest dashboard workflows |
| **Hardware & MQTT Integration** | `tests/test_hardware.py` | Topic matching, malformed/NaN payload rejection, duplicate packet handling, disconnect/reconnect resilience, stale hardware timeout, DB failure tolerance, Streamlit `HARDWARE`/`OFFLINE` mode isolation |
| **Release QA & Advanced Features** | `tests/test_qa_release.py` | `DEF-001` Cython/sklearn mismatch fallback, `DEF-002` P/R/F1 + 3x3 confusion matrix, `DEF-003` separated `RouteStatus`, `DEF-004`–`DEF-010` dashboard AppTest workflows, concurrent `session_id` isolation, Multi-Room routing determinism, CSV/PDF reports, MQTT counters, latency benchmarks |
| **Live Browser Visual & Responsive QA** | Chromium via Playwright (`http://localhost:8511`) | Dark & Light theme switching, `Initialize Demonstration`, `Combined Emergency` -> `Restore normal conditions` sync, Multi-room matrix, Tabs 1–4, empty sensor filter restore, viewports `1920x1080`, `1366x768`, `768x1024`, `390x844`, `360x800` |

## 3. Acceptance Gates

1. Zero `py_compile` errors.
2. `100%` pass rate across all `115` pytest test cases (`tests/test_core.py`, `tests/test_hardware.py`, `tests/test_qa_release.py`).
3. Zero uncaught Streamlit exceptions and zero console errors in live Chromium sessions.
4. No unintended horizontal overflow (`scrollWidth <= innerWidth`) across tested viewports (`360px` through `1920px`).
5. Warm latency thresholds met: ML inference `< 200 ms`, single routing lookup `< 500 ms`, snapshot build `< 500 ms`, warm AppTest dashboard rerun `< 3.5 s`.
