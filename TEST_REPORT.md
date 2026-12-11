# SmartEvac — Test & QA Execution Report

**Release Branch:** `feat/autonomous-qa-release`  
**Runtime Environment:** Windows 11, Python `3.14.6`, `pytest 9.2.0`, `streamlit 1.68.0`, `scikit-learn 1.9.1`, `plotly 7.2.0`, `networkx 3.7`  
**Status:** **ALL AUTOMATED & BROWSER QA GATES PASSED**

---

## 1. Static Compilation & Automated Pytest Suite

Executed after all final edits (`py_compile` + `pytest -v --durations=10`):

- **`python -m py_compile`**: Exited with code `0` across `app.py`, `config.py`, `core/building.py`, `core/routing.py`, `core/data.py`, `core/hardware.py`, `core/intelligence.py`, `core/snapshot.py`, `ai_models/member1_anomaly/anomaly_detector.py`, and all test files.
- **Full Pytest Suite**: **`115 passed in 160.52s (0:02:40)`** (`0` failed, `0` skipped, `0` errors).
  - `tests/test_core.py`: `90` tests passed (4 `AppTest` UI expectations updated in `tests/test_core.py` to verify `DEF-003` `CONDITIONAL ROUTE` warnings instead of pre-DEF-003 green `SAFE ROUTE AVAILABLE` banners on unmonitored-corridor / uncertain-origin paths).
  - `tests/test_hardware.py`: `18` tests passed.
  - `tests/test_qa_release.py`: `7` comprehensive defect, multi-session concurrency, CSV/PDF report, MQTT packet counter, and latency tests passed.

### Measured Latency Benchmarks (Warm Execution)

| Benchmark | Measured Result | Target Threshold | Result |
|---|---|---|---|
| Combined ML Inference (Member 1 + Hazard Classifier, single sample) | **`60.21 ms`** | `< 200 ms` | **PASS** |
| Single-Origin Hazard-Aware Route (`find_hazard_aware_route`) | **`3.69 ms`** | `< 500 ms` | **PASS** |
| Atomic Snapshot Assembly (`build_dashboard_snapshot` incl. 21 multi-room routes & exit adapter) | **`20.07 ms`** | `< 500 ms` | **PASS** |
| Warm Streamlit `AppTest` Dashboard Render | **`< 3.5 s`** | `< 3.5 s` | **PASS** |

---

## 2. Live Chromium Browser QA (`http://localhost:8511`)

Verified live in headless Chromium across two passes (initial full audit + targeted post-fix re-verification):

- **Console & Streamlit Runtime Errors**: `0` console errors and `0` `[data-testid="stException"]` errors.
- **Interactive Flows Verified**:
  1. Initial startup disclaimer & snapshot banner; **Initialize Demonstration** cleared stale state to `7 / 7` operational sensors and isolated session ID (`SIMULATION (b134cce70858)`).
  2. **Combined Emergency** triggered `C-N` HIGH hazard + `R04` degraded reliability + `EXIT-N` blockage + **`NO ELIGIBLE ROUTE IDENTIFIED`** banner without `"shelter-in-place"` text; **Restore normal conditions** cleanly reset the scenario dropdown back to `Scenario 1 — Normal Building Operation`.
  3. **Multi-room route analysis** rendered all `21` monitored/egress spaces cleanly inside its panel without horizontal overflow.
  4. **Tab 1 (Environmental monitoring)**: All 4 time-series charts and normalized Room Comparison bar chart verified; clearing `Filter sensors / rooms` showed explicit empty state + **Select all sensors** button restore.
  5. **Tab 2 (Sensor monitoring & history)**: 13-column current sensor table and 7-column historical readings table verified.
  6. **Tab 3 (Environmental intelligence)**: **Member 1 Hybrid Isolation Forest** verified `PRIMARY`; **Provisional ML Hazard Classifier** verified `PROVISIONAL` with class P/R/F1 & `3x3` confusion matrix; `R01 · S01` feature threshold breakdown inspected.
  7. **Tab 4 (Incident & activity timeline)**: **CSV / PDF Download** buttons and **Emergency Replay** snapshot selector (`Frame #1..6`) verified.
- **Responsive Viewports Verified** (`scrollWidth` / container widths within viewport, `Dark` & `Light` themes):
  - `1920x1080` Desktop (Dark & Light)
  - `1366x768` Laptop (Dark & Light)
  - `768x1024` Tablet (`3x2` KPI grid, scrollable tab bar)
  - `390x844` Mobile (2-col header wrap, 1-col KPI stack)
  - `360x800` Narrow Mobile (separated `EXIT-N` label above marker, wrapped `CENTRAL / OPEN / COURTYARD` label inside courtyard, zero overlap on shortened `Room comparison (% medium threshold)` bar chart)

### Visual Defects Found & Fixed During Browser QA
1. Initial Room Comparison bar chart y-axis title touched chart title at `1366px` and clipped at `360px` -> shortened title/y-axis label and increased top margin (`t: 54`); **verified fixed in Chromium**.
2. `NO ELIGIBLE ROUTE` KPI value truncated with ellipsis at `1366px` -> switched `.se-kpi strong` to `clamp(...)` wrapping; **verified fixed in Chromium**.
3. Switching `Dark` -> `Light` briefly left collapsed `stExpander` headers dark until next interaction -> added direct hex `!important` styling on `[data-testid="stExpander"]` summaries and inline `<code>` pills; **verified fixed immediately on switch in Chromium**.
4. At `360x800`, `EXIT-N` touched `FAC01` and `CENTRAL OPEN COURTYARD` extended across courtyard box borders -> moved north exit text to `top center` and wrapped courtyard text at `9px` font; **verified fixed in Chromium**. *(Minor remaining cosmetic observation at extreme `360px` zoom only: bottom tip of green exit halo diamond ring touches `FAC01` label margin and bottom baseline of `COURTYARD` touches bottom courtyard border.)*
