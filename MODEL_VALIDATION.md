# SmartEvac — AI/ML Model Validation & Responsibility Boundaries

> **CRITICAL DISCLOSURE**: Both active ML components are trained and evaluated **strictly on synthetic demonstration datasets**. These metrics verify software behavior and mathematical separation on synthetic distributions only; **no real-world fire experiments, smoke-chamber tests, or physical sensor validations have been performed.**

---

## 1. Strict Three-Way Separation

SmartEvac enforces architectural independence across all three assessments (`core/intelligence.py`):
1. **Anomaly Detection (`ai_models/member1_anomaly/`)**: Answers *"Is this reading unusual relative to normal operating distribution?"* Does **not** assign `MEDIUM`/`HIGH` hazard severity and does **not** declare a sensor hardware-faulty.
2. **Environmental Hazard Classification (`load_hazard_classifier()`)**: Answers *"What is the environmental hazard tier (`LOW`, `MEDIUM`, `HIGH`)?"* Does **not** override sensor reliability failures.
3. **Sensor Reliability Checks (`assess_sensor_reliability()`)**: Answers *"Is this reading fresh, non-frozen, and numerically valid?"* Unreliable sensors are conservatively excluded (`UNKNOWN` / blocked in routing) even if raw ML outputs would say `LOW`.

---

## 2. Member 1 Anomaly Detector (`ai_models/member1_anomaly/`)

- **Model**: Hybrid `IsolationForest` + extreme-value range guard (`detect_sensor_anomaly(reading)`).
- **Expected Features (strict order)**: `["temperature", "humidity", "smoke", "air_quality"]`.
- **Serialization & Preflight Protection (`DEF-001`)**:
  - Serialized with `scikit-learn==1.9.1`, `joblib==1.6.0` in `ai_models/member1_anomaly/model/isolation_forest.joblib` alongside `model_info.json`.
  - `_check_metadata_sklearn_version()` validates `model_info.json["sklearn_version"] == sklearn.__version__` **before** calling `joblib.load()` to prevent Cython `_tree.Tree.__cinit__` 4-vs-3 positional `TypeError` failures.
  - On any load/version failure, `Member1AnomalyDetector` automatically engages `Fallback IsolationForestAnomalyDetector` and surfaces `FALLBACK` state + reason via `ModelHealthStatus`.
- **Synthetic Sanity-Check Metrics (`ai_models/member1_anomaly/results/metrics.json`)**:
  - *Dataset*: `3,000` synthetic normal samples + `2,100` synthetic anomalies (`single_feature` and `multi_feature`).
  - *Hybrid ROC-AUC*: `0.9757` | *PR-AUC*: `0.9592`
  - *Hybrid Precision*: `0.9864` | *Recall*: `1.000` | *F1*: `0.9931`
  - *Hybrid Normal False-Positive Rate*: `0.0097`
  - *Comparison*: Isolation-Forest-only recall was `0.5224` (`0.087` on temperature spikes, `0.090` on AQ spikes); adding the extreme-value range guard raised synthetic hybrid recall across all 7 tested synthetic anomaly types to `1.000`.

---

## 3. Provisional Hazard Classifier (`MlHazardClassifier`) — `DEF-002`

- **Integration Status**: **PROVISIONAL** (Member 2 deliverable is not yet present under `ai_models/member2_hazard/`). Connected through the standardized `load_hazard_classifier()` slot so Member 2's future package can replace it cleanly without modifying `app.py` or `core/routing.py`.
- **Model & Guard**: Synthetic-trained `RandomForestClassifier` (`n_estimators=120`, `max_depth=10`, features `["smoke", "air_quality", "temperature", "humidity"]`) combined with a conservative deterministic safety guard (`HAZARD_THRESHOLDS`: never downgrade below deterministic `MEDIUM`/`HIGH` severity rules; invalid/non-finite features default conservatively to `HIGH` via deterministic guard while reliability rejects them).
- **Synthetic Held-Out Evaluation (`train_count=675`, `test_count=225`)**:
  - *Overall Accuracy*: `0.9956` (`99.6%`) | *Macro F1*: `0.9956`

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `LOW` | `1.000` | `1.000` | `1.000` | `75` |
| `MEDIUM` | `1.000` | `0.987` | `0.993` | `75` |
| `HIGH` | `0.987` | `1.000` | `0.993` | `75` |

**Confusion Matrix (Synthetic Test Split `n=225`, zero `HIGH` false negatives on synthetic split):**

| Actual \ Predicted | `LOW` | `MEDIUM` | `HIGH` |
|---|---|---|---|
| **`LOW`** | `75` | `0` | `0` |
| **`MEDIUM`** | `0` | `74` | `1` |
| **`HIGH`** | `0` | `0` | `75` |
