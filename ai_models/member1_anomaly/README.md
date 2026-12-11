# SmartEvac Sensor Anomaly Detection (AI/ML Lead #1)

Flags **unusual sensor-reading patterns**. It does not classify hazard (LOW/MEDIUM/HIGH) and does not
declare a sensor faulty. An anomaly means "unusual vs. normal"; it may be a genuine emergency or a
sensor problem. High smoke/temperature is never auto-treated as a fault.

## Integration
```python
from ai_models.member1_anomaly import detect_sensor_anomaly
result = detect_sensor_anomaly({"sensor_id":"S01","room_id":"room_1","timestamp":"...",
    "temperature":23,"humidity":48,"smoke":15,"air_quality":50})
# -> is_anomalous, anomaly_score, threshold, status (normal|anomalous|not_scored),
#    detected_by, deviating_features, pattern (single_feature|multi_feature), explanation
```
Missing/stale/frozen/invalid checks stay in the existing SmartEvac layer. This function only
returns `not_scored` for missing, non-numeric or physically impossible inputs so the model never scores garbage.

## `gas` vs `air_quality`
The earlier ZIP's `gas` feature had **no documentation** (no unit, sensor, or training data), only an
implied scale (threshold 500). It was not renamed. This version uses `air_quality` with an
**assumed** 0-500 index, higher = worse (see `config.py`). **Please confirm SmartEvac's real
air_quality unit/direction**; if different, edit the generator and retrain.
Assumed units: temperature °C, humidity %RH, smoke 0-1000 scale.

## How it works
1. **Training** (`train.py`): Isolation Forest (300 trees, 256 samples each) fit on *normal* readings only.
   Each tree splits randomly on features; unusual points are isolated in fewer splits, giving a higher score.
2. **Threshold**: 25% of normal data is held out; the threshold is the score exceeded by 1% of those normal
   readings (target false-positive rate), instead of `contamination="auto"`.
3. **Extreme-value check**: tests showed Isolation Forest scores saturate for a lone extreme value
   (e.g. smoke 650 alone), catching only ~9-53% of single-sensor spikes. So a calibrated per-feature
   bound (0.1%/99.9% quantiles widened by half the spread) runs alongside. `detected_by` tells which fired.
   Forest = unusual *combinations*; bounds = lone extreme values.
4. **Explanation**: robust z-scores (median/MAD) list deviating features. One deviating sensor with others
   normal hints "localized event or faulty sensor"; several together hint "consistent with real event". Hints only.

## Files
`generate_data.py` (synthetic data) · `data/train_normal.csv` (20k rows; 15k fit, 5k calibration) ·
`data/eval_labeled.csv` (3,000 normal + 2,100 injected anomalies, 7 types) · `train.py` ·
`model/smartevac_isolation_forest.joblib` (+ `model_info.json`) · `evaluate.py` · `results/metrics.json` ·
`demo_examples.py` → `results/demo_examples.json`.
Run: `python generate_data.py && python train.py && python evaluate.py && python demo_examples.py`

## Results (synthetic only)
| | recall | precision | notes |
|---|---|---|---|
| Isolation Forest only | 0.52 | 0.97 | misses lone spikes |
| Forest + extreme check | 1.00 | 0.99 | false-positive rate on normal 0.97% |

ROC-AUC 0.976 (forest score). Per-type recall is in `results/metrics.json`.

## Limitations (read before relying on this)
- **All data is synthetic**, and the anomalies were written by the same author as the normal data, so the
  near-perfect recall reflects easy test cases, not real-world accuracy. Real validation needs real
  SmartEvac logs, labelled incidents, and per-room/time-of-day baselines (cooking smoke, HVAC cycles, etc.).
- Threshold/bounds depend on the assumed units above.
- Single-reading model: no temporal context (rate of change); that belongs with the frozen/stale checks.
- Not a replacement for certified fire alarms.
- The original ZIP's `.joblib` was pickled with scikit-learn 1.6.1 and is not reused; the model is retrained
  (scikit-learn 1.9.1 pinned in `requirements.txt`).
