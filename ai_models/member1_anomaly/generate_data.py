"""Generate SYNTHETIC data. Nothing here is real sensor data.

train_normal.csv : normal readings only (what the model is fit on)
eval_labeled.csv : held-out normal + injected anomalies with a label/type, for testing
Anomaly types are written by us, so evaluation on them is a sanity check, not proof
of real-world accuracy.
"""
import numpy as np
import pandas as pd
from .config import SEED, TRAIN_CSV, EVAL_CSV

ROOMS = [f"room_{i}" for i in range(1, 9)]


def normal(n, rng):
    """Normal indoor behaviour: mild temp/humidity anti-correlation, low smoke, good air."""
    temp = rng.normal(23, 2.5, n)
    hum = np.clip(48 - 1.2 * (temp - 23) + rng.normal(0, 6, n), 15, 85)
    smoke = np.clip(rng.gamma(2.0, 6.0, n), 0, 120)              # mostly 0-40
    aq = np.clip(rng.normal(45, 15, n) + 0.3 * smoke + rng.normal(0, 4, n), 5, 160)
    return np.c_[temp, hum, smoke, aq]


def with_meta(arr, rng, start="2026-01-01"):
    df = pd.DataFrame(arr, columns=["temperature", "humidity", "smoke", "air_quality"])
    n = len(df)
    df.insert(0, "sensor_id", rng.choice([f"S{i:02d}" for i in range(1, 17)], n))
    df.insert(1, "room_id", rng.choice(ROOMS, n))
    df.insert(2, "timestamp", pd.date_range(start, periods=n, freq="30s").astype(str))
    return df.round(2)


def anomalies(n, rng):
    """Return (array, type_label) per type, n rows each."""
    base = normal(n, rng)
    out = {}
    a = base.copy(); a[:, 2] = rng.uniform(350, 900, n)                         # smoke alone
    out["smoke_spike"] = a
    a = base.copy(); a[:, 0] = rng.uniform(48, 90, n)                            # temperature alone
    out["temperature_spike"] = a
    a = base.copy(); a[:, 0] = rng.uniform(-10, 3, n)                            # very cold
    out["temperature_drop"] = a
    a = base.copy(); a[:, 3] = rng.uniform(260, 480, n)                          # air quality alone
    out["air_quality_spike"] = a
    # cross-sensor inconsistency: heavy smoke but air quality perfectly fine
    a = base.copy(); a[:, 2] = rng.uniform(300, 700, n); a[:, 3] = rng.uniform(5, 40, n)
    out["smoke_high_air_normal"] = a
    # humidity implausibly low with hot temp (dry heat) - unusual combination, each value in range
    a = base.copy(); a[:, 0] = rng.uniform(38, 55, n); a[:, 1] = rng.uniform(2, 12, n)
    out["hot_and_bone_dry"] = a
    # correlated multi-sensor rise (fire-like) - unusual AND plausibly genuine
    a = base.copy()
    k = rng.uniform(0.4, 1.0, n)
    a[:, 0] = 23 + k * rng.uniform(25, 50, n); a[:, 2] = 20 + k * rng.uniform(300, 700, n)
    a[:, 3] = 50 + k * rng.uniform(200, 400, n); a[:, 1] = np.clip(48 - 20 * k, 5, 80)
    out["correlated_multi_sensor_rise"] = a
    return out


def main():
    rng = np.random.default_rng(SEED)
    with_meta(normal(20000, rng), rng).to_csv(TRAIN_CSV, index=False)

    ev_norm = with_meta(normal(3000, rng), rng, "2026-03-01")
    ev_norm["is_anomaly"] = 0; ev_norm["anomaly_type"] = "normal"
    parts = [ev_norm]
    for name, arr in anomalies(300, rng).items():
        d = with_meta(arr, rng, "2026-04-01"); d["is_anomaly"] = 1; d["anomaly_type"] = name
        parts.append(d)
    pd.concat(parts).sample(frac=1, random_state=SEED).to_csv(EVAL_CSV, index=False)
    print("wrote", TRAIN_CSV, EVAL_CSV)


if __name__ == "__main__":
    main()
