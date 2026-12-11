"""Run example readings through detect_sensor_anomaly() and print the results."""
import json
from .anomaly_detector import detect_sensor_anomaly

base = dict(sensor_id="S01", room_id="room_1", timestamp="2026-12-07T11:00:00Z")
cases = {
 "normal":                    dict(temperature=23, humidity=48, smoke=15, air_quality=50),
 "unusual smoke":             dict(temperature=23, humidity=48, smoke=650, air_quality=55),
 "unusual temperature":       dict(temperature=70, humidity=40, smoke=15, air_quality=50),
 "smoke high, air normal":    dict(temperature=23, humidity=48, smoke=500, air_quality=20),
 "hot + very dry":            dict(temperature=48, humidity=6, smoke=15, air_quality=50),
 "correlated rise (fire-like)": dict(temperature=65, humidity=30, smoke=550, air_quality=350),
 "missing smoke":             dict(temperature=23, humidity=48, smoke=None, air_quality=50),
 "invalid humidity (140)":    dict(temperature=23, humidity=140, smoke=15, air_quality=50),
}
out = {}
for name, vals in cases.items():
    out[name] = detect_sensor_anomaly({**base, **vals})
    r = out[name]
    print(f"{name:30s} {r['status']:10s} score={r['anomaly_score']} pattern={r['pattern']}")
    print(f"   {r['explanation']}")
json.dump(out, open("results/demo_examples.json", "w"), indent=2)
