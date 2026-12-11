"""Shared constants. UNITS BELOW ARE ASSUMPTIONS - confirm against the real SmartEvac sensors."""

FEATURES = ["temperature", "humidity", "smoke", "air_quality"]

# ASSUMED units / scales (SmartEvac has not confirmed these yet):
#   temperature  : degrees Celsius
#   humidity     : % relative humidity (0-100)
#   smoke        : smoke-sensor reading, 0-1000 scale, higher = more smoke
#   air_quality  : air-quality index, 0-500 scale, higher = worse air
# If the real air_quality sensor uses a different unit/direction, change the
# generator in generate_data.py (NORMAL_PROFILE) and retrain; no other code changes.

# Used only to refuse to score physically impossible / missing inputs.
# Full missing/stale/frozen/invalid checks belong to the existing SmartEvac layer.
SCORABLE_RANGES = {
    "temperature": (-40.0, 150.0),
    "humidity": (0.0, 100.0),
    "smoke": (0.0, 1000.0),
    "air_quality": (0.0, 500.0),
}

MODEL_PATH = "model/smartevac_isolation_forest.joblib"
TRAIN_CSV = "data/train_normal.csv"
EVAL_CSV = "data/eval_labeled.csv"
SEED = 42
TARGET_FALSE_POSITIVE_RATE = 0.01   # threshold calibrated on held-out normal data
