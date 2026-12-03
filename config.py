"""Central application settings and filesystem paths."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
APP_TITLE = "SmartEvac"
BUILDING_CONFIG_PATH = PROJECT_ROOT / "config" / "building.json"
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "smartevac.sqlite3"

# Experimental demonstration thresholds only; these are not certified safety limits.
HAZARD_THRESHOLDS: dict[str, float] = {
    "smoke_medium": 20.0,
    "smoke_high": 50.0,
    "air_quality_medium": 100.0,
    "air_quality_high": 150.0,
    "temperature_medium": 30.0,
    "temperature_high": 40.0,
    "combined_medium_signals_for_high": 2,
}

# Broad input sanity bounds for the prototype, not sensor calibration ranges.
SENSOR_RELIABILITY_RANGES = {
    "smoke": (0.0, 500.0),
    "air_quality": (0.0, 1000.0),
    "temperature": (-50.0, 150.0),
    "humidity": (0.0, 100.0),
}
SENSOR_STALE_AFTER_SECONDS = 120
FROZEN_READING_REPEAT_COUNT = 5

# Demonstration routing costs only; units and weights are not experimentally validated.
ROUTE_DISTANCE_ATTRIBUTE = "distance"
ROUTE_DISTANCE_WEIGHT = 1.0
ROUTE_MEDIUM_HAZARD_PENALTY = 25.0
ROUTE_DEFAULT_EDGE_DISTANCE = 1.0

# Proposed local MQTT contract; replace these defaults with teammate/broker settings.
MQTT_BROKER_HOST = os.environ.get("SMARTEVAC_MQTT_HOST", "127.0.0.1")
try:
    MQTT_BROKER_PORT = int(os.environ.get("SMARTEVAC_MQTT_PORT", "1883"))
except ValueError as error:
    raise ValueError("SMARTEVAC_MQTT_PORT must be an integer") from error
if not 1 <= MQTT_BROKER_PORT <= 65535:
    raise ValueError("SMARTEVAC_MQTT_PORT must be between 1 and 65535")
MQTT_SENSOR_TOPIC = os.environ.get(
    "SMARTEVAC_MQTT_SENSOR_TOPIC",
    "smartevac/sensors/+/reading",
)
MQTT_INDICATOR_TOPIC = os.environ.get(
    "SMARTEVAC_MQTT_INDICATOR_TOPIC",
    "smartevac/indicators/command",
)
MQTT_USERNAME = os.environ.get("SMARTEVAC_MQTT_USERNAME") or None
MQTT_PASSWORD = os.environ.get("SMARTEVAC_MQTT_PASSWORD") or None
MQTT_COMMUNICATION_TIMEOUT_SECONDS = SENSOR_STALE_AFTER_SECONDS
