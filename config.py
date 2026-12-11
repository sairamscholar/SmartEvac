"""Central application settings and filesystem paths."""

import os
import sys
from pathlib import Path


def _get_config_value(name: str, default: str | None = None) -> str | None:
    """Read configuration from environment variables, then Streamlit secrets."""
    env_value = os.environ.get(name)
    if env_value is not None and env_value != "":
        return env_value
    if "streamlit" in sys.modules:
        try:
            import streamlit as st

            secret_value = st.secrets.get(name)
            if secret_value is not None and str(secret_value) != "":
                return str(secret_value)
        except Exception:
            pass
    return default

PROJECT_ROOT = Path(__file__).resolve().parent
APP_TITLE = "SmartEvac"
APP_VERSION = _get_config_value("SMARTEVAC_APP_VERSION", "2.1.0-rc") or "2.1.0-rc"
ENVIRONMENT_NAME = _get_config_value("SMARTEVAC_ENV", "local") or "local"
BUILDING_CONFIG_PATH = PROJECT_ROOT / "config" / "building.json"
DATA_DIR = PROJECT_ROOT / "data"
_DB_OVERRIDE = _get_config_value("SMARTEVAC_DATABASE_PATH")
DATABASE_PATH = Path(_DB_OVERRIDE) if _DB_OVERRIDE else DATA_DIR / "smartevac.sqlite3"


def resolve_database_path() -> Path:
    """Resolve the effective SQLite path honoring dynamic env/secret staging overrides."""
    override = _get_config_value("SMARTEVAC_DATABASE_PATH")
    return Path(override) if override else DATA_DIR / "smartevac.sqlite3"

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
MQTT_BROKER_HOST = _get_config_value("SMARTEVAC_MQTT_HOST", "127.0.0.1") or "127.0.0.1"
try:
    MQTT_BROKER_PORT = int(_get_config_value("SMARTEVAC_MQTT_PORT", "1883") or "1883")
except ValueError as error:
    raise ValueError("SMARTEVAC_MQTT_PORT must be an integer") from error
if not 1 <= MQTT_BROKER_PORT <= 65535:
    raise ValueError("SMARTEVAC_MQTT_PORT must be between 1 and 65535")
MQTT_SENSOR_TOPIC = (
    _get_config_value(
        "SMARTEVAC_MQTT_SENSOR_TOPIC",
        "smartevac/sensors/+/reading",
    )
    or "smartevac/sensors/+/reading"
)
MQTT_INDICATOR_TOPIC = (
    _get_config_value(
        "SMARTEVAC_MQTT_INDICATOR_TOPIC",
        "smartevac/indicators/command",
    )
    or "smartevac/indicators/command"
)
MQTT_USERNAME = _get_config_value("SMARTEVAC_MQTT_USERNAME") or None
MQTT_PASSWORD = _get_config_value("SMARTEVAC_MQTT_PASSWORD") or None
MQTT_COMMUNICATION_TIMEOUT_SECONDS = SENSOR_STALE_AFTER_SECONDS
def allow_public_hardware_controls() -> bool:
    """Return False when public hardware MQTT connect/publish controls are locked down."""
    raw = _get_config_value("SMARTEVAC_ALLOW_PUBLIC_HARDWARE_CONTROLS", "true") or "true"
    return raw.strip().lower() not in {"0", "false", "no", "off"}


ALLOW_PUBLIC_HARDWARE_CONTROLS = allow_public_hardware_controls()
