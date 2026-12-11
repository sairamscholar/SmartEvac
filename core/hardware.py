"""MQTT sensor ingestion and exit-indicator adapters."""

import atexit
import hashlib
import json
import sqlite3
import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol
from uuid import uuid4

import paho.mqtt.client as mqtt

from config import (
    MQTT_BROKER_HOST,
    MQTT_BROKER_PORT,
    MQTT_COMMUNICATION_TIMEOUT_SECONDS,
    MQTT_INDICATOR_TOPIC,
    MQTT_PASSWORD,
    MQTT_SENSOR_TOPIC,
    MQTT_USERNAME,
    allow_public_hardware_controls,
)
from core.data import (
    DataSource,
    ingest_sensor_reading,
    record_sensor_message_event,
    validate_sensor_reading_result,
)

IndicatorState = Literal[
    "NORMAL",
    "ROUTE_UPDATED",
    "CONDITIONAL_ROUTE",
    "NO_SAFE_ROUTE",
    "DATA_UNAVAILABLE",
    "COMMUNICATION_FAILURE",
]
MessageStatus = Literal["ACCEPTED", "DUPLICATE", "REJECTED"]


class HardwareTransport(Protocol):
    """Transport contract for sending commands to connected indicators."""

    def publish(self, topic: str, payload: str) -> None:
        """Publish a command through the configured hardware transport."""
        ...


class MqttClient(Protocol):
    """Subset of Paho's client API used by the receiver and its test doubles."""

    on_connect: Callable[..., None] | None
    on_connect_fail: Callable[..., None] | None
    on_disconnect: Callable[..., None] | None
    on_message: Callable[..., None] | None

    def reconnect_delay_set(self, min_delay: int, max_delay: int) -> None: ...

    def username_pw_set(
        self,
        username: str,
        password: str | None = None,
    ) -> None: ...

    def connect_async(self, host: str, port: int, keepalive: int = 60) -> object: ...

    def loop_start(self) -> object: ...

    def loop_stop(self) -> object: ...

    def subscribe(self, topic: str, qos: int = 0) -> tuple[object, int]: ...

    def disconnect(self) -> object: ...

    def publish(
        self,
        topic: str,
        payload: str,
        qos: int = 0,
        retain: bool = False,
    ) -> object: ...


@dataclass(frozen=True)
class MqttMessageEvent:
    """One accepted, duplicate, or rejected broker message."""

    sensor_id: str | None
    status: MessageStatus
    received_at: str
    detail: str


@dataclass(frozen=True)
class MqttReceiverSnapshot:
    """Read-only connection and per-sensor communication state."""

    connected: bool
    connection_status: str
    last_message_received_at: str | None
    sensor_status: dict[str, str]
    recent_messages: tuple[MqttMessageEvent, ...]
    last_error: str | None
    accepted_count: int = 0
    duplicate_count: int = 0
    rejected_count: int = 0


@dataclass(frozen=True)
class ExitIndicatorCommand:
    """Route state for a physical or simulated exit indicator."""

    state: IndicatorState
    exit_id: str | None
    route_nodes: tuple[str, ...]
    created_at: str
    simulated: bool
    detail: str


class MqttSensorReceiver:
    """Receive configured sensor topics and ingest validated hardware readings."""

    def __init__(
        self,
        database_path: Path,
        sensor_registry: Mapping[str, str],
        *,
        broker_host: str = MQTT_BROKER_HOST,
        broker_port: int = MQTT_BROKER_PORT,
        sensor_topic: str = MQTT_SENSOR_TOPIC,
        username: str | None = MQTT_USERNAME,
        password: str | None = MQTT_PASSWORD,
        communication_timeout_seconds: int = MQTT_COMMUNICATION_TIMEOUT_SECONDS,
        client_factory: Callable[[str], MqttClient] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not broker_host.strip():
            raise ValueError("MQTT broker host must not be empty")
        if not 1 <= broker_port <= 65535:
            raise ValueError("MQTT broker port must be between 1 and 65535")
        if communication_timeout_seconds <= 0:
            raise ValueError("Communication timeout must be greater than zero")
        _validate_sensor_topic_filter(sensor_topic)

        self.database_path = database_path
        self.sensor_registry = dict(sensor_registry)
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.sensor_topic = sensor_topic
        self.communication_timeout_seconds = communication_timeout_seconds
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        client_id = f"smartevac-dashboard-{uuid4().hex[:12]}"
        self._client = (
            client_factory(client_id)
            if client_factory is not None
            else _create_paho_client(client_id)
        )
        self._client.on_connect = self._on_connect
        self._client.on_connect_fail = self._on_connect_fail
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        self._lock = threading.RLock()
        self._connected = False
        self._loop_started = False
        self._connection_status = "OFFLINE"
        self._last_message_received_at: datetime | None = None
        self._sensor_last_received: dict[str, datetime] = {}
        self._sensor_states: dict[str, str] = {}
        self._events: deque[MqttMessageEvent] = deque(maxlen=50)
        self._last_error: str | None = None
        self._accepted_count = 0
        self._duplicate_count = 0
        self._rejected_count = 0
        self._client.reconnect_delay_set(min_delay=1, max_delay=30)
        if broker_port == 8883 and hasattr(self._client, "tls_set"):
            self._client.tls_set()
        if username:
            self._client.username_pw_set(username, password)
        atexit.register(self.stop)

    def start(self) -> bool:
        """Start Paho's reconnecting network loop without blocking the dashboard."""
        if not allow_public_hardware_controls():
            self.stop()
            with self._lock:
                self._last_error = (
                    "Hardware MQTT controls disabled by deployment security policy."
                )
            return False
        with self._lock:
            if self._loop_started:
                return True
            self._connection_status = "CONNECTING"
            self._last_error = None
        try:
            self._client.connect_async(
                self.broker_host,
                self.broker_port,
                keepalive=60,
            )
            result = self._client.loop_start()
            if result not in (None, mqtt.MQTT_ERR_SUCCESS, 0):
                raise RuntimeError(f"MQTT network loop could not start: {result}")
        except (OSError, RuntimeError, ValueError) as error:
            with self._lock:
                self._connected = False
                self._loop_started = False
                self._connection_status = "OFFLINE"
                self._last_error = str(error)
            return False
        with self._lock:
            self._loop_started = True
        return True

    def stop(self) -> None:
        """Disconnect and stop the network loop when it was started."""
        with self._lock:
            was_started = self._loop_started
            self._loop_started = False
            self._connected = False
            self._connection_status = "OFFLINE"
        if not was_started:
            return
        try:
            self._client.disconnect()
        except (OSError, RuntimeError) as error:
            with self._lock:
                self._last_error = str(error)
        finally:
            try:
                self._client.loop_stop()
            except (OSError, RuntimeError) as error:
                with self._lock:
                    self._last_error = str(error)

    def snapshot(self, now: datetime | None = None) -> MqttReceiverSnapshot:
        """Return connection state and communication freshness without blocking."""
        current_time = self._clock() if now is None else now
        if current_time.tzinfo is None or current_time.utcoffset() is None:
            raise ValueError("now must be timezone-aware")
        with self._lock:
            sensor_status: dict[str, str] = {}
            for sensor_id in self.sensor_registry:
                received_at = self._sensor_last_received.get(sensor_id)
                if not self._connected:
                    status = "OFFLINE"
                elif received_at is None:
                    status = "NO DATA"
                elif (
                    current_time.astimezone(timezone.utc) - received_at
                ).total_seconds() > self.communication_timeout_seconds:
                    status = "STALE"
                else:
                    status = self._sensor_states.get(sensor_id, "LIVE")
                sensor_status[sensor_id] = status
            return MqttReceiverSnapshot(
                connected=self._connected,
                connection_status=self._connection_status,
                last_message_received_at=(
                    self._last_message_received_at.isoformat()
                    if self._last_message_received_at is not None
                    else None
                ),
                sensor_status=sensor_status,
                recent_messages=tuple(self._events),
                last_error=self._last_error,
                accepted_count=self._accepted_count,
                duplicate_count=self._duplicate_count,
                rejected_count=self._rejected_count,
            )

    def publish(self, topic: str, payload: str) -> None:
        """Publish to a hardware output only while the broker is connected."""
        with self._lock:
            if not self._connected:
                raise RuntimeError("MQTT broker is not connected")
        result = self._client.publish(topic, payload, qos=1, retain=False)
        result_code = getattr(result, "rc", mqtt.MQTT_ERR_SUCCESS)
        if result_code != mqtt.MQTT_ERR_SUCCESS:
            raise RuntimeError(f"MQTT publish failed with result code {result_code}")

    def _on_connect(
        self,
        client: MqttClient,
        userdata: object,
        connect_flags: object,
        reason_code: object,
        properties: object,
    ) -> None:
        del client, userdata, connect_flags, properties
        if _mqtt_reason_failed(reason_code):
            with self._lock:
                self._connected = False
                self._connection_status = "OFFLINE"
                self._last_error = f"Broker rejected connection: {reason_code}"
            return
        try:
            result, _ = self._client.subscribe(self.sensor_topic, qos=1)
            if result not in (None, mqtt.MQTT_ERR_SUCCESS, 0):
                raise RuntimeError(f"MQTT subscription failed with result {result}")
        except (OSError, RuntimeError, ValueError) as error:
            with self._lock:
                self._connected = False
                self._connection_status = "OFFLINE"
                self._last_error = str(error)
            return
        with self._lock:
            self._connected = True
            self._connection_status = "CONNECTED"
            self._last_error = None

    def _on_disconnect(
        self,
        client: MqttClient,
        userdata: object,
        disconnect_flags: object,
        reason_code: object,
        properties: object,
    ) -> None:
        del client, userdata, disconnect_flags, properties
        with self._lock:
            self._connected = False
            self._connection_status = "OFFLINE"
            if _mqtt_reason_failed(reason_code):
                self._last_error = f"Broker disconnected: {reason_code}"

    def _on_connect_fail(
        self,
        client: MqttClient,
        userdata: object,
    ) -> None:
        del client, userdata
        with self._lock:
            self._connected = False
            self._connection_status = "OFFLINE"
            self._last_error = "MQTT connection attempt failed; reconnect will be retried."

    def _on_message(
        self,
        client: MqttClient,
        userdata: object,
        message: object,
    ) -> None:
        del client, userdata
        received_at = self._clock().astimezone(timezone.utc)
        with self._lock:
            self._last_message_received_at = received_at

        topic = getattr(message, "topic", "")
        payload = getattr(message, "payload", b"")
        sensor_hint = _sensor_hint(topic, payload, self.sensor_registry)
        if not allow_public_hardware_controls():
            self._record_event(
                sensor_hint,
                "REJECTED",
                received_at,
                "Inbound hardware MQTT rejected while hardware controls are disabled.",
                state="INVALID",
            )
            return
        try:
            reading = parse_mqtt_sensor_message(
                payload,
                topic,
                self.sensor_registry,
                topic_filter=self.sensor_topic,
            )
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
            self._record_event(
                sensor_hint,
                "REJECTED",
                received_at,
                str(error),
                state="INVALID",
            )
            return

        sensor_id = reading["sensor_id"]
        message_key = _message_fingerprint(reading)
        with self._lock:
            self._sensor_last_received[sensor_id] = received_at
        try:
            result = ingest_sensor_reading(
                self.database_path,
                reading,
                self.sensor_registry,
                source="HARDWARE",
                message_key=message_key,
            )
        except (OSError, sqlite3.Error, ValueError) as error:
            self._record_event(
                sensor_id,
                "REJECTED",
                received_at,
                f"Could not persist MQTT reading: {error}",
                state="INGESTION ERROR",
            )
            return

        if result.duplicate:
            self._record_event(
                sensor_id,
                "DUPLICATE",
                received_at,
                result.error or "Duplicate MQTT message ignored.",
                state="DUPLICATE",
            )
        elif not result.accepted:
            self._record_event(
                sensor_id,
                "REJECTED",
                received_at,
                result.error or "Reading rejected by the data pipeline.",
                state="INVALID",
            )
        else:
            reading_time = datetime.fromisoformat(
                reading["timestamp"]
            ).astimezone(timezone.utc)
            age_seconds = (received_at - reading_time).total_seconds()
            if age_seconds > self.communication_timeout_seconds:
                state = "STALE DATA"
                detail = (
                    f"Reading ingested, but its timestamp is {age_seconds:.0f} "
                    "seconds older than its arrival time."
                )
            elif age_seconds < 0:
                state = "FUTURE DATA"
                detail = "Reading ingested with a future timestamp; reliability will reject it."
            else:
                state = "LIVE"
                detail = "Reading validated and ingested as HARDWARE data."
            self._record_event(
                sensor_id,
                "ACCEPTED",
                received_at,
                detail,
                state=state,
            )

    def _record_event(
        self,
        sensor_id: str | None,
        status: MessageStatus,
        received_at: datetime,
        detail: str,
        *,
        state: str,
    ) -> None:
        event = MqttMessageEvent(
            sensor_id=sensor_id,
            status=status,
            received_at=received_at.isoformat(),
            detail=detail,
        )
        with self._lock:
            if sensor_id in self.sensor_registry:
                self._sensor_last_received[sensor_id] = received_at
                self._sensor_states[sensor_id] = state
            self._events.append(event)
            if status == "ACCEPTED":
                self._accepted_count += 1
            elif status == "DUPLICATE":
                self._duplicate_count += 1
            elif status == "REJECTED":
                self._rejected_count += 1
                self._last_error = detail
        try:
            record_sensor_message_event(
                self.database_path,
                sensor_id=sensor_id,
                source="HARDWARE",
                status=status,
                received_at=event.received_at,
                detail=detail,
            )
        except (OSError, sqlite3.Error, ValueError) as error:
            with self._lock:
                persistence_error = f"Could not persist MQTT message event: {error}"
                self._last_error = (
                    f"{detail}; {persistence_error}"
                    if status == "REJECTED"
                    else persistence_error
                )


def parse_mqtt_sensor_message(
    payload: bytes | str,
    topic: str,
    sensor_registry: Mapping[str, str],
    *,
    topic_filter: str = MQTT_SENSOR_TOPIC,
) -> dict[str, object]:
    """Map a proposed ESP32 JSON payload to the shared sensor reading contract.

    `room_id` may be omitted and is then taken from the configured sensor
    registry. A provided location must match that registry. Sensor values and
    a timezone-aware ISO-8601 timestamp are required.
    """
    _validate_sensor_topic_filter(topic_filter)
    if isinstance(payload, bytes):
        decoded = payload.decode("utf-8")
    elif isinstance(payload, str):
        decoded = payload
    else:
        raise TypeError("MQTT payload must be UTF-8 bytes or a string")
    try:
        message = json.loads(decoded)
    except json.JSONDecodeError as error:
        raise ValueError(f"Malformed JSON payload: {error.msg}") from error
    if not isinstance(message, dict):
        raise ValueError("MQTT JSON payload must be an object")

    sensor_id = message.get("sensor_id")
    if not isinstance(sensor_id, str) or not sensor_id.strip():
        raise ValueError("sensor_id must be a non-empty string")
    if sensor_id not in sensor_registry:
        raise ValueError(f"Unknown sensor_id: {sensor_id}")
    topic_sensor_id = _sensor_id_from_topic(topic, topic_filter)
    if topic_sensor_id is not None and topic_sensor_id != sensor_id:
        raise ValueError(
            f"Topic sensor ID {topic_sensor_id!r} does not match payload "
            f"sensor_id {sensor_id!r}"
        )

    location_id = sensor_registry[sensor_id]
    payload_location = message.get("room_id")
    if payload_location is not None and payload_location != location_id:
        raise ValueError(
            f"Sensor {sensor_id} is registered at {location_id}, not "
            f"{payload_location!r}"
        )
    reading: dict[str, object] = {
        "sensor_id": sensor_id,
        "room_id": location_id,
    }
    for field in ("smoke", "air_quality", "temperature", "humidity", "timestamp"):
        if field in message:
            reading[field] = message[field]
    validation = validate_sensor_reading_result(reading, sensor_registry)
    if not validation.valid:
        raise ValueError(validation.error or "Invalid sensor message.")
    return reading


class SimulatedExitIndicatorAdapter:
    """In-memory LED command target; it never claims to actuate physical LEDs."""

    def __init__(self) -> None:
        self._last_route: tuple[str, ...] | None = None
        self.current_command = ExitIndicatorCommand(
            state="COMMUNICATION_FAILURE",
            exit_id=None,
            route_nodes=(),
            created_at=datetime.now(timezone.utc).isoformat(),
            simulated=True,
            detail="No route state has been applied.",
        )

    def update_route(self, route: object) -> ExitIndicatorCommand:
        """Represent route state as a simulated normal, conditional, updated, or unavailable output."""
        available = _route_field(route, "available") is True
        route_status = _route_field(route, "route_status")
        origin_uncertain = _route_field(route, "origin_uncertain") is True
        uses_unassessed = _route_field(route, "uses_unassessed_locations") is True
        uses_medium = _route_field(route, "uses_medium_hazard_locations") is True
        route_nodes_value = _route_field(route, "route_nodes")
        route_nodes = (
            tuple(route_nodes_value)
            if isinstance(route_nodes_value, (list, tuple))
            else ()
        )
        exit_id_value = _route_field(route, "selected_exit")
        exit_id = exit_id_value if isinstance(exit_id_value, str) else None
        if not available:
            if route_status == "DATA_UNAVAILABLE":
                state: IndicatorState = "DATA_UNAVAILABLE"
                detail = (
                    "Monitored telemetry unavailable; no route can be evaluated."
                )
            else:
                state = "NO_SAFE_ROUTE"
                detail = (
                    "NO ELIGIBLE ROUTE IDENTIFIED — No path satisfies the current "
                    "simulation constraints."
                )
        elif (
            route_status == "CONDITIONAL_ROUTE"
            or origin_uncertain
            or uses_unassessed
            or uses_medium
        ):
            state = "CONDITIONAL_ROUTE"
            detail = (
                "Conditional simulated route (unreliable origin, MEDIUM hazard, or "
                "unassessed locations traversed); not unconditionally verified."
            )
        elif route_nodes == self._last_route:
            state = "NORMAL"
            detail = "Route is unchanged; simulated normal indication selected."
        else:
            state = "ROUTE_UPDATED"
            detail = "Recommended route changed; simulated route indication updated."
        self._last_route = route_nodes if available else None
        self.current_command = ExitIndicatorCommand(
            state=state,
            exit_id=exit_id,
            route_nodes=route_nodes,
            created_at=datetime.now(timezone.utc).isoformat(),
            simulated=True,
            detail=detail,
        )
        return self.current_command

    def communication_failure(self, detail: str) -> ExitIndicatorCommand:
        """Represent absent output communication without claiming physical action."""
        self.current_command = ExitIndicatorCommand(
            state="COMMUNICATION_FAILURE",
            exit_id=None,
            route_nodes=(),
            created_at=datetime.now(timezone.utc).isoformat(),
            simulated=True,
            detail=detail,
        )
        return self.current_command


class MqttExitIndicatorAdapter:
    """Serialize route-state commands for an explicitly configured MQTT indicator."""

    def __init__(
        self,
        transport: HardwareTransport,
        topic: str = MQTT_INDICATOR_TOPIC,
    ) -> None:
        if not topic.strip():
            raise ValueError("Indicator MQTT topic must not be empty")
        self.transport = transport
        self.topic = topic

    def publish_command(self, command: ExitIndicatorCommand) -> None:
        """Publish a command; delivery is not proof of physical LED activation."""
        if not allow_public_hardware_controls():
            raise PermissionError(
                "Hardware MQTT indicator commands disabled by deployment security policy."
            )
        payload = json.dumps(asdict(command), separators=(",", ":"), sort_keys=True)
        self.transport.publish(self.topic, payload)


def _create_paho_client(client_id: str) -> MqttClient:
    return mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=client_id,
        reconnect_on_failure=True,
    )


def _validate_sensor_topic_filter(topic_filter: str) -> None:
    if not isinstance(topic_filter, str) or not topic_filter.strip():
        raise ValueError("MQTT sensor topic must not be empty")
    if topic_filter.count("+") > 1 or "#" in topic_filter:
        raise ValueError("Sensor topic must use at most one '+' wildcard and no '#'")
    if "+" in topic_filter and topic_filter.split("/").count("+") != 1:
        raise ValueError("'+' must occupy a complete sensor-ID topic segment")


def _sensor_id_from_topic(topic: str, topic_filter: str) -> str | None:
    topic_parts = topic.split("/")
    filter_parts = topic_filter.split("/")
    if len(topic_parts) != len(filter_parts):
        raise ValueError("MQTT topic does not match the configured sensor topic")
    sensor_id: str | None = None
    for actual, expected in zip(topic_parts, filter_parts):
        if expected == "+":
            if not actual:
                raise ValueError("MQTT topic has an empty sensor-ID segment")
            sensor_id = actual
        elif actual != expected:
            raise ValueError("MQTT topic does not match the configured sensor topic")
    return sensor_id


def _sensor_hint(
    topic: str,
    payload: bytes | str,
    sensor_registry: Mapping[str, str],
) -> str | None:
    try:
        decoded_payload = payload.decode("utf-8") if isinstance(payload, bytes) else payload
        parsed = json.loads(decoded_payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        parsed = None
    candidate = parsed.get("sensor_id") if isinstance(parsed, dict) else None
    if isinstance(candidate, str) and candidate in sensor_registry:
        return candidate
    topic_parts = topic.split("/")
    if len(topic_parts) >= 2 and topic_parts[-2] in sensor_registry:
        return topic_parts[-2]
    return None


def _message_fingerprint(reading: Mapping[str, object]) -> str:
    canonical = json.dumps(
        dict(reading),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _mqtt_reason_failed(reason_code: object) -> bool:
    is_failure = getattr(reason_code, "is_failure", None)
    if isinstance(is_failure, bool):
        return is_failure
    try:
        return int(reason_code) != 0
    except (TypeError, ValueError):
        return True


def _route_field(route: object, field: str) -> object:
    if isinstance(route, Mapping):
        return route.get(field)
    return getattr(route, field, None)
