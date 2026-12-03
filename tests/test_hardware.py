import json
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from core.data import (
    get_latest_sensor_readings,
    get_sensor_message_events,
    get_sensor_history,
    ingest_sensor_reading,
    initialize_database,
)
from core.hardware import (
    MqttExitIndicatorAdapter,
    MqttSensorReceiver,
    SimulatedExitIndicatorAdapter,
)

SENSOR_REGISTRY = {"S01": "R01"}
SENSOR_TOPIC = "smartevac/test/sensors/+/reading"
TEST_TIME = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc)


class FakeMqttClient:
    def __init__(self, *, connect_error=None):
        self.connect_error = connect_error
        self.publish_result_code = 0
        self.on_connect = None
        self.on_disconnect = None
        self.on_message = None
        self.subscribed_topic = None
        self.published = []
        self.loop_started = False

    def reconnect_delay_set(self, min_delay, max_delay):
        self.reconnect_delay = (min_delay, max_delay)

    def username_pw_set(self, username, password=None):
        self.credentials = (username, password)

    def connect_async(self, host, port, keepalive=60):
        if self.connect_error:
            raise self.connect_error

    def loop_start(self):
        self.loop_started = True
        return 0

    def loop_stop(self):
        self.loop_started = False

    def subscribe(self, topic, qos=0):
        self.subscribed_topic = (topic, qos)
        return 0, 1

    def disconnect(self):
        return 0

    def publish(self, topic, payload, qos=0, retain=False):
        self.published.append((topic, payload, qos, retain))
        return SimpleNamespace(rc=self.publish_result_code)

    def connect(self, reason_code=0):
        self.on_connect(self, None, None, reason_code, None)

    def disconnect_callback(self, reason_code=0):
        self.on_disconnect(self, None, None, reason_code, None)

    def send(self, topic, payload):
        self.on_message(self, None, SimpleNamespace(topic=topic, payload=payload))


def _payload(**overrides):
    message = {
        "sensor_id": "S01",
        "smoke": 5,
        "air_quality": 60,
        "temperature": 21.0,
        "humidity": 45,
        "timestamp": TEST_TIME.isoformat(),
    }
    message.update(overrides)
    return json.dumps(message).encode("utf-8")


def _payload_without_smoke():
    message = json.loads(_payload())
    del message["smoke"]
    return json.dumps(message).encode("utf-8")


def _receiver(database_path, client, *, clock=lambda: TEST_TIME):
    return MqttSensorReceiver(
        database_path,
        SENSOR_REGISTRY,
        sensor_topic=SENSOR_TOPIC,
        client_factory=lambda client_id: client,
        clock=clock,
        communication_timeout_seconds=120,
    )


def test_valid_mqtt_message_is_mapped_and_ingested_as_hardware(tmp_path):
    database_path = tmp_path / "readings.sqlite3"
    client = FakeMqttClient()
    receiver = _receiver(database_path, client)

    assert receiver.start()
    client.connect()
    client.send("smartevac/test/sensors/S01/reading", _payload())

    assert client.subscribed_topic == (SENSOR_TOPIC, 1)
    assert get_latest_sensor_readings(database_path, source="HARDWARE")["S01"][
        "room_id"
    ] == "R01"
    assert get_latest_sensor_readings(database_path, source="SIMULATION") == {}
    assert receiver.snapshot().sensor_status["S01"] == "LIVE"
    assert receiver.snapshot().recent_messages[-1].status == "ACCEPTED"
    assert get_sensor_message_events(database_path, source="HARDWARE")[-1][
        "status"
    ] == "ACCEPTED"


@pytest.mark.parametrize(
    ("topic", "payload", "reason"),
    [
        (
            "smartevac/test/sensors/S01/reading",
            b"{bad json",
            "Malformed JSON",
        ),
        (
            "smartevac/test/sensors/S99/reading",
            _payload(sensor_id="S99"),
            "Unknown sensor_id",
        ),
        (
            "smartevac/test/sensors/S01/reading",
            _payload_without_smoke(),
            "Missing required fields: smoke",
        ),
        (
            "smartevac/test/sensors/S01/reading",
            _payload(timestamp="not-a-timestamp"),
            "valid ISO-8601",
        ),
    ],
)
def test_invalid_mqtt_messages_are_reported_without_storage(
    tmp_path,
    topic,
    payload,
    reason,
):
    database_path = tmp_path / "readings.sqlite3"
    client = FakeMqttClient()
    receiver = _receiver(database_path, client)
    receiver.start()
    client.connect()

    client.send(topic, payload)

    event = receiver.snapshot().recent_messages[-1]
    assert event.status == "REJECTED"
    assert reason in event.detail
    assert get_latest_sensor_readings(database_path, source="HARDWARE") == {}
    assert get_sensor_message_events(database_path, source="HARDWARE")[-1][
        "status"
    ] == "REJECTED"


def test_mqtt_disconnect_and_reconnect_are_reported(tmp_path):
    client = FakeMqttClient()
    receiver = _receiver(tmp_path / "readings.sqlite3", client)
    receiver.start()
    client.connect()
    assert receiver.snapshot().connected

    client.disconnect_callback(reason_code=1)
    assert not receiver.snapshot().connected
    assert receiver.snapshot().sensor_status["S01"] == "OFFLINE"

    client.connect()
    assert receiver.snapshot().connected
    assert receiver.snapshot().connection_status == "CONNECTED"


def test_async_broker_connection_failure_is_reported(tmp_path):
    client = FakeMqttClient()
    receiver = _receiver(tmp_path / "readings.sqlite3", client)
    receiver.start()

    client.on_connect_fail(client, None)

    snapshot = receiver.snapshot()
    assert not snapshot.connected
    assert snapshot.connection_status == "OFFLINE"
    assert "reconnect will be retried" in snapshot.last_error


def test_sensor_communication_becomes_stale_after_timeout(tmp_path):
    current_time = [TEST_TIME]
    client = FakeMqttClient()
    receiver = _receiver(
        tmp_path / "readings.sqlite3",
        client,
        clock=lambda: current_time[0],
    )
    receiver.start()
    client.connect()
    client.send("smartevac/test/sensors/S01/reading", _payload())
    assert receiver.snapshot().sensor_status["S01"] == "LIVE"

    current_time[0] += timedelta(seconds=121)

    assert receiver.snapshot().sensor_status["S01"] == "STALE"


def test_delayed_message_is_stored_but_marked_stale(tmp_path):
    database_path = tmp_path / "readings.sqlite3"
    client = FakeMqttClient()
    receiver = _receiver(database_path, client)
    receiver.start()
    client.connect()
    old_timestamp = (TEST_TIME - timedelta(seconds=121)).isoformat()

    client.send(
        "smartevac/test/sensors/S01/reading",
        _payload(timestamp=old_timestamp),
    )

    assert get_latest_sensor_readings(database_path, source="HARDWARE")["S01"][
        "timestamp"
    ] == old_timestamp
    assert receiver.snapshot().sensor_status["S01"] == "STALE DATA"
    assert "timestamp is 121 seconds older" in receiver.snapshot().recent_messages[
        -1
    ].detail


def test_duplicate_mqtt_messages_are_idempotent_in_sqlite(tmp_path):
    database_path = tmp_path / "readings.sqlite3"
    client = FakeMqttClient()
    receiver = _receiver(database_path, client)
    receiver.start()
    client.connect()
    topic = "smartevac/test/sensors/S01/reading"
    payload = _payload()

    client.send(topic, payload)
    client.send(topic, payload)

    assert len(get_sensor_history(database_path, "S01", source="HARDWARE")) == 1
    assert receiver.snapshot().recent_messages[-1].status == "DUPLICATE"
    assert receiver.snapshot().sensor_status["S01"] == "DUPLICATE"


def test_hardware_and_simulation_readings_remain_separate(tmp_path):
    database_path = tmp_path / "readings.sqlite3"
    simulated = {
        "sensor_id": "S01",
        "room_id": "R01",
        "smoke": 4,
        "air_quality": 60,
        "temperature": 21,
        "humidity": 45,
        "timestamp": TEST_TIME.isoformat(),
    }
    assert ingest_sensor_reading(
        database_path,
        simulated,
        SENSOR_REGISTRY,
        source="SIMULATION",
    ).accepted

    client = FakeMqttClient()
    receiver = _receiver(database_path, client)
    receiver.start()
    client.connect()
    client.send(
        "smartevac/test/sensors/S01/reading",
        _payload(smoke=50, timestamp=(TEST_TIME + timedelta(seconds=1)).isoformat()),
    )

    assert get_latest_sensor_readings(database_path, source="SIMULATION")[
        "S01"
    ]["smoke"] == 4
    assert get_latest_sensor_readings(database_path)["S01"]["smoke"] == 4
    assert get_latest_sensor_readings(database_path, source="HARDWARE")[
        "S01"
    ]["smoke"] == 50
    assert len(get_sensor_history(database_path, "S01", source="SIMULATION")) == 1


def test_existing_database_migrates_old_rows_to_simulation_source(tmp_path):
    database_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE sensor_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sensor_id TEXT NOT NULL,
                room_id TEXT NOT NULL,
                smoke REAL NOT NULL,
                air_quality REAL NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO sensor_readings
                (sensor_id, room_id, smoke, air_quality, temperature, humidity, timestamp)
            VALUES ('S01', 'R01', 5, 60, 21, 45, ?)
            """,
            (TEST_TIME.isoformat(),),
        )

    initialize_database(database_path)

    assert get_latest_sensor_readings(database_path, source="SIMULATION")["S01"][
        "room_id"
    ] == "R01"
    assert get_latest_sensor_readings(database_path, source="HARDWARE") == {}


def test_simulated_exit_indicator_reports_route_and_no_safe_state():
    adapter = SimulatedExitIndicatorAdapter()
    route = SimpleNamespace(
        available=True,
        selected_exit="EXIT-N",
        route_nodes=("R01", "C-N", "EXIT-N"),
    )

    updated = adapter.update_route(route)
    unchanged = adapter.update_route(route)
    no_route = adapter.update_route(
        SimpleNamespace(available=False, selected_exit=None, route_nodes=())
    )
    failure = adapter.communication_failure("MQTT output unavailable")

    assert updated.state == "ROUTE_UPDATED"
    assert unchanged.state == "NORMAL"
    assert no_route.state == "NO_SAFE_ROUTE"
    assert failure.state == "COMMUNICATION_FAILURE"
    assert all(
        command.simulated
        for command in (updated, unchanged, no_route, failure)
    )


def test_mqtt_exit_indicator_serializes_command_through_transport():
    client = FakeMqttClient()
    transport = SimpleNamespace(
        publish=lambda topic, payload: client.publish(topic, payload)
    )
    adapter = MqttExitIndicatorAdapter(transport, topic="smartevac/test/indicator")
    command = SimulatedExitIndicatorAdapter().update_route(
        SimpleNamespace(
            available=False,
            selected_exit=None,
            route_nodes=(),
        )
    )

    adapter.publish_command(command)

    topic, payload, qos, retain = client.published[0]
    assert topic == "smartevac/test/indicator"
    assert json.loads(payload)["state"] == "NO_SAFE_ROUTE"
    assert qos == 0
    assert not retain


def test_mqtt_output_failure_is_reported_to_caller(tmp_path):
    client = FakeMqttClient()
    receiver = _receiver(tmp_path / "unused.sqlite3", client)
    command = SimulatedExitIndicatorAdapter().update_route(
        SimpleNamespace(available=False, selected_exit=None, route_nodes=())
    )
    adapter = MqttExitIndicatorAdapter(receiver, topic="smartevac/test/indicator")

    with pytest.raises(RuntimeError, match="not connected"):
        adapter.publish_command(command)

    receiver.start()
    client.connect()
    client.publish_result_code = 4
    with pytest.raises(RuntimeError, match="publish failed"):
        adapter.publish_command(command)


def test_broker_unavailable_is_reported_without_raising(tmp_path):
    client = FakeMqttClient(connect_error=OSError("connection refused"))
    receiver = _receiver(tmp_path / "readings.sqlite3", client)

    assert not receiver.start()
    snapshot = receiver.snapshot()
    assert not snapshot.connected
    assert snapshot.connection_status == "OFFLINE"
    assert snapshot.last_error == "connection refused"


def test_database_write_failure_is_reported_and_not_marked_live(tmp_path):
    database_blocker = tmp_path / "not-a-directory"
    database_blocker.write_text("occupied", encoding="utf-8")
    client = FakeMqttClient()
    receiver = _receiver(database_blocker / "readings.sqlite3", client)
    receiver.start()
    client.connect()

    client.send("smartevac/test/sensors/S01/reading", _payload())

    snapshot = receiver.snapshot()
    assert snapshot.sensor_status["S01"] == "INGESTION ERROR"
    assert snapshot.recent_messages[-1].status == "REJECTED"
    assert "Could not persist MQTT reading" in snapshot.recent_messages[-1].detail
    assert "Could not persist MQTT message event" in snapshot.last_error


def test_streamlit_hardware_mode_renders_when_broker_is_unavailable(
    tmp_path,
    monkeypatch,
):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"

    def unavailable_start(receiver):
        receiver._connection_status = "OFFLINE"
        receiver._last_error = "mock broker unavailable"
        return False

    monkeypatch.setattr(MqttSensorReceiver, "start", unavailable_start)
    dashboard = AppTest.from_file(str(app_path), default_timeout=45)
    dashboard.session_state["_smartevac_database_path"] = str(
        tmp_path / "dashboard.sqlite3"
    )
    dashboard.run()
    assert not dashboard.exception

    next(
        widget
        for widget in dashboard.selectbox
        if widget.key == "operating_mode"
    ).set_value("HARDWARE").run()
    assert not dashboard.exception
    assert any("not connected" in item.value.lower() for item in dashboard.warning)

    next(
        widget
        for widget in dashboard.button
        if widget.key == "mqtt_connect"
    ).click().run()

    assert not dashboard.exception
    assert any("MQTT is unavailable" in item.value for item in dashboard.warning)
    next(
        widget
        for widget in dashboard.selectbox
        if widget.key == "operating_mode"
    ).set_value("OFFLINE").run()

    assert not dashboard.exception
    assert any("OFFLINE mode" in item.value for item in dashboard.warning)
    next(
        widget
        for widget in dashboard.selectbox
        if widget.key == "operating_mode"
    ).set_value("SIMULATION").run()

    assert not dashboard.exception
    assert any("SIMULATED" in item.value for item in dashboard.caption)


def test_streamlit_hardware_mode_handles_unavailable_database(
    tmp_path,
    monkeypatch,
):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    blocker = tmp_path / "not-a-directory"
    blocker.write_text("occupied", encoding="utf-8")

    def failed_database_start(receiver):
        receiver._connection_status = "OFFLINE"
        message = SimpleNamespace(
            topic="smartevac/sensors/S01/reading",
            payload=_payload(),
        )
        receiver._on_message(receiver._client, None, message)
        return False

    monkeypatch.setattr(MqttSensorReceiver, "start", failed_database_start)
    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=45,
    )
    dashboard.session_state["_smartevac_database_path"] = str(
        blocker / "readings.sqlite3"
    )
    dashboard.session_state["operating_mode"] = "HARDWARE"
    dashboard.run()
    assert not dashboard.exception

    next(
        widget
        for widget in dashboard.button
        if widget.key == "mqtt_connect"
    ).click().run()

    assert not dashboard.exception
    assert any(
        "Could not persist MQTT reading" in item.value
        for item in dashboard.error
    )
    assert any("Could not persist MQTT message event" in item.value for item in dashboard.caption)
