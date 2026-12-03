"""Streamlit dashboard for the SmartEvac simulation prototype."""

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_TITLE,
    BUILDING_CONFIG_PATH,
    DATABASE_PATH,
    FROZEN_READING_REPEAT_COUNT,
)
from core.building import (
    ROOM_TYPES,
    build_graph,
    get_emergency_exits,
    get_room_locations,
    get_sensor_registry,
    load_building_config,
)
from core.data import (
    SIMULATION_SCENARIOS,
    DataSource,
    SimulationScenario,
    generate_simulated_readings,
    get_latest_sensor_readings,
    get_sensor_history,
    get_sensor_message_events,
    ingest_sensor_reading,
)
from core.intelligence import (
    IntelligenceOutput,
    IsolationForestAnomalyDetector,
    build_intelligence_outputs,
)
from core.routing import HazardAwareRoute, find_hazard_aware_route
from core.hardware import (
    MqttReceiverSnapshot,
    MqttSensorReceiver,
    SimulatedExitIndicatorAdapter,
)

OperatingMode = Literal["SIMULATION", "HARDWARE", "OFFLINE"]

DASHBOARD_SCENARIOS: tuple[SimulationScenario, ...] = (
    "normal",
    "smoke_classroom",
    "high_hazard_lab",
    "high_hazard_corridor",
    "sensor_missing",
    "sensor_invalid",
    "no_safe_route",
)

_SCENARIO_TARGET_TYPES = {
    "smoke_classroom": "classroom",
    "high_hazard_lab": "laboratory",
    "high_hazard_corridor": "corridor",
    "sensor_missing": "classroom",
    "sensor_invalid": "classroom",
    "no_safe_route": "corridor",
}

_HAZARD_COLORS = {
    "LOW": "#238636",
    "MEDIUM": "#d98200",
    "HIGH": "#c53030",
    "UNASSESSED": "#8b98a5",
    "UNRELIABLE": "#7540a5",
}


@dataclass(frozen=True)
class ScenarioApplicationResult:
    """Outcome of one deliberate simulated scenario application."""

    target_location: str | None
    accepted_count: int
    rejected_readings: tuple[tuple[str, str], ...]

    @property
    def unavailable_sensor_ids(self) -> tuple[str, ...]:
        """Sensors whose attempted reading was rejected and is unavailable now."""
        return tuple(sensor_id for sensor_id, _ in self.rejected_readings)


def apply_simulated_scenario(
    database_path: Path,
    graph: nx.Graph,
    sensor_registry: Mapping[str, str],
    scenario: SimulationScenario,
    *,
    step: int = 0,
) -> ScenarioApplicationResult:
    """Generate, validate, and ingest one user-requested demonstration scenario."""
    if scenario not in DASHBOARD_SCENARIOS:
        raise ValueError(f"Unsupported dashboard scenario: {scenario}")
    target_location = _resolve_scenario_target(
        scenario,
        graph,
        sensor_registry,
    )
    readings = generate_simulated_readings(
        sensor_registry,
        scenario=scenario,
        step=step,
        target_location=target_location,
    )
    accepted_count = 0
    rejected: list[tuple[str, str]] = []
    for reading in readings:
        result = ingest_sensor_reading(database_path, reading, sensor_registry)
        if result.accepted:
            accepted_count += 1
        else:
            rejected.append(
                (
                    str(reading.get("sensor_id", "Unknown sensor")),
                    result.error or "Reading rejected without an error reason.",
                )
            )
    return ScenarioApplicationResult(
        target_location=target_location,
        accepted_count=accepted_count,
        rejected_readings=tuple(rejected),
    )


def effective_readings_for_intelligence(
    latest_readings: Mapping[str, Mapping[str, object]],
    unavailable_sensor_ids: tuple[str, ...],
) -> dict[str, Mapping[str, object]]:
    """Exclude rejected current attempts without deleting valid database history."""
    unavailable = set(unavailable_sensor_ids)
    return {
        sensor_id: reading
        for sensor_id, reading in latest_readings.items()
        if sensor_id not in unavailable
    }


def _resolve_scenario_target(
    scenario: SimulationScenario,
    graph: nx.Graph,
    sensor_registry: Mapping[str, str],
) -> str | None:
    target_type = _SCENARIO_TARGET_TYPES.get(scenario)
    if target_type is None:
        return None
    candidates = sorted(
        {
            location_id
            for location_id in sensor_registry.values()
            if location_id in graph
            and graph.nodes[location_id].get("type") == target_type
        }
    )
    if not candidates:
        raise ValueError(
            f"Scenario {scenario!r} requires a registered sensor on a "
            f"{target_type.replace('_', ' ')} location."
        )
    return candidates[0]


def _dashboard_database_path() -> Path:
    """Return the application DB path, with a session-only test override."""
    configured_path = st.session_state.get("_smartevac_database_path")
    return Path(configured_path) if configured_path else DATABASE_PATH


def _sensor_ids_for_node(metadata: Mapping[str, object]) -> list[str]:
    sensor_ids = metadata.get("sensor_ids", [])
    identifiers = list(sensor_ids) if isinstance(sensor_ids, list) else []
    single_sensor_id = metadata.get("sensor_id")
    if isinstance(single_sensor_id, str) and single_sensor_id not in identifiers:
        identifiers.append(single_sensor_id)
    return identifiers


def create_floor_plan_figure(
    building: dict[str, Any],
    graph: nx.Graph,
    intelligence_outputs: list[IntelligenceOutput],
    route_result: HazardAwareRoute | None,
) -> go.Figure:
    """Render the configured locations and connectivity as a schematic floor plan."""
    floorplan = building["floorplan"]
    figure = go.Figure()
    outputs_by_location: dict[str, list[IntelligenceOutput]] = {}
    for output in intelligence_outputs:
        outputs_by_location.setdefault(output.location_id, []).append(output)

    status_by_location: dict[str, str] = {}
    for node_id, metadata in graph.nodes(data=True):
        outputs = outputs_by_location.get(node_id, [])
        if not outputs:
            status_by_location[node_id] = (
                "UNRELIABLE"
                if metadata.get("sensor_ids") or metadata.get("sensor_id")
                else "UNASSESSED"
            )
            continue
        statuses: list[str] = []
        for output in outputs:
            if (
                not output.data_available
                or output.sensor_reliability.status != "RELIABLE"
            ):
                statuses.append("UNRELIABLE")
            else:
                statuses.append(output.hazard_level)
        priority = {"LOW": 0, "MEDIUM": 1, "UNRELIABLE": 2, "HIGH": 3}
        status_by_location[node_id] = max(statuses, key=priority.get)

    boundaries = [("outer_boundary", "#eef2f5", "#405466")]
    if "courtyard_boundary" in floorplan:
        boundaries.append(("courtyard_boundary", "#ffffff", "#4b8068"))
    for boundary_name, fill_color, line_color in boundaries:
        boundary = floorplan[boundary_name]
        figure.add_shape(
            type="path",
            path="M " + " L ".join(
                f"{point['x']},{point['y']}" for point in boundary
            ),
            fillcolor=fill_color,
            line={"color": line_color, "width": 2},
            layer="below",
        )

    room_size = floorplan["display_room_size"]
    rooms = get_room_locations(graph)
    for room in rooms:
        room_id = room["id"]
        x, y = room["coordinates"]["x"], room["coordinates"]["y"]
        width, height = room_size["width"], room_size["height"]
        figure.add_shape(
            type="rect",
            x0=x - width / 2,
            x1=x + width / 2,
            y0=y - height / 2,
            y1=y + height / 2,
            fillcolor="#dce8f3",
            line={"color": "#647d94", "width": 1},
        )

    for source, target in graph.edges:
        source_type = graph.nodes[source]["type"]
        target_type = graph.nodes[target]["type"]
        start = graph.nodes[source]["coordinates"]
        end = graph.nodes[target]["coordinates"]
        if source_type in ROOM_TYPES:
            dx, dy = end["x"] - start["x"], end["y"] - start["y"]
            scale = min(
                room_size["width"] / (2 * abs(dx)) if dx else float("inf"),
                room_size["height"] / (2 * abs(dy)) if dy else float("inf"),
            )
            start = {"x": start["x"] + dx * scale, "y": start["y"] + dy * scale}
        if target_type in ROOM_TYPES:
            dx, dy = start["x"] - end["x"], start["y"] - end["y"]
            scale = min(
                room_size["width"] / (2 * abs(dx)) if dx else float("inf"),
                room_size["height"] / (2 * abs(dy)) if dy else float("inf"),
            )
            end = {"x": end["x"] + dx * scale, "y": end["y"] + dy * scale}
        figure.add_trace(
            go.Scatter(
                x=[start["x"], end["x"]],
                y=[start["y"], end["y"]],
                mode="lines",
                line={
                    "color": (
                        "#a8b4bd"
                        if source_type in ROOM_TYPES or target_type in ROOM_TYPES
                        else "#8091a0"
                    ),
                    "width": 2 if source_type in ROOM_TYPES or target_type in ROOM_TYPES else 5,
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )

    route_nodes = (
        route_result.route_nodes
        if route_result is not None and route_result.available
        else ()
    )
    if len(route_nodes) > 1:
        route_coordinates = [
            graph.nodes[node_id]["coordinates"] for node_id in route_nodes
        ]
        figure.add_trace(
            go.Scatter(
                x=[point["x"] for point in route_coordinates],
                y=[point["y"] for point in route_coordinates],
                mode="lines",
                line={"color": "#e38b18", "width": 5},
                name="Recommended route",
                hoverinfo="skip",
            )
        )

    symbol_by_type = {
        "room": "square",
        "classroom": "square",
        "laboratory": "square",
        "faculty_room": "square",
        "staff_room": "square",
        "storage_room": "square",
        "common_area": "square",
        "corridor": "circle",
        "intersection": "circle",
        "courtyard": "circle",
        "exit": "diamond",
    }
    node_ids = list(graph.nodes)
    if node_ids:
        figure.add_trace(
            go.Scatter(
                x=[graph.nodes[node_id]["coordinates"]["x"] for node_id in node_ids],
                y=[graph.nodes[node_id]["coordinates"]["y"] for node_id in node_ids],
                text=[
                    ""
                    if graph.nodes[node_id]["type"] == "courtyard"
                    else node_id
                    for node_id in node_ids
                ],
                customdata=[
                    [
                        graph.nodes[node_id]["name"],
                        status_by_location[node_id],
                        ", ".join(
                            _sensor_ids_for_node(graph.nodes[node_id])
                        )
                        or "None",
                        graph.nodes[node_id]["type"].replace("_", " "),
                    ]
                    for node_id in node_ids
                ],
                mode="markers+text",
                textposition=[
                    "bottom center"
                    if graph.nodes[node_id]["type"] in ROOM_TYPES
                    else "top center"
                    for node_id in node_ids
                ],
                textfont={"size": 9, "color": "#243746"},
                marker={
                    "symbol": [
                        symbol_by_type.get(graph.nodes[node_id]["type"], "circle")
                        for node_id in node_ids
                    ],
                    "size": 14,
                    "color": [
                        _HAZARD_COLORS[status_by_location[node_id]]
                        for node_id in node_ids
                    ],
                    "line": {
                        "width": [
                            3 if _sensor_ids_for_node(graph.nodes[node_id]) else 1
                            for node_id in node_ids
                        ],
                        "color": [
                            "#17324d"
                            if _sensor_ids_for_node(graph.nodes[node_id])
                            else "white"
                            for node_id in node_ids
                        ],
                    },
                },
                showlegend=False,
                hovertemplate=(
                    "Name: %{customdata[0]}<br>ID: %{text}"
                    "<br>Type: %{customdata[3]}"
                    "<br>Status: %{customdata[1]}"
                    "<br>Sensors: %{customdata[2]}<extra></extra>"
                ),
            )
        )

    for status, color in _HAZARD_COLORS.items():
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 10, "color": color},
                name=status.title(),
                hoverinfo="skip",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={
                "symbol": "circle-open",
                "size": 11,
                "color": "#17324d",
                "line": {"width": 2},
            },
            name="Sensor installed",
            hoverinfo="skip",
        )
    )
    if route_result is not None:
        blocked_node_reasons = {
            **route_result.blocked_locations,
            **route_result.avoided_exits,
        }
        blocked_nodes = [
            node_id
            for node_id in blocked_node_reasons
            if node_id in graph
        ]
        if blocked_nodes:
            figure.add_trace(
                go.Scatter(
                    x=[graph.nodes[node_id]["coordinates"]["x"] for node_id in blocked_nodes],
                    y=[graph.nodes[node_id]["coordinates"]["y"] for node_id in blocked_nodes],
                    text=[blocked_node_reasons[node_id] for node_id in blocked_nodes],
                    customdata=blocked_nodes,
                    mode="markers",
                    marker={
                        "symbol": "x",
                        "size": 15,
                        "color": "#17212b",
                        "line": {"width": 3, "color": "#17212b"},
                    },
                    name="Blocked / avoided",
                    hovertemplate="Blocked %{customdata}<br>%{text}<extra></extra>",
                )
            )
        blocked_edge_labels = route_result.blocked_passages
        for source, target in graph.edges:
            passage_label = f"{source} <-> {target}"
            if passage_label in blocked_edge_labels:
                figure.add_trace(
                    go.Scatter(
                        x=[
                            graph.nodes[source]["coordinates"]["x"],
                            graph.nodes[target]["coordinates"]["x"],
                        ],
                        y=[
                            graph.nodes[source]["coordinates"]["y"],
                            graph.nodes[target]["coordinates"]["y"],
                        ],
                        mode="lines",
                        line={"color": "#a31919", "width": 6, "dash": "dash"},
                        name="Blocked passage",
                        hovertemplate=(
                            f"{passage_label}<br>"
                            f"{blocked_edge_labels[passage_label]}<extra></extra>"
                        ),
                        showlegend=not any(
                            trace.name == "Blocked passage" for trace in figure.data
                        ),
                    )
                )
    for node_id, metadata in graph.nodes(data=True):
        if metadata["type"] == "courtyard":
            court = metadata["coordinates"]
            figure.add_annotation(
                x=court["x"],
                y=court["y"],
                text=metadata["name"].upper(),
                showarrow=False,
                font={"size": 11, "color": "#4b8068"},
            )
    figure.update_layout(
        height=620,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        font={"color": "#243746", "size": 12},
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0,
            "font": {"color": "#243746", "size": 11},
        },
        xaxis={"visible": False, "range": [-5, 125], "scaleanchor": "y"},
        yaxis={"visible": False, "range": [-5, 105]},
    )
    return figure


def render_scenario_controls(
    graph: nx.Graph,
    sensor_registry: Mapping[str, str],
    database_path: Path,
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Apply scenarios only on explicit form submission, never on a rerun."""
    st.subheader("Scenario demonstration")
    st.caption(
        "SIMULATED data only. Applying a scenario validates and stores each "
        "reading once; rejected attempts are reported and treated as unavailable."
    )
    with st.form("scenario_application"):
        selected_scenario = st.selectbox(
            "Choose a simulated scenario",
            options=list(DASHBOARD_SCENARIOS),
            format_func=SIMULATION_SCENARIOS.get,
            key="scenario_selection",
        )
        apply_selected = st.form_submit_button("Apply selected scenario")
        restore_normal = st.form_submit_button("Restore normal conditions")

    unavailable_sensor_ids = tuple(
        st.session_state.get("scenario_unavailable_sensor_ids", ())
    )
    rejected_readings = tuple(st.session_state.get("scenario_rejected_readings", ()))
    if apply_selected or restore_normal:
        scenario = "normal" if restore_normal else selected_scenario
        step = st.session_state.get("simulation_step", 0)
        try:
            result = apply_simulated_scenario(
                database_path,
                graph,
                sensor_registry,
                scenario,
                step=step,
            )
        except ValueError as error:
            st.error(f"Could not apply the scenario: {error}")
        except (OSError, sqlite3.Error) as error:
            st.error(
                "Could not apply the simulated scenario because the SQLite "
                f"database is unavailable: {error}"
            )
        else:
            unavailable_sensor_ids = result.unavailable_sensor_ids
            rejected_readings = result.rejected_readings
            st.session_state["active_scenario"] = scenario
            st.session_state["scenario_unavailable_sensor_ids"] = (
                unavailable_sensor_ids
            )
            st.session_state["scenario_rejected_readings"] = rejected_readings
            st.session_state["simulation_step"] = (step + 1) % 10
            if scenario == "no_safe_route" and "R01" in graph:
                st.session_state["route_start_location"] = "R01"
            st.success(
                f"Applied SIMULATED scenario: {SIMULATION_SCENARIOS[scenario]}. "
                f"Accepted {result.accepted_count}; rejected "
                f"{len(result.rejected_readings)}."
            )

    active_scenario = st.session_state.get("active_scenario")
    if active_scenario and not database_path.exists():
        st.session_state.pop("active_scenario", None)
        st.session_state.pop("scenario_unavailable_sensor_ids", None)
        st.session_state.pop("scenario_rejected_readings", None)
        active_scenario = None
        unavailable_sensor_ids = ()
        rejected_readings = ()
    if active_scenario:
        st.caption(f"Active scenario: SIMULATED — {SIMULATION_SCENARIOS[active_scenario]}")
    else:
        st.info("No scenario has been applied in this session.")
    return unavailable_sensor_ids, rejected_readings


def render_sensor_dashboard(
    sensor_registry: Mapping[str, str],
    latest_readings: Mapping[str, Mapping[str, object]],
    intelligence_outputs: list[IntelligenceOutput],
    unavailable_sensor_ids: tuple[str, ...],
    rejected_readings: tuple[tuple[str, str], ...],
    database_path: Path,
    source: DataSource,
    communication_status: Mapping[str, str] | None = None,
) -> None:
    """Render source-separated values, communication warnings, and history."""
    st.header("Sensor monitoring")
    statuses = {} if communication_status is None else communication_status
    if source == "SIMULATION":
        st.caption("Every value shown here is SIMULATED; no hardware data is mixed in.")
    else:
        st.caption(
            "HARDWARE rows contain only MQTT-source records. Offline or stale "
            "values are historical and are not treated as current."
        )
    if not sensor_registry:
        st.info("No sensors are configured on the building locations.")
        return

    output_by_sensor = {
        output.sensor_id: output for output in intelligence_outputs
    }
    rejected_by_sensor = dict(rejected_readings)
    rows: list[dict[str, object]] = []
    for sensor_id, location_id in sorted(sensor_registry.items()):
        reading = latest_readings.get(sensor_id)
        output = output_by_sensor.get(sensor_id)
        unavailable = sensor_id in unavailable_sensor_ids
        hide_current = source == "SIMULATION" and unavailable
        if source == "HARDWARE":
            communication = statuses.get(sensor_id, "OFFLINE")
            data_status = (
                f"{communication} — no valid HARDWARE reading stored"
                if reading is None
                else (
                    f"{communication} · {output.sensor_reliability.status}"
                    if output is not None
                    else f"{communication} — HARDWARE history only"
                )
            )
        else:
            data_status = (
                "UNAVAILABLE — current simulated attempt rejected"
                if unavailable
                else "No valid reading stored"
                if reading is None
                else (
                    f"{output.sensor_reliability.status} — SIMULATED"
                    if output is not None
                    else "SIMULATED"
                )
            )
        rows.append(
            {
                "Sensor": sensor_id,
                "Location": location_id,
                "Source": source,
                "Data status": data_status,
                "Smoke": None if hide_current or reading is None else reading["smoke"],
                "Air quality": (
                    None if hide_current or reading is None else reading["air_quality"]
                ),
                "Temperature": (
                    None if hide_current or reading is None else reading["temperature"]
                ),
                "Humidity": (
                    None if hide_current or reading is None else reading["humidity"]
                ),
                "Last valid timestamp": (
                    None if hide_current or reading is None else reading["timestamp"]
                ),
                "Validation issue": rejected_by_sensor.get(sensor_id, ""),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    missing = [
        output
        for output in intelligence_outputs
        if not output.data_available or output.sensor_reliability.status == "UNAVAILABLE"
    ]
    stale = [
        output.location_id
        for output in intelligence_outputs
        if any("Reading is stale" in issue for issue in output.sensor_reliability.issues)
    ]
    if missing:
        st.warning(
            "Missing or unavailable current data at: "
            + ", ".join(sorted({output.location_id for output in missing}))
        )
    if stale:
        st.warning("Stale readings at: " + ", ".join(stale))
    if source == "HARDWARE":
        inactive = [
            sensor_id
            for sensor_id in sensor_registry
            if statuses.get(sensor_id, "OFFLINE") not in {"LIVE", "DUPLICATE"}
        ]
        if inactive:
            st.warning(
                "No current trusted MQTT communication from: "
                + ", ".join(sorted(inactive))
            )
    for sensor_id, error in rejected_readings:
        source_label = "simulated" if source == "SIMULATION" else "hardware"
        st.error(
            f"{sensor_id}: invalid {source_label} input rejected by validation: "
            f"{error}"
        )

    st.subheader("Historical readings")
    selected_sensor = st.selectbox(
        "Sensor history",
        options=sorted(sensor_registry),
        format_func=lambda sensor_id: (
            f"{sensor_id} · {sensor_registry[sensor_id]}"
        ),
        key="sensor_history",
    )
    try:
        history = get_sensor_history(
            database_path,
            selected_sensor,
            sensor_registry=sensor_registry,
            source=source,
        )
    except (OSError, sqlite3.Error) as error:
        st.error(f"Could not load sensor history from SQLite: {error}")
    else:
        if history:
            st.dataframe(pd.DataFrame(history), hide_index=True, width="stretch")
        else:
            st.info("No valid historical readings are stored for this sensor yet.")


@st.cache_resource
def get_anomaly_detector() -> IsolationForestAnomalyDetector:
    """Cache the seeded demonstration model between Streamlit reruns."""
    return IsolationForestAnomalyDetector()


@st.cache_resource
def get_mqtt_receiver(
    database_path: str,
    registry_items: tuple[tuple[str, str], ...],
) -> MqttSensorReceiver:
    """Share one non-blocking MQTT client for the selected local application DB."""
    return MqttSensorReceiver(
        Path(database_path),
        dict(registry_items),
    )


def render_operating_mode_controls(
    database_path: Path,
    sensor_registry: Mapping[str, str],
) -> tuple[OperatingMode, MqttReceiverSnapshot | None]:
    """Select a source and expose explicit MQTT connect/disconnect controls."""
    mode = st.selectbox(
        "Operating mode",
        options=["SIMULATION", "HARDWARE", "OFFLINE"],
        key="operating_mode",
    )
    receiver: MqttSensorReceiver | None = None
    was_active = st.session_state.get("_smartevac_mqtt_active", False)
    if mode == "HARDWARE" or was_active:
        receiver = get_mqtt_receiver(
            str(database_path),
            tuple(sorted(sensor_registry.items())),
        )

    if mode == "SIMULATION":
        if receiver is not None and was_active:
            receiver.stop()
            st.session_state["_smartevac_mqtt_active"] = False
        st.caption(
            "SIMULATION reads only the simulation database source; physical "
            "MQTT readings are not mixed into this view."
        )
        return mode, None

    if mode == "OFFLINE":
        if receiver is not None and was_active:
            receiver.stop()
            st.session_state["_smartevac_mqtt_active"] = False
        st.warning(
            "OFFLINE mode: no live hardware readings are used. Historical "
            "HARDWARE records remain labelled and are not treated as current."
        )
        return mode, None

    assert receiver is not None
    connect_column, disconnect_column, refresh_column = st.columns(3)
    connect_clicked = connect_column.button(
        "Connect / reconnect to MQTT",
        key="mqtt_connect",
    )
    disconnect_clicked = disconnect_column.button(
        "Disconnect MQTT",
        key="mqtt_disconnect",
    )
    refresh_column.button("Refresh hardware status", key="mqtt_refresh")
    if connect_clicked:
        started = receiver.start()
        st.session_state["_smartevac_mqtt_active"] = started
        if not started:
            st.warning("MQTT is unavailable; hardware readings remain unavailable.")
    if disconnect_clicked:
        receiver.stop()
        st.session_state["_smartevac_mqtt_active"] = False

    snapshot = receiver.snapshot()
    if snapshot.connected:
        st.success("MQTT connected; accepting HARDWARE messages only.")
    else:
        st.warning(
            "MQTT is not connected. No live hardware readings are arriving; "
            "hardware locations remain unknown to routing."
        )
    st.caption(
        "Connection: "
        f"{snapshot.connection_status} · Last received message: "
        f"{snapshot.last_message_received_at or 'None'}"
    )
    st.caption("Use Refresh hardware status to display newly received MQTT messages.")
    if snapshot.last_error:
        st.caption(f"MQTT detail: {snapshot.last_error}")
    try:
        message_events = get_sensor_message_events(
            database_path,
            source="HARDWARE",
            limit=5,
        )
    except (OSError, sqlite3.Error) as error:
        st.error(f"Could not load MQTT event log from SQLite: {error}")
        message_events = [
            {
                "sensor_id": event.sensor_id,
                "status": event.status,
                "received_at": event.received_at,
                "detail": event.detail,
            }
            for event in snapshot.recent_messages[-5:]
        ]
    if not message_events and snapshot.recent_messages:
        message_events = [
            {
                "sensor_id": event.sensor_id,
                "status": event.status,
                "received_at": event.received_at,
                "detail": event.detail,
            }
            for event in snapshot.recent_messages[-5:]
        ]
    for event in message_events:
        if event["status"] == "REJECTED":
            st.error(
                f"Rejected MQTT message from "
                f"{event['sensor_id'] or 'unknown sensor'} at "
                f"{event['received_at']}: {event['detail']}"
            )
    return mode, snapshot


def render_exit_indicator_output(
    route_result: HazardAwareRoute | None,
    mode: OperatingMode,
    receiver_snapshot: MqttReceiverSnapshot | None,
) -> None:
    """Show an explicit simulated indicator command without implying actuation."""
    adapter = st.session_state.get("_simulated_exit_indicator")
    if not isinstance(adapter, SimulatedExitIndicatorAdapter):
        adapter = SimulatedExitIndicatorAdapter()
        st.session_state["_simulated_exit_indicator"] = adapter
    if mode == "HARDWARE" and (
        receiver_snapshot is None or not receiver_snapshot.connected
    ):
        command = (
            adapter.update_route(route_result)
            if route_result is not None and not route_result.available
            else adapter.communication_failure(
                "MQTT is unavailable; physical output delivery is not possible."
            )
        )
    elif mode == "OFFLINE" and (
        route_result is None or route_result.available
    ):
        command = adapter.communication_failure(
            "OFFLINE mode; physical output delivery is not possible."
        )
    else:
        command = adapter.update_route(route_result)
    st.subheader("Exit indicator output")
    st.info(
        f"SIMULATED indicator state: **{command.state}**"
        + (f" · exit {command.exit_id}" if command.exit_id else "")
    )
    st.caption(
        f"{command.detail} No physical LED is configured or verified. "
        "Broker connectivity alone does not confirm indicator hardware."
    )


def render_intelligence_dashboard(
    intelligence_outputs: list[IntelligenceOutput],
) -> None:
    """Display hazard, statistical anomaly, and reliability as separate results."""
    st.header("Environmental intelligence")
    st.caption(
        "Hazard classification, statistical anomaly, and sensor reliability are "
        "independent assessments. Experimental thresholds are not certified."
    )
    if not intelligence_outputs:
        st.info("No monitored locations are configured.")
        return
    for output in intelligence_outputs:
        with st.expander(f"{output.location_id} · {output.sensor_id}"):
            data_trustworthy = (
                output.data_available
                and output.sensor_reliability.status == "RELIABLE"
            )
            hazard_color = (
                {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}[
                    output.hazard_level
                ]
                if data_trustworthy
                else "violet"
            )
            hazard_label = (
                f"Hazard classification: {output.hazard_level}"
                if data_trustworthy
                else (
                    f"Hazard classification: {output.hazard_level} "
                    "(conservative; data untrusted)"
                )
            )
            hazard_column, anomaly_column, reliability_column = st.columns(3)
            hazard_column.markdown(
                f":{hazard_color}[**{hazard_label}**]"
            )
            st.write(output.hazard_reason)
            anomaly_column.write(f"Anomaly: {output.anomaly_status}")
            anomaly_column.caption(output.anomaly_reason)
            reliability_column.write(
                f"Sensor reliability: {output.sensor_reliability.status}"
            )
            for issue in output.sensor_reliability.issues:
                reliability_column.caption(issue)
            st.caption(
                f"Data available: {'Yes' if output.data_available else 'No'} · "
                f"Timestamp: {output.timestamp or 'Unavailable'}"
            )


def render_routing_dashboard(
    graph: nx.Graph | None,
    intelligence_outputs: list[IntelligenceOutput],
) -> HazardAwareRoute | None:
    """Recalculate route guidance from the current intelligence on each run."""
    st.header("Evacuation guidance")
    st.caption(
        "Routes use current sensor intelligence and schematic demonstration "
        "costs. Guidance is illustrative and not certified for real emergencies."
    )
    if graph is None:
        st.info("Routing is unavailable until a valid building model is loaded.")
        return None

    location_ids = sorted(graph.nodes)
    preferred_start = "R01" if "R01" in graph else location_ids[0]
    if st.session_state.get("route_start_location") not in location_ids:
        st.session_state["route_start_location"] = preferred_start
    selected_start = st.selectbox(
        "Starting room/location",
        options=location_ids,
        format_func=lambda node_id: (
            f"{graph.nodes[node_id].get('name', node_id)} · {node_id}"
        ),
        key="route_start_location",
    )
    try:
        result = find_hazard_aware_route(
            graph,
            selected_start,
            intelligence_outputs,
        )
    except ValueError as error:
        st.error(f"Could not calculate a route: {error}")
        return None

    if result.available:
        st.success(f"Recommended exit: {result.selected_exit}")
        route_column, cost_column = st.columns(2)
        route_column.write("Ordered route")
        route_column.write(" → ".join(result.route_nodes))
        cost_column.metric(
            "Demonstration route cost",
            f"{result.total_cost:.2f}" if result.total_cost is not None else "Unavailable",
        )
        st.write(result.explanation)
    else:
        st.error("NO SAFE ROUTE AVAILABLE")
        st.write(result.explanation)

    with st.expander("Blocked, avoided, and unassessed locations"):
        avoided_anything = False
        for heading, entries in (
            ("Blocked locations", result.blocked_locations),
            ("Blocked passages", result.blocked_passages),
            ("Unavailable or unsafe exits", result.avoided_exits),
            (
                "Unassessed, unmonitored locations (still traversable)",
                result.unassessed_locations,
            ),
        ):
            if entries:
                avoided_anything = True
                st.write(heading)
                for location, reason in sorted(entries.items()):
                    st.write(f"- {location}: {reason}")
        if not avoided_anything:
            st.write("No locations, passages, or exits were excluded.")
    return result


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 1.5rem;}
        [data-testid="stMetricValue"] {font-size: 1.65rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title(APP_TITLE)
    st.caption(
        "AI-driven dynamic emergency exit guidance · Single-floor academic prototype"
    )
    st.warning(
        "Academic proof of concept only — this prototype is not a certified "
        "fire detection or life-safety system."
    )

    try:
        building = load_building_config(BUILDING_CONFIG_PATH)
        graph = build_graph(building)
        sensor_registry = get_sensor_registry(graph)
    except (OSError, ValueError) as error:
        st.error(f"Could not load the temporary building model: {error}")
        st.stop()

    database_path = _dashboard_database_path()
    st.header("System overview")
    mode, receiver_snapshot = render_operating_mode_controls(
        database_path,
        sensor_registry,
    )
    if mode == "SIMULATION":
        source: DataSource = "SIMULATION"
        unavailable_sensor_ids, rejected_readings = render_scenario_controls(
            graph,
            sensor_registry,
            database_path,
        )
        communication_status = {
            sensor_id: "SIMULATED"
            for sensor_id in sensor_registry
        }
    else:
        source = "HARDWARE"
        st.info(
            "Scenario generation is disabled in HARDWARE and OFFLINE modes. "
            "Switch to SIMULATION to run the Phase 6 demonstrations."
        )
        communication_status = (
            receiver_snapshot.sensor_status
            if mode == "HARDWARE" and receiver_snapshot is not None
            else {sensor_id: "OFFLINE" for sensor_id in sensor_registry}
        )
        unavailable_sensor_ids = tuple(
            sensor_id
            for sensor_id in sensor_registry
            if communication_status.get(sensor_id)
            not in {"LIVE", "DUPLICATE"}
        )
        try:
            message_events = get_sensor_message_events(
                database_path,
                source="HARDWARE",
                limit=50,
            )
        except (OSError, sqlite3.Error) as error:
            st.error(f"Could not load MQTT event log from SQLite: {error}")
            message_events = [
                {
                    "sensor_id": event.sensor_id,
                    "status": event.status,
                    "detail": event.detail,
                }
                for event in (
                    receiver_snapshot.recent_messages
                    if receiver_snapshot is not None
                    else ()
                )
            ]
        rejected_readings = tuple(
            (str(event["sensor_id"] or "Unknown sensor"), str(event["detail"]))
            for event in message_events
            if event["status"] == "REJECTED"
        )

    st.write(f"Operating mode: **{mode}**")
    try:
        stored_readings = get_latest_sensor_readings(database_path, source=source)
        if mode == "SIMULATION":
            current_readings = effective_readings_for_intelligence(
                stored_readings,
                unavailable_sensor_ids,
            )
        else:
            active_hardware_sensors = {
                sensor_id
                for sensor_id, status in communication_status.items()
                if status in {"LIVE", "DUPLICATE"}
            }
            current_readings = {
                sensor_id: reading
                for sensor_id, reading in stored_readings.items()
                if sensor_id in active_hardware_sensors
            }
        history_by_sensor: dict[str, list[dict[str, object]]] = {}
        for sensor_id in sensor_registry:
            history = get_sensor_history(
                database_path,
                sensor_id,
                sensor_registry=sensor_registry,
                limit=FROZEN_READING_REPEAT_COUNT,
                source=source,
            )
            current = current_readings.get(sensor_id)
            if history and current is not None and history[-1] == current:
                history = history[:-1]
            history_by_sensor[sensor_id] = history
    except (OSError, sqlite3.Error) as error:
        st.error(
            "SQLite is unavailable. No stored readings are treated as current; "
            f"monitored locations will be treated as unknown. Details: {error}"
        )
        stored_readings = {}
        current_readings = {}
        history_by_sensor = {}
    intelligence_outputs = build_intelligence_outputs(
        sensor_registry,
        current_readings,
        get_anomaly_detector(),
        reading_history=history_by_sensor,
    )

    confirmed_hazard_locations = {
        output.location_id
        for output in intelligence_outputs
        if output.data_available
        and output.sensor_reliability.status == "RELIABLE"
        and output.hazard_level in {"HIGH", "MEDIUM"}
    }
    unreliable_locations = {
        output.location_id
        for output in intelligence_outputs
        if not output.data_available
        or output.sensor_reliability.status != "RELIABLE"
    }
    unassessed_count = sum(
        not metadata.get("sensor_ids") and not metadata.get("sensor_id")
        for _, metadata in graph.nodes(data=True)
    )
    overview_columns = st.columns(4)
    overview_columns[0].metric("Operating mode", mode)
    overview_columns[1].metric("Locations", graph.number_of_nodes())
    overview_columns[2].metric("Sensors", len(sensor_registry))
    overview_columns[3].metric(
        "Emergency exits",
        len(get_emergency_exits(graph)),
    )
    status_columns = st.columns(3)
    status_columns[0].metric(
        "HIGH / MEDIUM locations",
        len(confirmed_hazard_locations),
    )
    status_columns[1].metric(
        "Unreliable / unavailable",
        len(unreliable_locations),
    )
    status_columns[2].metric("Unassessed locations", unassessed_count)
    st.caption(
        "Unassessed locations have no configured sensor and are not confirmed safe."
    )

    building_tab, sensor_tab, intelligence_tab, routing_tab = st.tabs(
        [
            "Building visualisation",
            "Sensor monitoring",
            "Environmental intelligence",
            "Evacuation guidance",
        ]
    )
    with routing_tab:
        route_result = render_routing_dashboard(graph, intelligence_outputs)
        render_exit_indicator_output(
            route_result,
            mode,
            receiver_snapshot,
        )
    with building_tab:
        st.caption(
            building.get(
                "coordinate_note",
                "Layout is schematic and not a measured building design.",
            )
        )
        st.plotly_chart(
            create_floor_plan_figure(
                building,
                graph,
                intelligence_outputs,
                route_result,
            ),
            width="stretch",
            key="building_floor_plan",
        )
        st.caption(
            "Legend: LOW (green), MEDIUM (amber), HIGH (red), UNASSESSED (grey), "
            "UNRELIABLE (purple). Dark outlines mark sensor positions; crosses "
            "mark route-blocked locations."
        )
    with sensor_tab:
        render_sensor_dashboard(
            sensor_registry,
            stored_readings,
            intelligence_outputs,
            unavailable_sensor_ids,
            rejected_readings,
            database_path,
            source,
            communication_status,
        )
    with intelligence_tab:
        render_intelligence_dashboard(intelligence_outputs)

    st.caption(
        "SmartEvac is a demonstration interface only. Do not use it to direct a "
        "real evacuation."
    )


if __name__ == "__main__":
    main()
