import json
import sqlite3
from datetime import datetime, timedelta, timezone

import networkx as nx
import pytest

from config import (
    FROZEN_READING_REPEAT_COUNT,
    HAZARD_THRESHOLDS,
    ROUTE_MEDIUM_HAZARD_PENALTY,
)
from core.building import (
    ROOM_TYPES,
    apply_runtime_blockages,
    build_graph,
    find_disconnected_components,
    get_emergency_exits,
    get_room_locations,
    get_sensor_registry,
    get_sensor_locations,
    load_building_config,
)
from core.intelligence import (
    AnomalyModelEvaluation,
    AnomalyResult,
    HazardModelEvaluation,
    IntelligenceOutput,
    IsolationForestAnomalyDetector,
    MlHazardClassifier,
    SensorReliabilityResult,
    assess_sensor_reliability,
    build_intelligence_outputs,
    classify_hazard,
    generate_demo_anomalous_validation_data,
    generate_demo_hazard_training_data,
    generate_demo_normal_training_data,
)
from core.data import (
    create_sensor_reading,
    generate_simulated_readings,
    get_latest_sensor_readings,
    get_sensor_history,
    ingest_sensor_reading,
    initialize_database,
    load_sensor_readings,
    store_sensor_reading,
    validate_sensor_reading,
    validate_sensor_reading_result,
)
from core.routing import find_hazard_aware_route, find_route


def test_sensor_reading_round_trips_through_sqlite(tmp_path):
    reading = create_sensor_reading(
        "S01",
        "R01",
        smoke=10,
        air_quality=20,
        temperature=22.5,
        humidity=45,
        timestamp="2026-01-01T12:00:00+00:00",
    )
    database_path = tmp_path / "nested" / "readings.sqlite3"

    row_id = store_sensor_reading(database_path, reading)

    assert row_id == 1
    assert load_sensor_readings(database_path) == [reading]


def test_sensor_reading_rejects_timezone_free_timestamp():
    with pytest.raises(ValueError, match="timezone"):
        create_sensor_reading(
            "S01",
            "R01",
            smoke=10,
            air_quality=20,
            temperature=22.5,
            humidity=45,
            timestamp="2026-01-01T12:00:00",
        )


def test_database_creation_builds_readings_schema(tmp_path):
    database_path = tmp_path / "nested" / "sensor.sqlite3"

    initialize_database(database_path)

    assert database_path.exists()
    with sqlite3.connect(database_path) as connection:
        columns = {
            column[1]
            for column in connection.execute("PRAGMA table_info(sensor_readings)")
        }
    assert {
        "sensor_id",
        "room_id",
        "smoke",
        "air_quality",
        "temperature",
        "humidity",
        "timestamp",
    }.issubset(columns)


def test_ingestion_accepts_registered_sensor_and_retrieves_latest(tmp_path):
    database_path = tmp_path / "sensor.sqlite3"
    registry = {"S01": "R01"}
    reading = _valid_reading()

    result = ingest_sensor_reading(database_path, reading, registry)

    assert result.accepted
    assert result.row_id == 1
    assert get_latest_sensor_readings(database_path) == {"S01": reading}


def test_ingestion_rejects_invalid_reading_without_creating_database(tmp_path):
    database_path = tmp_path / "sensor.sqlite3"
    reading = _valid_reading()
    reading["smoke"] = "not-a-number"

    result = ingest_sensor_reading(database_path, reading, {"S01": "R01"})

    assert not result.accepted
    assert result.error == "smoke must be a number"
    assert not database_path.exists()


def test_ingestion_rejects_unknown_sensor_and_wrong_location(tmp_path):
    database_path = tmp_path / "sensor.sqlite3"
    reading = _valid_reading()

    unknown_sensor = ingest_sensor_reading(database_path, reading, {"S02": "R01"})
    wrong_location = ingest_sensor_reading(database_path, reading, {"S01": "R02"})
    unknown_location_reading = _valid_reading(room_id="R99")
    unknown_location = ingest_sensor_reading(
        database_path,
        unknown_location_reading,
        {"S01": "R01"},
    )

    assert not unknown_sensor.accepted
    assert unknown_sensor.error == "Unknown sensor_id: S01"
    assert not wrong_location.accepted
    assert "registered at R02" in wrong_location.error
    assert not unknown_location.accepted
    assert "not R99" in unknown_location.error
    assert not database_path.exists()


def test_multiple_readings_retrieve_latest_and_ordered_history(tmp_path):
    database_path = tmp_path / "sensor.sqlite3"
    registry = {"S01": "R01"}
    first = _valid_reading(timestamp="2026-01-01T10:00:00+00:00")
    second = _valid_reading(
        smoke=18,
        timestamp="2026-01-01T10:05:00+00:00",
    )

    assert ingest_sensor_reading(database_path, first, registry).accepted
    assert ingest_sensor_reading(database_path, second, registry).accepted

    assert get_latest_sensor_readings(database_path) == {"S01": second}
    assert get_sensor_history(database_path, "S01", registry) == [first, second]
    assert get_sensor_history(database_path, "S01", registry, limit=1) == [second]


def test_latest_and_history_use_timestamps_not_insertion_order(tmp_path):
    database_path = tmp_path / "sensor.sqlite3"
    registry = {"S01": "R01"}
    newer = _valid_reading(
        smoke=18,
        timestamp="2026-01-01T10:05:00+00:00",
    )
    older = _valid_reading(timestamp="2026-01-01T15:00:00+05:30")

    assert ingest_sensor_reading(database_path, newer, registry).accepted
    assert ingest_sensor_reading(database_path, older, registry).accepted

    assert get_latest_sensor_readings(database_path)["S01"] == newer
    assert get_sensor_history(database_path, "S01", registry) == [older, newer]


def test_timezone_offset_is_preserved_in_database(tmp_path):
    database_path = tmp_path / "sensor.sqlite3"
    reading = _valid_reading(timestamp="2026-01-01T15:30:00+05:30")

    assert ingest_sensor_reading(database_path, reading, {"S01": "R01"}).accepted

    assert get_sensor_history(database_path, "S01", {"S01": "R01"})[0][
        "timestamp"
    ] == "2026-01-01T15:30:00+05:30"


def test_simulated_sensors_map_to_configured_building_locations():
    building = load_building_config(_building_config_path())
    registry = get_sensor_registry(build_graph(building))

    assert len(registry) == 7
    assert registry["S01"] == "R01"
    assert registry["S03"] == "LAB01"
    assert set(registry.values()).issubset(
        {node["id"] for node in building["nodes"]}
    )


def test_simulator_supports_progressive_and_invalid_scenarios():
    registry = {"S01": "R01"}
    normal = generate_simulated_readings(registry, timestamp="2026-01-01T10:00:00+00:00")
    smoke_early = generate_simulated_readings(
        registry, "smoke_increasing", step=0, timestamp="2026-01-01T10:00:00+00:00"
    )
    smoke_later = generate_simulated_readings(
        registry, "smoke_increasing", step=1, timestamp="2026-01-01T10:05:00+00:00"
    )
    temperature = generate_simulated_readings(
        registry,
        "temperature_increasing",
        step=1,
        timestamp="2026-01-01T10:05:00+00:00",
    )
    combined = generate_simulated_readings(
        registry,
        "combined_increasing",
        step=1,
        timestamp="2026-01-01T10:05:00+00:00",
    )
    missing = generate_simulated_readings(
        registry, "missing_values", timestamp="2026-01-01T10:00:00+00:00"
    )[0]
    invalid = generate_simulated_readings(
        registry, "invalid_values", timestamp="2026-01-01T10:00:00+00:00"
    )[0]

    assert smoke_later[0]["smoke"] > smoke_early[0]["smoke"] > normal[0]["smoke"]
    assert temperature[0]["temperature"] > normal[0]["temperature"]
    assert combined[0]["smoke"] > normal[0]["smoke"]
    assert combined[0]["temperature"] > normal[0]["temperature"]
    assert "humidity" not in missing
    assert validate_sensor_reading_result(missing, registry).error.startswith(
        "Missing required fields"
    )
    assert not validate_sensor_reading_result(invalid, registry).valid


def test_repeated_dashboard_scenarios_change_values_without_changing_hazard():
    registry = {"S01": "R01"}
    readings = [
        generate_simulated_readings(
            registry,
            "normal",
            step=step,
            timestamp=f"2026-01-01T10:00:0{step}+00:00",
        )[0]
        for step in range(5)
    ]

    reliability = assess_sensor_reliability(
        readings[-1],
        previous_readings=readings[:-1],
        now=datetime.fromisoformat(readings[-1]["timestamp"]),
    )

    assert len({reading["humidity"] for reading in readings}) == len(readings)
    assert all(classify_hazard(reading).hazard_level == "LOW" for reading in readings)
    assert reliability.status == "RELIABLE"


@pytest.mark.parametrize(
    ("scenario", "target_location", "expected_smoke"),
    [
        ("smoke_classroom", "R01", 28.0),
        ("high_hazard_lab", "LAB01", 65.0),
        ("high_hazard_corridor", "C-N", 69.0),
    ],
)
def test_targeted_hazard_scenarios_generate_readings_for_one_location(
    scenario,
    target_location,
    expected_smoke,
):
    registry = get_sensor_registry(
        build_graph(load_building_config(_building_config_path()))
    )

    readings = generate_simulated_readings(
        registry,
        scenario,
        timestamp="2026-01-01T10:00:00+00:00",
        target_location=target_location,
    )
    target_reading = next(
        reading for reading in readings if reading["room_id"] == target_location
    )

    assert target_reading["smoke"] == expected_smoke
    assert all(
        reading["smoke"] < 20
        for reading in readings
        if reading["room_id"] != target_location
    )


def test_no_safe_route_scenario_marks_all_monitored_locations_high():
    registry = get_sensor_registry(
        build_graph(load_building_config(_building_config_path()))
    )

    readings = generate_simulated_readings(
        registry,
        "no_safe_route",
        timestamp="2026-01-01T10:00:00+00:00",
        target_location="C-N",
    )

    assert all(reading["smoke"] >= HAZARD_THRESHOLDS["smoke_high"] for reading in readings)


@pytest.mark.parametrize(
    ("scenario", "target_location", "expected_error"),
    [
        ("sensor_missing", "R01", "Missing required fields"),
        ("sensor_invalid", "R01", "smoke must be a number"),
    ],
)
def test_targeted_sensor_failure_scenarios_remain_rejected(
    scenario,
    target_location,
    expected_error,
):
    registry = get_sensor_registry(
        build_graph(load_building_config(_building_config_path()))
    )
    readings = generate_simulated_readings(
        registry,
        scenario,
        timestamp="2026-01-01T10:00:00+00:00",
        target_location=target_location,
    )
    target_reading = next(
        reading for reading in readings if reading["room_id"] == target_location
    )

    result = validate_sensor_reading_result(target_reading, registry)

    assert not result.valid
    assert result.error.startswith(expected_error)


def test_scenario_dashboard_renders_and_ingests_only_on_submission(tmp_path):
    from contextlib import closing
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from app import DASHBOARD_SCENARIOS
    from core.data import SIMULATION_SCENARIOS

    database_path = tmp_path / "dashboard.sqlite3"
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    dashboard = AppTest.from_file(str(app_path), default_timeout=45)
    dashboard.session_state["_smartevac_database_path"] = str(database_path)
    dashboard.run()

    assert not dashboard.exception
    scenario_selector = next(
        widget
        for widget in dashboard.selectbox
        if widget.key == "scenario_selection"
    )
    assert tuple(scenario_selector.options) == tuple(
        SIMULATION_SCENARIOS[scenario] for scenario in DASHBOARD_SCENARIOS
    )
    assert any(
        chart.key == "building_floor_plan"
        for chart in dashboard.get("plotly_chart")
    )

    def set_scenario(value):
        next(
            widget
            for widget in dashboard.selectbox
            if widget.key == "scenario_selection"
        ).set_value(value)

    set_scenario("smoke_classroom")
    dashboard.button[0].click().run()
    assert not dashboard.exception
    with closing(sqlite3.connect(database_path)) as connection:
        rows_after_apply = connection.execute(
            "SELECT COUNT(*) FROM sensor_readings"
        ).fetchone()[0]

    dashboard.run()
    with closing(sqlite3.connect(database_path)) as connection:
        rows_after_rerun = connection.execute(
            "SELECT COUNT(*) FROM sensor_readings"
        ).fetchone()[0]
    assert rows_after_apply == rows_after_rerun == 7

    set_scenario("normal")
    dashboard.button[1].click().run()
    assert not dashboard.exception
    with closing(sqlite3.connect(database_path)) as connection:
        rows_after_restore = connection.execute(
            "SELECT COUNT(*) FROM sensor_readings"
        ).fetchone()[0]
    assert rows_after_restore == 14
    assert get_latest_sensor_readings(database_path)["S01"]["smoke"] == 3.0

    set_scenario("no_safe_route")
    dashboard.button[0].click().run()
    assert not dashboard.exception
    assert any("NO SAFE ROUTE AVAILABLE" in item.value for item in dashboard.error)
    with closing(sqlite3.connect(database_path)) as connection:
        rows_after_no_route = connection.execute(
            "SELECT COUNT(*) FROM sensor_readings"
        ).fetchone()[0]
    assert rows_after_no_route == 21


def test_dashboard_theme_toggle_preserves_state_and_readings(tmp_path):
    from contextlib import closing
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    database_path = tmp_path / "theme-dashboard.sqlite3"
    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=45,
    )
    dashboard.session_state["_smartevac_database_path"] = str(database_path)
    dashboard.run()

    assert not dashboard.exception
    assert dashboard.session_state["ui_theme"] == "Dark"
    scenario_selector = next(
        widget for widget in dashboard.selectbox if widget.key == "scenario_selection"
    )
    scenario_selector.set_value("smoke_classroom")
    next(
        widget
        for widget in dashboard.button
        if widget.label == "Apply selected scenario"
    ).click().run()
    assert not dashboard.exception

    with closing(sqlite3.connect(database_path)) as connection:
        rows_before_theme_change = connection.execute(
            "SELECT COUNT(*) FROM sensor_readings"
        ).fetchone()[0]
    assert rows_before_theme_change == 7
    assert dashboard.session_state["active_scenario"] == "smoke_classroom"
    assert next(
        widget for widget in dashboard.selectbox if widget.key == "operating_mode"
    ).value == "SIMULATION"

    next(
        widget for widget in dashboard.selectbox if widget.key == "ui_theme"
    ).set_value("Light").run()
    assert not dashboard.exception
    assert dashboard.session_state["ui_theme"] == "Light"
    assert dashboard.session_state["active_scenario"] == "smoke_classroom"
    assert next(
        widget for widget in dashboard.selectbox if widget.key == "scenario_selection"
    ).value == "smoke_classroom"
    assert next(
        widget for widget in dashboard.selectbox if widget.key == "operating_mode"
    ).value == "SIMULATION"

    expected_sections = {
        "System overview",
        "Sensor monitoring",
        "Environmental intelligence",
        "Evacuation guidance",
    }
    assert expected_sections.issubset(
        {element.value for element in dashboard.header}
    )
    assert any(
        chart.key == "building_floor_plan"
        for chart in dashboard.get("plotly_chart")
    )

    dashboard.run()
    assert not dashboard.exception
    assert dashboard.session_state["ui_theme"] == "Light"
    with closing(sqlite3.connect(database_path)) as connection:
        rows_after_theme_reruns = connection.execute(
            "SELECT COUNT(*) FROM sensor_readings"
        ).fetchone()[0]
    assert rows_after_theme_reruns == rows_before_theme_change


def test_floor_plan_figure_themes_preserve_map_geometry_and_status_meaning():
    from app import _THEME_TOKENS, create_floor_plan_figure
    from config import BUILDING_CONFIG_PATH

    building = load_building_config(BUILDING_CONFIG_PATH)
    graph = build_graph(building)
    sensor_id, location_id = next(iter(get_sensor_registry(graph).items()))
    low_output = IntelligenceOutput(
        location_id=location_id,
        hazard_level="LOW",
        hazard_reason="Normal demonstration reading.",
        anomaly_status="NORMAL",
        sensor_reliability=SensorReliabilityResult(
            status="RELIABLE",
            issues=(),
        ),
        timestamp=None,
        data_available=True,
        sensor_id=sensor_id,
        anomaly_reason="Normal demonstration reading.",
    )

    figures = {
        theme: create_floor_plan_figure(
            building,
            graph,
            [low_output],
            None,
            theme=theme,
        )
        for theme in ("Dark", "Light")
    }
    dark_figure, light_figure = figures["Dark"], figures["Light"]

    assert dark_figure.layout.plot_bgcolor == _THEME_TOKENS["Dark"]["background"]
    assert light_figure.layout.plot_bgcolor == _THEME_TOKENS["Light"]["background"]
    assert dark_figure.layout.height == light_figure.layout.height == 700
    assert dark_figure.layout.xaxis.range == light_figure.layout.xaxis.range == (-5, 125)
    assert dark_figure.layout.yaxis.range == light_figure.layout.yaxis.range == (-5, 105)

    def trace_geometry(figure):
        return [
            (
                trace.type,
                list(trace.x) if trace.x is not None else [],
                list(trace.y) if trace.y is not None else [],
            )
            for trace in figure.data
        ]

    assert trace_geometry(dark_figure) == trace_geometry(light_figure)
    node_trace = next(trace for trace in dark_figure.data if trace.mode == "markers+text")
    colors_by_status = {
        metadata[1]: color
        for metadata, color in zip(node_trace.customdata, node_trace.marker.color)
    }
    assert colors_by_status["LOW"] != colors_by_status["UNASSESSED"]


def test_database_unavailable_does_not_crash_dashboard_on_scenario_submit(tmp_path):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    blocker = tmp_path / "not-a-directory"
    blocker.write_text("occupied", encoding="utf-8")
    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=45,
    )
    dashboard.session_state["_smartevac_database_path"] = str(
        blocker / "readings.sqlite3"
    )

    dashboard.run()
    assert not dashboard.exception

    next(
        widget
        for widget in dashboard.selectbox
        if widget.key == "scenario_selection"
    ).set_value("normal")
    next(
        widget
        for widget in dashboard.button
        if widget.label == "Apply selected scenario"
    ).click().run()

    assert not dashboard.exception
    assert any(
        "Could not apply the simulated scenario" in item.value
        for item in dashboard.error
    )
    assert not any(
        "Applied SIMULATED scenario" in item.value
        for item in dashboard.success
    )


def test_scenario_label_clears_when_its_database_is_missing(tmp_path):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=45,
    )
    dashboard.session_state["_smartevac_database_path"] = str(
        tmp_path / "removed-database.sqlite3"
    )
    dashboard.session_state["active_scenario"] = "no_safe_route"
    dashboard.session_state["scenario_unavailable_sensor_ids"] = ()
    dashboard.session_state["scenario_rejected_readings"] = ()

    dashboard.run()

    assert not dashboard.exception
    assert not any(
        "Active scenario: SIMULATED" in item.value
        for item in dashboard.caption
    )
    assert any("No scenario has been applied" in item.value for item in dashboard.info)


def test_scenario_data_updates_hazard_and_route_outputs(tmp_path):
    from app import apply_simulated_scenario

    class NotAssessedDetector:
        def assess(self, reading):
            return AnomalyResult("NOT_ASSESSED", "Not assessed in this test.")

    graph = build_graph(load_building_config(_building_config_path()))
    registry = get_sensor_registry(graph)
    database_path = tmp_path / "scenario.sqlite3"
    detector = NotAssessedDetector()

    smoke_result = apply_simulated_scenario(
        database_path,
        graph,
        registry,
        "smoke_classroom",
    )
    smoke_outputs = build_intelligence_outputs(
        registry,
        get_latest_sensor_readings(database_path),
        detector,
    )
    smoke_by_location = {output.location_id: output for output in smoke_outputs}
    assert smoke_result.accepted_count == len(registry)
    assert smoke_by_location["R01"].hazard_level == "MEDIUM"

    lab_result = apply_simulated_scenario(
        database_path,
        graph,
        registry,
        "high_hazard_lab",
    )
    lab_outputs = build_intelligence_outputs(
        registry,
        get_latest_sensor_readings(database_path),
        detector,
    )
    lab_by_location = {output.location_id: output for output in lab_outputs}
    assert lab_result.target_location == "LAB01"
    assert lab_by_location["LAB01"].hazard_level == "HIGH"

    corridor_result = apply_simulated_scenario(
        database_path,
        graph,
        registry,
        "high_hazard_corridor",
    )
    corridor_outputs = build_intelligence_outputs(
        registry,
        get_latest_sensor_readings(database_path),
        detector,
    )
    corridor_by_location = {
        output.location_id: output for output in corridor_outputs
    }
    assert corridor_result.target_location == "C-N"
    assert corridor_by_location["C-N"].hazard_level == "HIGH"
    assert not find_hazard_aware_route(
        graph,
        "R01",
        corridor_outputs,
    ).available

    no_route_result = apply_simulated_scenario(
        database_path,
        graph,
        registry,
        "no_safe_route",
    )
    no_route_outputs = build_intelligence_outputs(
        registry,
        get_latest_sensor_readings(database_path),
        detector,
    )
    assert no_route_result.target_location == "C-N"
    assert not find_hazard_aware_route(graph, "R01", no_route_outputs).available

    apply_simulated_scenario(database_path, graph, registry, "normal")
    restored_outputs = build_intelligence_outputs(
        registry,
        get_latest_sensor_readings(database_path),
        detector,
    )
    restored_by_location = {
        output.location_id: output for output in restored_outputs
    }
    assert restored_by_location["C-N"].hazard_level == "LOW"
    assert find_hazard_aware_route(graph, "R01", restored_outputs).available


@pytest.mark.parametrize("scenario", ["sensor_missing", "sensor_invalid"])
def test_rejected_scenario_input_is_unavailable_without_erasing_history(
    tmp_path,
    scenario,
):
    from app import apply_simulated_scenario, effective_readings_for_intelligence

    class NotAssessedDetector:
        def assess(self, reading):
            return AnomalyResult("NOT_ASSESSED", "Not assessed in this test.")

    graph = build_graph(load_building_config(_building_config_path()))
    registry = get_sensor_registry(graph)
    database_path = tmp_path / f"{scenario}.sqlite3"
    apply_simulated_scenario(database_path, graph, registry, "normal")

    result = apply_simulated_scenario(database_path, graph, registry, scenario)
    latest = get_latest_sensor_readings(database_path)
    current = effective_readings_for_intelligence(
        latest,
        result.unavailable_sensor_ids,
    )
    outputs = build_intelligence_outputs(registry, current, NotAssessedDetector())
    classroom = next(output for output in outputs if output.location_id == "R01")

    assert result.accepted_count == len(registry) - 1
    assert result.unavailable_sensor_ids == ("S01",)
    assert "S01" in latest
    assert "S01" not in current
    assert not classroom.data_available
    assert classroom.sensor_reliability.status == "UNAVAILABLE"


def test_simulated_readings_ingest_through_shared_pipeline(tmp_path):
    graph = build_graph(load_building_config(_building_config_path()))
    registry = get_sensor_registry(graph)
    generated = generate_simulated_readings(
        registry,
        timestamp="2026-01-01T10:00:00+00:00",
    )
    database_path = tmp_path / "sensor.sqlite3"

    results = [
        ingest_sensor_reading(database_path, reading, registry)
        for reading in generated
    ]

    assert all(result.accepted for result in results)
    assert len(get_latest_sensor_readings(database_path)) == len(registry)


def test_history_rejects_unknown_sensor(tmp_path):
    with pytest.raises(ValueError, match="Unknown sensor_id"):
        get_sensor_history(tmp_path / "missing.sqlite3", "UNKNOWN", {"S01": "R01"})


def test_building_config_loads_successfully():
    building = load_building_config(_building_config_path())

    assert building["name"]
    assert all(
        isinstance(node["coordinates"], dict)
        for node in building["nodes"]
    )


def test_building_config_rejects_unknown_edge_endpoint(tmp_path):
    config_path = tmp_path / "building.json"
    building = _minimal_building()
    building["edges"] = [{"source": "ROOM", "target": "missing"}]
    _write_config(config_path, building)

    with pytest.raises(ValueError, match="unknown node id"):
        load_building_config(config_path)


def test_building_model_has_unique_node_ids():
    building = load_building_config(_building_config_path())
    node_ids = [node["id"] for node in building["nodes"]]

    assert len(node_ids) == len(set(node_ids))


def test_building_config_rejects_duplicate_node_ids(tmp_path):
    config_path = tmp_path / "building.json"
    building = _minimal_building()
    building["nodes"].append(dict(building["nodes"][0]))
    _write_config(config_path, building)

    with pytest.raises(ValueError, match="Duplicate building node id"):
        load_building_config(config_path)


def test_floorplan_can_omit_courtyard_for_future_buildings(tmp_path):
    config_path = tmp_path / "building.json"
    building = _minimal_building()
    del building["floorplan"]["courtyard_boundary"]
    _write_config(config_path, building)

    assert load_building_config(config_path)["name"] == "Test building"


def test_building_has_at_least_two_emergency_exits():
    graph = build_graph(load_building_config(_building_config_path()))

    assert len(get_emergency_exits(graph)) >= 2


def test_building_contains_required_academic_spaces():
    building = load_building_config(_building_config_path())
    node_types = [node["type"] for node in building["nodes"]]

    assert node_types.count("classroom") >= 6
    assert node_types.count("laboratory") >= 2
    assert "faculty_room" in node_types
    assert "staff_room" in node_types
    assert "storage_room" in node_types
    assert "common_area" in node_types


def test_rooms_connect_to_corridor_or_intersection_nodes():
    graph = build_graph(load_building_config(_building_config_path()))

    for room in get_room_locations(graph):
        assert any(
            graph.nodes[neighbor]["type"] in {"corridor", "intersection"}
            for neighbor in graph.neighbors(room["id"])
        ), room["id"]


def test_building_graph_preserves_locations_and_is_connected():
    building = load_building_config(_building_config_path())
    graph = build_graph(building)

    assert graph.number_of_nodes() == len(building["nodes"])
    assert graph.number_of_edges() == len(building["edges"])
    assert graph.nodes["R01"]["name"] == "Classroom 1"
    assert not find_disconnected_components(graph)
    assert len(get_room_locations(graph)) >= 9


def test_disconnected_components_are_reported():
    building = _minimal_building()
    building["nodes"].append(
        {
            "id": "UNCONNECTED",
            "name": "Unconnected room",
            "type": "classroom",
            "coordinates": {"x": 20, "y": 20},
        }
    )
    graph = build_graph(building)

    assert len(find_disconnected_components(graph)) == 2


def test_sensor_locations_are_read_from_node_metadata():
    building = _minimal_building()
    building["nodes"][0]["sensor_ids"] = ["S01"]
    graph = build_graph(building)

    assert [location["id"] for location in get_sensor_locations(graph)] == ["ROOM"]


def test_route_avoids_caller_blocked_location():
    graph = nx.Graph(
        [
            ("R01", "H01"),
            ("H01", "E01"),
            ("R01", "H02"),
            ("H02", "E01"),
        ]
    )

    assert find_route(graph, "R01", "E01", blocked_nodes={"H01"}) == [
        "R01",
        "H02",
        "E01",
    ]


def test_hazard_aware_route_selects_lowest_cost_available_exit():
    graph = _route_graph()

    result = find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="LOW")],
    )

    assert result.available
    assert result.selected_exit == "EXIT-A"
    assert result.route_nodes == ("START", "JUNCTION", "EXIT-A")
    assert result.total_cost == 2
    assert "evaluating 2 eligible exit" in result.explanation


def test_high_hazard_blocks_shortest_route_and_selects_alternative():
    graph = _route_graph()

    result = find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="HIGH")],
    )

    assert result.available
    assert result.selected_exit == "EXIT-B"
    assert result.route_nodes == ("START", "ALTERNATE", "EXIT-B")
    assert "JUNCTION" in result.blocked_locations


def test_medium_route_is_penalized_in_favour_of_safer_alternative():
    graph = _route_graph()

    result = find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="MEDIUM")],
    )

    assert result.selected_exit == "EXIT-B"
    assert result.total_cost == 4
    assert f"{ROUTE_MEDIUM_HAZARD_PENALTY:g}" in result.explanation


def test_unknown_or_unreliable_monitored_location_is_excluded():
    graph = _route_graph()

    result = find_hazard_aware_route(
        graph,
        "START",
        [
            _route_intelligence(
                "JUNCTION",
                reliability="UNRELIABLE",
                available=False,
            )
        ],
    )

    assert result.selected_exit == "EXIT-B"
    assert "Unknown/unreliable" in result.blocked_locations["JUNCTION"]


def test_missing_intelligence_blocks_configured_monitored_location():
    graph = _route_graph()

    result = find_hazard_aware_route(graph, "START", [])

    assert "JUNCTION" in result.blocked_locations
    assert "No current intelligence output" in result.blocked_locations["JUNCTION"]


def test_unmonitored_locations_are_unassessed_but_remain_traversable():
    graph = _route_graph()

    result = find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="HIGH")],
    )

    assert result.available
    assert "ALTERNATE" in result.route_nodes
    assert "ALTERNATE" in result.unassessed_locations
    assert "unassessed" in result.unassessed_locations["ALTERNATE"]


def test_unsafe_exit_is_not_selected():
    graph = _route_graph()
    graph.nodes["EXIT-A"]["available"] = False

    result = find_hazard_aware_route(graph, "START", [])

    assert result.selected_exit == "EXIT-B"
    assert "EXIT-A" in result.avoided_exits


def test_all_exits_are_evaluated_and_cheapest_available_is_selected():
    graph = _route_graph()
    graph.nodes["EXIT-A"]["status"] = "closed"

    result = find_hazard_aware_route(graph, "START", [])

    assert result.selected_exit == "EXIT-B"
    assert set(result.avoided_exits) == {"EXIT-A"}


def test_no_safe_route_is_reported_when_all_paths_are_blocked():
    graph = _route_graph()

    result = find_hazard_aware_route(
        graph,
        "START",
        [
            _route_intelligence("JUNCTION", hazard="HIGH"),
            _route_intelligence("ALTERNATE", hazard="HIGH"),
        ],
    )

    assert not result.available
    assert result.selected_exit is None
    assert result.total_cost is None
    assert "No safe route is available" in result.explanation


def test_invalid_start_is_reported_without_raising():
    result = find_hazard_aware_route(_route_graph(), "MISSING", [])

    assert not result.available
    assert "Invalid starting location" in result.explanation


def test_disconnected_graph_reports_no_safe_route():
    graph = _route_graph()
    graph.remove_edge("START", "JUNCTION")
    graph.remove_edge("START", "ALTERNATE")

    result = find_hazard_aware_route(graph, "START", [])

    assert not result.available
    assert "disconnected" in result.explanation


def test_unsafe_passage_is_avoided():
    graph = _route_graph()
    graph["START"]["JUNCTION"]["unsafe"] = True

    result = find_hazard_aware_route(graph, "START", [])

    assert result.selected_exit == "EXIT-B"
    assert "START <-> JUNCTION" in result.blocked_passages


def test_route_recalculates_when_hazard_changes_and_restores_when_cleared():
    graph = _route_graph()

    normal = find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="LOW")],
    )
    hazardous = find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="HIGH")],
    )
    restored = find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="LOW")],
    )

    assert normal.selected_exit == "EXIT-A"
    assert hazardous.selected_exit == "EXIT-B"
    assert restored.selected_exit == "EXIT-A"


def test_anomaly_status_alone_does_not_change_route():
    graph = _route_graph()

    normal = find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="LOW")],
    )
    anomalous = find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="LOW", anomaly="ANOMALOUS")],
    )

    assert anomalous.route_nodes == normal.route_nodes


def test_hazard_aware_routing_does_not_mutate_original_graph():
    graph = _route_graph()
    original_nodes = list(graph.nodes(data=True))
    original_edges = list(graph.edges(data=True))

    find_hazard_aware_route(
        graph,
        "START",
        [_route_intelligence("JUNCTION", hazard="HIGH")],
    )

    assert list(graph.nodes(data=True)) == original_nodes
    assert list(graph.edges(data=True)) == original_edges
    assert all("route_cost" not in data for _, _, data in graph.edges(data=True))


def test_invalid_reading_is_rejected_before_storage(tmp_path):
    reading = create_sensor_reading(
        "S01",
        "R01",
        smoke=10,
        air_quality=20,
        temperature=22.5,
        humidity=45,
        timestamp="2026-01-01T12:00:00+00:00",
    )
    reading["smoke"] = -1

    with pytest.raises(ValueError, match="cannot be negative"):
        validate_sensor_reading(reading)


def test_hazard_classification_low_medium_and_high():
    low = classify_hazard(_valid_reading())
    medium = classify_hazard(_valid_reading(smoke=28.0))
    high = classify_hazard(_valid_reading(smoke=65.0))

    assert low.hazard_level == "LOW"
    assert "smoke=" in low.reason
    assert medium.hazard_level == "MEDIUM"
    assert "smoke=" in medium.reason
    assert high.hazard_level == "HIGH"
    assert "smoke=" in high.reason


def test_combined_medium_readings_classify_as_high():
    reading = _valid_reading(
        smoke=32.0,
        temperature=35.0,
    )

    result = classify_hazard(reading)

    assert result.hazard_level == "HIGH"


def test_ml_hazard_classifier_evaluates_without_leakage_and_supports_replacement():
    readings, labels = generate_demo_hazard_training_data(sample_count=300, random_state=7)
    assert len(readings) == len(labels) == 300
    assert set(labels) == {"LOW", "MEDIUM", "HIGH"}

    classifier = MlHazardClassifier(readings, labels, random_state=7, test_size=0.25)
    assert isinstance(classifier.evaluation, HazardModelEvaluation)
    assert classifier.evaluation.train_count == 225
    assert classifier.evaluation.test_count == 75
    assert classifier.evaluation.accuracy >= 0.90
    assert classifier.evaluation.macro_f1 >= 0.90

    # Custom teammate classifier can be injected via build_intelligence_outputs.
    class CustomTeammateClassifier:
        def classify(self, reading, *, location_id=None, sensor_registry=None):
            from core.intelligence import HazardClassification
            return HazardClassification(location_id, "MEDIUM", "Custom teammate model", None)

    outputs = build_intelligence_outputs(
        {"S01": "R01"},
        {"S01": _valid_reading()},
        IsolationForestAnomalyDetector(),
        hazard_classifier=CustomTeammateClassifier(),
    )
    assert outputs[0].hazard_level == "MEDIUM"
    assert outputs[0].hazard_reason == "Custom teammate model"
    assert outputs[0].anomaly_score is not None


def test_isolation_forest_evaluates_held_out_normal_and_anomalous_combinations():
    detector = IsolationForestAnomalyDetector()
    assert isinstance(detector.evaluation, AnomalyModelEvaluation)
    assert detector.evaluation.normal_specificity >= 0.85
    assert detector.evaluation.anomaly_recall >= 0.90

    anomalous_samples = generate_demo_anomalous_validation_data(sample_count=12, random_state=11)
    assert all(detector.assess(sample).status == "ANOMALOUS" for sample in anomalous_samples)


@pytest.mark.parametrize(
    "overrides",
    [
        {"temperature": "invalid"},
        {"air_quality": float("nan")},
    ],
)
def test_invalid_readings_are_conservatively_classified_high(overrides):
    result = classify_hazard(_valid_reading(**overrides))

    assert result.hazard_level == "HIGH"
    assert "conservatively classified HIGH" in result.reason


def test_missing_reading_is_conservatively_classified_high():
    result = classify_hazard({})

    assert result.hazard_level == "HIGH"
    assert "hazard cannot be ruled out" in result.reason
    assert result.timestamp is None


def test_classifier_accepts_configurable_thresholds():
    thresholds = dict(HAZARD_THRESHOLDS)
    thresholds["smoke_medium"] = 10
    result = classify_hazard(_valid_reading(smoke=12), thresholds=thresholds)

    assert result.hazard_level == "MEDIUM"


def test_isolation_forest_assesses_normal_and_extreme_demo_readings():
    detector = IsolationForestAnomalyDetector()
    normal = generate_demo_normal_training_data()[0]
    extreme = _valid_reading(
        smoke=450,
        air_quality=950,
        temperature=140,
        humidity=99,
    )

    normal_result = detector.assess(normal)
    anomaly_result = detector.assess(extreme)

    assert normal_result.status in {"NORMAL", "ANOMALOUS"}
    assert anomaly_result.status == "ANOMALOUS"
    assert "does not establish sensor malfunction" in anomaly_result.reason
    assert anomaly_result.score is not None


def test_isolation_forest_training_is_reproducible():
    training = generate_demo_normal_training_data(sample_count=64, random_state=17)
    first = IsolationForestAnomalyDetector(training, random_state=17)
    second = IsolationForestAnomalyDetector(training, random_state=17)
    reading = _valid_reading(smoke=100, air_quality=200, temperature=40, humidity=90)

    first_result = first.assess(reading)
    second_result = second.assess(reading)

    assert first_result.status == second_result.status
    assert first_result.score == pytest.approx(second_result.score)


def test_anomaly_detector_handles_insufficient_training_data():
    detector = IsolationForestAnomalyDetector(
        [],
        min_training_samples=10,
    )

    result = detector.assess(_valid_reading())

    assert detector.model is None
    assert result.status == "NOT_ASSESSED"
    assert "At least 10 valid training readings" in result.reason


def test_reliability_detects_stale_and_out_of_range_data():
    now = datetime(2026, 1, 1, 10, 5, tzinfo=timezone.utc)
    stale = _valid_reading(timestamp="2026-01-01T10:00:00+00:00")
    out_of_range = _valid_reading(smoke=600)

    stale_result = assess_sensor_reliability(
        stale,
        now=now,
        stale_after_seconds=120,
    )
    range_result = assess_sensor_reliability(out_of_range, now=now)

    assert stale_result.status == "UNRELIABLE"
    assert any("stale" in issue for issue in stale_result.issues)
    assert range_result.status == "UNRELIABLE"
    assert any("outside the configured demonstration range" in issue for issue in range_result.issues)


def test_reliability_detects_repeated_frozen_readings():
    first_timestamp = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    previous = [
        _valid_reading(
            timestamp=(first_timestamp + timedelta(seconds=index)).isoformat()
        )
        for index in range(FROZEN_READING_REPEAT_COUNT - 1)
    ]
    current_time = first_timestamp + timedelta(seconds=FROZEN_READING_REPEAT_COUNT)
    current = _valid_reading(timestamp=current_time.isoformat())

    result = assess_sensor_reliability(
        current,
        previous_readings=previous,
        now=current_time,
        stale_after_seconds=60,
    )

    assert result.status == "UNRELIABLE"
    assert any("repeat the same values" in issue for issue in result.issues)


def test_anomaly_does_not_suppress_high_hazard():
    class AnomalousDetector:
        def assess(self, reading):
            return AnomalyResult("ANOMALOUS", "Unusual measurements.")

    reading = _valid_reading(smoke=HAZARD_THRESHOLDS["smoke_high"])
    output = build_intelligence_outputs(
        {"S01": "R01"},
        {"S01": reading},
        AnomalousDetector(),
    )[0]

    assert output.anomaly_status == "ANOMALOUS"
    assert output.hazard_level == "HIGH"


def test_unified_output_includes_missing_data_and_required_fields():
    class NotAssessedDetector:
        def assess(self, reading):
            return AnomalyResult("NOT_ASSESSED", "No model result.")

    outputs = build_intelligence_outputs(
        {"S01": "R01", "S02": "R02"},
        {"S01": _valid_reading()},
        NotAssessedDetector(),
        now=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
    )
    available, missing = outputs

    assert available.location_id == "R01"
    assert available.hazard_level == "LOW"
    assert available.hazard_reason
    assert available.anomaly_status == "NOT_ASSESSED"
    assert available.sensor_reliability.status == "RELIABLE"
    assert available.timestamp == _valid_reading()["timestamp"]
    assert available.data_available
    assert missing.location_id == "R02"
    assert missing.hazard_level == "HIGH"
    assert missing.anomaly_status == "NOT_ASSESSED"
    assert missing.sensor_reliability.status == "UNAVAILABLE"
    assert not missing.data_available


def test_floorplan_room_rectangles_do_not_overlap_courtyard_or_cover_markers():
    from app import create_floor_plan_figure
    from config import BUILDING_CONFIG_PATH

    building = load_building_config(BUILDING_CONFIG_PATH)
    graph = build_graph(building)
    courtyard = building["floorplan"]["courtyard_boundary"]
    cx_min = min(point["x"] for point in courtyard)
    cx_max = max(point["x"] for point in courtyard)
    cy_min = min(point["y"] for point in courtyard)
    cy_max = max(point["y"] for point in courtyard)
    room_size = building["floorplan"]["display_room_size"]
    half_w, half_h = room_size["width"] / 2, room_size["height"] / 2

    for room in get_room_locations(graph):
        rx, ry = room["coordinates"]["x"], room["coordinates"]["y"]
        disjoint_x = (rx + half_w <= cx_min) or (rx - half_w >= cx_max)
        disjoint_y = (ry + half_h <= cy_min) or (ry - half_h >= cy_max)
        assert disjoint_x or disjoint_y, f"{room['id']} overlaps courtyard"

    figure = create_floor_plan_figure(building, graph, [], None, theme="Dark")
    rect_shapes = [shape for shape in figure.layout.shapes if shape.type == "rect"]
    assert len(rect_shapes) == len(get_room_locations(graph))
    assert all(shape.layer == "below" for shape in rect_shapes)


def test_runtime_exit_and_passage_blockages_do_not_mutate_base_graph():
    building = load_building_config(_building_config_path())
    base_graph = build_graph(building)
    intelligence = [
        _route_intelligence(location_id, hazard="LOW")
        for location_id in set(get_sensor_registry(base_graph).values())
    ]

    normal_route = find_hazard_aware_route(base_graph, "R01", intelligence)
    assert normal_route.available
    assert normal_route.selected_exit == "EXIT-N"

    exit_blocked_graph = apply_runtime_blockages(
        base_graph,
        blocked_exits=["EXIT-N"],
    )
    alt_exit_route = find_hazard_aware_route(exit_blocked_graph, "R01", intelligence)
    assert alt_exit_route.available
    assert alt_exit_route.selected_exit == "EXIT-S"
    assert "EXIT-N" in alt_exit_route.avoided_exits

    passage_blocked_graph = apply_runtime_blockages(
        base_graph,
        blocked_passages=["C-N <-> I-NW"],
    )
    rerouted = find_hazard_aware_route(passage_blocked_graph, "R01", intelligence)
    assert rerouted.available
    assert "I-NW <-> C-N" in rerouted.blocked_passages
    assert rerouted.selected_exit == "EXIT-S"

    all_blocked_graph = apply_runtime_blockages(
        base_graph,
        blocked_exits=["EXIT-N", "EXIT-S"],
    )
    no_route = find_hazard_aware_route(all_blocked_graph, "R01", intelligence)
    assert not no_route.available

    # Base graph and unblocked routing remain untouched.
    assert "available" not in base_graph.nodes["EXIT-N"]
    assert "available" not in base_graph["C-N"]["I-NW"]
    restored_route = find_hazard_aware_route(base_graph, "R01", intelligence)
    assert restored_route.selected_exit == "EXIT-N"


def test_runtime_blockage_rejects_invalid_exits_and_passages():
    graph = build_graph(load_building_config(_building_config_path()))

    with pytest.raises(ValueError, match="not a configured exit"):
        apply_runtime_blockages(graph, blocked_exits=["R01"])
    with pytest.raises(ValueError, match="Unknown exit"):
        apply_runtime_blockages(graph, blocked_exits=["EXIT-UNKNOWN"])
    with pytest.raises(ValueError, match="Unknown passage"):
        apply_runtime_blockages(graph, blocked_passages=["R01 <-> EXIT-N"])


def test_multiple_evacuation_origins_and_invalid_origin_handling():
    graph = build_graph(load_building_config(_building_config_path()))
    intelligence = [
        _route_intelligence(location_id, hazard="LOW")
        for location_id in set(get_sensor_registry(graph).values())
    ]

    r01_route = find_hazard_aware_route(graph, "R01", intelligence)
    r04_route = find_hazard_aware_route(graph, "R04", intelligence)
    fac01_route = find_hazard_aware_route(graph, "FAC01", intelligence)
    invalid_route = find_hazard_aware_route(graph, "INVALID_ROOM", intelligence)

    assert r01_route.available and r01_route.selected_exit == "EXIT-N"
    assert r04_route.available and r04_route.selected_exit == "EXIT-S"
    assert fac01_route.available and fac01_route.selected_exit == "EXIT-N"
    assert not invalid_route.available
    assert "Invalid starting location" in invalid_route.explanation


def test_targeted_progressive_escalation_and_frozen_stale_scenarios(tmp_path):
    from app import apply_simulated_scenario, effective_readings_for_intelligence

    class NotAssessedDetector:
        def assess(self, reading):
            return AnomalyResult("NOT_ASSESSED", "Not assessed in this test.")

    graph = build_graph(load_building_config(_building_config_path()))
    registry = get_sensor_registry(graph)

    # Progressive escalation targets a single selected room without marking all sensors HIGH.
    step0 = generate_simulated_readings(
        registry,
        "smoke_increasing",
        step=0,
        timestamp="2026-12-04T12:00:00+00:00",
        target_location="R04",
    )
    step2 = generate_simulated_readings(
        registry,
        "smoke_increasing",
        step=2,
        timestamp="2026-12-04T12:01:00+00:00",
        target_location="R04",
    )
    step5 = generate_simulated_readings(
        registry,
        "smoke_increasing",
        step=5,
        timestamp="2026-12-04T12:02:00+00:00",
        target_location="R04",
    )
    r04_0 = next(r for r in step0 if r["room_id"] == "R04")
    r04_2 = next(r for r in step2 if r["room_id"] == "R04")
    r04_5 = next(r for r in step5 if r["room_id"] == "R04")
    r01_5 = next(r for r in step5 if r["room_id"] == "R01")
    assert classify_hazard(r04_0).hazard_level == "LOW"
    assert classify_hazard(r04_2).hazard_level == "MEDIUM"
    assert classify_hazard(r04_5).hazard_level == "HIGH"
    assert classify_hazard(r01_5).hazard_level == "LOW"

    # Frozen sensor scenario triggers existing repeated-value reliability check.
    frozen_db = tmp_path / "frozen.sqlite3"
    frozen_result = apply_simulated_scenario(
        frozen_db,
        graph,
        registry,
        "frozen_sensor",
        target_location="R04",
    )
    assert frozen_result.accepted_count == len(registry) + FROZEN_READING_REPEAT_COUNT - 1
    latest_frozen = get_latest_sensor_readings(frozen_db)
    history_s02 = get_sensor_history(
        frozen_db,
        "S02",
        sensor_registry=registry,
        limit=FROZEN_READING_REPEAT_COUNT,
    )[:-1]
    outputs_frozen = build_intelligence_outputs(
        registry,
        latest_frozen,
        NotAssessedDetector(),
        reading_history={"S02": history_s02},
    )
    r04_frozen = next(o for o in outputs_frozen if o.location_id == "R04")
    assert r04_frozen.sensor_reliability.status == "UNRELIABLE"
    assert any("repeat the same values" in issue for issue in r04_frozen.sensor_reliability.issues)

    # Stale sensor scenario triggers stale check even after prior normal readings,
    # and restoring normal appends fresh readings while preserving historical rows.
    stale_db = tmp_path / "stale.sqlite3"
    apply_simulated_scenario(stale_db, graph, registry, "normal")
    stale_result = apply_simulated_scenario(
        stale_db,
        graph,
        registry,
        "stale_sensor",
        target_location="R01",
    )
    assert stale_result.reading_overrides is not None
    effective_stale = effective_readings_for_intelligence(
        get_latest_sensor_readings(stale_db),
        stale_result.unavailable_sensor_ids,
        stale_result.reading_overrides,
    )
    outputs_stale = build_intelligence_outputs(registry, effective_stale, NotAssessedDetector())
    r01_stale = next(o for o in outputs_stale if o.location_id == "R01")
    assert r01_stale.sensor_reliability.status == "UNRELIABLE"
    assert any("Reading is stale" in issue for issue in r01_stale.sensor_reliability.issues)

    rows_before_restore = len(load_sensor_readings(stale_db))
    apply_simulated_scenario(stale_db, graph, registry, "normal")
    rows_after_restore = len(load_sensor_readings(stale_db))
    assert rows_after_restore == rows_before_restore + len(registry)
    outputs_restored = build_intelligence_outputs(
        registry,
        get_latest_sensor_readings(stale_db),
        NotAssessedDetector(),
    )
    assert all(o.sensor_reliability.status == "RELIABLE" for o in outputs_restored)
    assert find_hazard_aware_route(graph, "R01", outputs_restored).available


def test_dashboard_runtime_blockages_origin_and_stale_db_preservation(tmp_path):
    from contextlib import closing
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    database_path = tmp_path / "phase1-dashboard.sqlite3"
    old_timestamp = (datetime.now(timezone.utc) - timedelta(seconds=600)).isoformat()
    building = load_building_config(_building_config_path())
    registry = get_sensor_registry(build_graph(building))
    for reading in generate_simulated_readings(registry, "normal", timestamp=old_timestamp):
        assert ingest_sensor_reading(database_path, reading, registry).accepted

    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=45,
    )
    dashboard.session_state["_smartevac_database_path"] = str(database_path)
    dashboard.run()
    assert not dashboard.exception
    assert any("stale historical records" in w.value for w in dashboard.warning)
    assert any("NO SAFE ROUTE AVAILABLE" in e.value for e in dashboard.error)

    # Restore normal conditions appends fresh rows without erasing historical stale rows.
    next(
        w for w in dashboard.button if w.label == "Restore normal conditions"
    ).click().run()
    assert not dashboard.exception
    with closing(sqlite3.connect(database_path)) as conn:
        total_rows = conn.execute("SELECT COUNT(*) FROM sensor_readings").fetchone()[0]
    assert total_rows == len(registry) * 2
    assert any("EXIT-N" in w.value and "CONDITIONAL ROUTE" in w.value for w in dashboard.warning)

    # Blocking EXIT-N switches route to EXIT-S; selecting R04 routes to EXIT-S.
    next(
        w for w in dashboard.multiselect if w.key == "runtime_blocked_exits"
    ).set_value(["EXIT-N"]).run()
    assert not dashboard.exception
    assert any("EXIT-S" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))

    next(
        w for w in dashboard.button if w.key == "reset_runtime_blockages"
    ).click().run()
    assert not dashboard.exception
    assert any("EXIT-N" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))

    next(
        w for w in dashboard.selectbox if w.key == "route_start_location"
    ).set_value("R04").run()
    assert not dashboard.exception
    assert any("EXIT-S" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))

    # Blocking multiple passages around R04 yields NO SAFE ROUTE AVAILABLE.
    next(
        w for w in dashboard.multiselect if w.key == "runtime_blocked_passages"
    ).set_value(["C-E <-> R04"]).run()
    assert not dashboard.exception
    assert any("NO SAFE ROUTE AVAILABLE" in e.value for e in dashboard.error)


def test_end_to_end_intelligence_routing_and_sensor_table_consistency(tmp_path):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    database_path = tmp_path / "e2e-dashboard.sqlite3"
    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=45,
    )
    dashboard.session_state["_smartevac_database_path"] = str(database_path)
    dashboard.run()
    assert not dashboard.exception

    # Apply normal conditions and verify intelligence tab + clean sensor table columns.
    next(
        w for w in dashboard.button if w.label == "Restore normal conditions"
    ).click().run()
    assert not dashboard.exception
    assert any("EXIT-N" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))
    assert any(
        "ML hazard classification" in item.value
        for item in (*dashboard.markdown, *dashboard.text)
    )
    assert any(
        "score " in item.value
        for item in (*dashboard.markdown, *dashboard.text)
    )
    sensor_df = dashboard.dataframe[0].value
    assert "Last valid timestamp" in sensor_df.columns
    assert "Last reading" not in sensor_df.columns
    assert "Mapped location" not in sensor_df.columns

    # Corridor HIGH hazard blocks C-N (R01 has no safe route, R04 still reaches EXIT-S).
    next(
        w for w in dashboard.selectbox if w.key == "scenario_selection"
    ).set_value("high_hazard_corridor")
    next(
        w for w in dashboard.button if w.label == "Apply selected scenario"
    ).click().run()
    assert not dashboard.exception
    assert any("NO SAFE ROUTE AVAILABLE" in e.value for e in dashboard.error)

    next(
        w for w in dashboard.selectbox if w.key == "route_start_location"
    ).set_value("R04").run()
    assert not dashboard.exception
    assert any("EXIT-S" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))

    # Frozen sensor scenario on R04 marks it UNRELIABLE, keeping R04 usable only as origin with conditional warning.
    next(
        w for w in dashboard.selectbox if w.key == "scenario_selection"
    ).set_value("frozen_sensor")
    next(
        w for w in dashboard.selectbox if w.key == "scenario_target_location"
    ).set_value("R04")
    next(
        w for w in dashboard.button if w.label == "Apply selected scenario"
    ).click().run()
    assert not dashboard.exception
    assert any("CONDITIONAL ROUTE" in w.value and "EXIT-S" in w.value for w in dashboard.warning)
    assert not any("Recommended exit: EXIT-S" in s.value for s in dashboard.success)

    # Restore normal and verify R01 recovers EXIT-N.
    next(
        w for w in dashboard.selectbox if w.key == "route_start_location"
    ).set_value("R01")
    next(
        w for w in dashboard.button if w.label == "Restore normal conditions"
    ).click().run()
    assert not dashboard.exception
    assert any("EXIT-N" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))


def test_phase2_demo_scenarios_execute_and_isolate_hardware(tmp_path):
    from app import (
        DEMO_SCENARIO_ORDER,
        effective_readings_for_intelligence,
        execute_demo_scenario,
    )

    class NotAssessedDetector:
        def assess(self, reading):
            return AnomalyResult("NOT_ASSESSED", "Not assessed in this test.")

    graph = build_graph(load_building_config(_building_config_path()))
    registry = get_sensor_registry(graph)
    db_path = tmp_path / "phase2-scenarios.sqlite3"
    detector = NotAssessedDetector()

    def evaluate(execution):
        latest = get_latest_sensor_readings(db_path, source="SIMULATION")
        current = effective_readings_for_intelligence(
            latest,
            execution.unavailable_sensor_ids,
            execution.reading_overrides,
        )
        history_by_sensor = {}
        for sid in registry:
            if sid in execution.history_overrides:
                history_by_sensor[sid] = execution.history_overrides[sid]
                continue
            hist = get_sensor_history(
                db_path,
                sid,
                sensor_registry=registry,
                limit=FROZEN_READING_REPEAT_COUNT,
                source="SIMULATION",
            )
            if hist and current.get(sid) is not None and hist[-1] == current[sid]:
                hist = hist[:-1]
            history_by_sensor[sid] = hist
        outputs = build_intelligence_outputs(
            registry,
            current,
            detector,
            reading_history=history_by_sensor,
        )
        runtime_graph = apply_runtime_blockages(
            graph,
            blocked_exits=execution.blocked_exits,
            blocked_passages=execution.blocked_passages,
        )
        route = find_hazard_aware_route(
            runtime_graph,
            execution.recommended_origin or "R01",
            outputs,
        )
        return outputs, route

    assert len(DEMO_SCENARIO_ORDER) == 6

    # 1. Normal Building Operation
    normal_exec = execute_demo_scenario(db_path, graph, registry, "normal_operation")
    normal_out, normal_route = evaluate(normal_exec)
    assert all(o.hazard_level == "LOW" and o.sensor_reliability.status == "RELIABLE" for o in normal_out)
    assert normal_route.available and normal_route.selected_exit == "EXIT-N"

    # 2. Smoke Hazard
    smoke_exec = execute_demo_scenario(
        db_path, graph, registry, "smoke_hazard", target_location="R04"
    )
    smoke_out, smoke_route = evaluate(smoke_exec)
    smoke_by_loc = {o.location_id: o for o in smoke_out}
    assert smoke_by_loc["R04"].hazard_level == "MEDIUM"
    assert smoke_by_loc["R01"].hazard_level == "LOW"
    assert smoke_route.available

    # 3. Escalating Emergency (Stage 1 -> Stage 2 -> Stage 3)
    s1 = execute_demo_scenario(
        db_path, graph, registry, "escalating_emergency", stage=1, target_location="C-N"
    )
    out1, route1 = evaluate(s1)
    assert next(o for o in out1 if o.location_id == "C-N").hazard_level == "MEDIUM"
    assert route1.available and "C-N" in route1.explanation

    s2 = execute_demo_scenario(
        db_path, graph, registry, "escalating_emergency", stage=2, target_location="C-N"
    )
    out2, _ = evaluate(s2)
    assert next(o for o in out2 if o.location_id == "C-N").hazard_level == "MEDIUM"

    s3 = execute_demo_scenario(
        db_path, graph, registry, "escalating_emergency", stage=3, target_location="C-N"
    )
    out3, route3 = evaluate(s3)
    assert next(o for o in out3 if o.location_id == "C-N").hazard_level == "HIGH"
    assert not route3.available

    # 4. Blocked Emergency Exit
    blocked_exec = execute_demo_scenario(
        db_path, graph, registry, "blocked_exit", blockage_target="EXIT-N"
    )
    _, blocked_route = evaluate(blocked_exec)
    assert blocked_route.available
    assert blocked_route.selected_exit == "EXIT-S"
    assert "EXIT-N" in blocked_route.avoided_exits

    # 5. Sensor Failure (frozen, stale, missing, invalid)
    for mode_name in ("frozen_sensor", "stale_sensor", "sensor_missing", "sensor_invalid"):
        fail_exec = execute_demo_scenario(
            db_path,
            graph,
            registry,
            "sensor_failure",
            target_location="R04",
            failure_mode=mode_name,
        )
        fail_out, fail_route = evaluate(fail_exec)
        r04_out = next(o for o in fail_out if o.location_id == "R04")
        assert r04_out.sensor_reliability.status in {"UNRELIABLE", "UNAVAILABLE"}
        assert "R04" in fail_route.blocked_locations

    # 6a. Combined Emergency (Critical -> No Safe Route)
    comb_crit = execute_demo_scenario(
        db_path,
        graph,
        registry,
        "combined_emergency",
        combined_preset="critical_no_route",
    )
    crit_out, crit_route = evaluate(comb_crit)
    crit_by_loc = {o.location_id: o for o in crit_out}
    assert crit_by_loc["C-N"].hazard_level == "HIGH"
    assert crit_by_loc["R04"].sensor_reliability.status == "UNRELIABLE"
    assert "EXIT-N" in crit_route.avoided_exits
    assert not crit_route.available

    # 6b. Combined Emergency (Reroute via EXIT-S)
    comb_reroute = execute_demo_scenario(
        db_path,
        graph,
        registry,
        "combined_emergency",
        combined_preset="reroute_south",
    )
    reroute_out, reroute_result = evaluate(comb_reroute)
    reroute_by_loc = {o.location_id: o for o in reroute_out}
    assert reroute_by_loc["LAB01"].hazard_level == "HIGH"
    assert reroute_by_loc["R04"].sensor_reliability.status == "UNRELIABLE"
    assert reroute_result.available and reroute_result.selected_exit == "EXIT-S"

    # Hardware stream remains completely isolated.
    assert get_latest_sensor_readings(db_path, source="HARDWARE") == {}


def test_phase2_scenario_demonstration_centre_dashboard_workflow(tmp_path):
    from contextlib import closing
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    database_path = tmp_path / "phase2-dashboard.sqlite3"
    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=60,
    )
    dashboard.session_state["_smartevac_database_path"] = str(database_path)
    dashboard.run()
    assert not dashboard.exception

    demo_selector = next(
        w for w in dashboard.selectbox if w.key == "demo_scenario_choice"
    )
    assert len(demo_selector.options) == 6

    # Start Scenario 1 (Normal)
    demo_selector.set_value("normal_operation")
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    assert not dashboard.exception
    assert any("EXIT-N" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))

    # Start Scenario 4 (Blocked Emergency Exit) -> reroutes to EXIT-S
    next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value("blocked_exit").run()
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    assert not dashboard.exception
    assert any("EXIT-S" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))
    assert dashboard.session_state["runtime_blocked_exits"] == ["EXIT-N"]

    # Rerun does not insert duplicate rows
    with closing(sqlite3.connect(database_path)) as conn:
        rows_before_rerun = conn.execute("SELECT COUNT(*) FROM sensor_readings").fetchone()[0]
    dashboard.run()
    assert not dashboard.exception
    with closing(sqlite3.connect(database_path)) as conn:
        rows_after_rerun = conn.execute("SELECT COUNT(*) FROM sensor_readings").fetchone()[0]
    assert rows_after_rerun == rows_before_rerun

    # Start Scenario 3 (Escalating Emergency) -> Stage 1, 2, 3
    next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value("escalating_emergency").run()
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    assert not dashboard.exception
    assert dashboard.session_state["demo_scenario_context"]["stage"] == 1

    next(w for w in dashboard.button if w.key == "demo_advance_stage").click().run()
    assert not dashboard.exception
    assert dashboard.session_state["demo_scenario_context"]["stage"] == 2

    next(w for w in dashboard.button if w.key == "demo_advance_stage").click().run()
    assert not dashboard.exception
    assert dashboard.session_state["demo_scenario_context"]["stage"] == 3
    assert any("NO SAFE ROUTE AVAILABLE" in e.value for e in dashboard.error)

    # Start Scenario 6 (Combined Emergency) -> No Safe Route
    next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value("combined_emergency").run()
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    assert not dashboard.exception
    assert any("NO SAFE ROUTE AVAILABLE" in e.value for e in dashboard.error)

    # Reset scenario clears blockages and restores EXIT-N
    next(w for w in dashboard.button if w.key == "demo_reset_scenario").click().run()
    assert not dashboard.exception
    assert dashboard.session_state["runtime_blocked_exits"] == []
    assert any("EXIT-N" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))

    # Incident timeline captured scenario, blockage, hazard, and route events
    events = dashboard.session_state["_dashboard_activity_events"]
    assert any("Scenario Centre" in ev["Affected"] for ev in events)
    assert any("EXIT-S" in ev["Description"] for ev in events)

    # Switching to HARDWARE mode isolates scenario centre and clears demo state
    next(w for w in dashboard.selectbox if w.key == "operating_mode").set_value("HARDWARE").run()
    assert not dashboard.exception
    assert "demo_active_scenario" not in dashboard.session_state
    assert get_latest_sensor_readings(database_path, source="HARDWARE") == {}


def _building_config_path():
    from config import BUILDING_CONFIG_PATH

    return BUILDING_CONFIG_PATH


def _minimal_building():
    return {
        "name": "Test building",
        "floorplan": {
            "outer_boundary": [
                {"x": 0, "y": 0},
                {"x": 10, "y": 0},
                {"x": 10, "y": 10},
                {"x": 0, "y": 0},
            ],
            "courtyard_boundary": [
                {"x": 3, "y": 3},
                {"x": 7, "y": 3},
                {"x": 7, "y": 7},
                {"x": 3, "y": 3},
            ],
            "display_room_size": {"width": 2, "height": 2},
        },
        "nodes": [
            {
                "id": "ROOM",
                "name": "Test room",
                "type": "classroom",
                "coordinates": {"x": 1, "y": 1},
            },
            {
                "id": "CORRIDOR",
                "name": "Test corridor",
                "type": "corridor",
                "coordinates": {"x": 2, "y": 2},
            },
        ],
        "edges": [{"source": "ROOM", "target": "CORRIDOR"}],
    }


def _write_config(path, building):
    path.write_text(json.dumps(building), encoding="utf-8")


def _valid_reading(**overrides):
    reading = create_sensor_reading(
        "S01",
        "R01",
        smoke=5,
        air_quality=60,
        temperature=21,
        humidity=45,
        timestamp="2026-01-01T10:00:00+00:00",
    )
    reading.update(overrides)
    return reading


def _route_graph():
    graph = nx.Graph()
    graph.add_nodes_from(
        [
            ("START", {"type": "classroom", "coordinates": {"x": 0, "y": 0}}),
            (
                "JUNCTION",
                {
                    "type": "corridor",
                    "coordinates": {"x": 1, "y": 0},
                    "sensor_ids": ["S-J"],
                },
            ),
            ("ALTERNATE", {"type": "corridor", "coordinates": {"x": 0, "y": 2}}),
            ("EXIT-A", {"type": "exit", "coordinates": {"x": 2, "y": 0}}),
            ("EXIT-B", {"type": "exit", "coordinates": {"x": 2, "y": 2}}),
        ]
    )
    graph.add_edge("START", "JUNCTION", distance=1)
    graph.add_edge("JUNCTION", "EXIT-A", distance=1)
    graph.add_edge("START", "ALTERNATE", distance=2)
    graph.add_edge("ALTERNATE", "EXIT-B", distance=2)
    return graph


def _route_intelligence(
    location_id,
    *,
    hazard="LOW",
    reliability="RELIABLE",
    available=True,
    anomaly="NORMAL",
):
    return IntelligenceOutput(
        location_id=location_id,
        hazard_level=hazard,
        hazard_reason=f"Test {hazard} result",
        anomaly_status=anomaly,
        sensor_reliability=SensorReliabilityResult(reliability, ()),
        timestamp="2026-01-01T10:00:00+00:00",
        data_available=available,
        sensor_id=f"S-{location_id}",
        anomaly_reason=f"Test {anomaly} result",
    )


def test_member1_package_inference_normal_extremes_missing_and_invalid():
    from ai_models.member1_anomaly import detect_sensor_anomaly, load_artifact
    from core.intelligence import Member1AnomalyDetector

    artifact = load_artifact()
    assert artifact["sklearn_version"] == "1.9.1"

    detector = Member1AnomalyDetector()
    assert detector.active_detector_name == Member1AnomalyDetector.PRIMARY_NAME
    assert not detector.is_fallback_active

    # 1. Normal reading (raw package & adapter preserve metadata/fields)
    normal_reading = _valid_reading(
        temperature=23.0,
        humidity=48.0,
        smoke=15.0,
        air_quality=50.0,
    )
    raw_normal = detect_sensor_anomaly(normal_reading)
    assert raw_normal["sensor_id"] == "S01"
    assert raw_normal["room_id"] == "R01"
    assert raw_normal["timestamp"] == normal_reading["timestamp"]
    assert raw_normal["status"] == "normal"

    adapted_normal = detector.assess(normal_reading)
    assert adapted_normal.status == "NORMAL"
    assert adapted_normal.score is not None
    assert adapted_normal.threshold is not None
    assert adapted_normal.detector_name == Member1AnomalyDetector.PRIMARY_NAME
    assert not adapted_normal.is_fallback

    # 2. Extreme smoke reading -> single_feature
    smoke_extreme = detector.assess(
        _valid_reading(temperature=23.0, humidity=48.0, smoke=650.0, air_quality=55.0)
    )
    assert smoke_extreme.status == "ANOMALOUS"
    assert smoke_extreme.pattern == "single_feature"
    assert smoke_extreme.detected_by is not None and "range_extreme" in smoke_extreme.detected_by

    # 3. Extreme temperature reading -> single_feature
    temp_extreme = detector.assess(
        _valid_reading(temperature=70.0, humidity=40.0, smoke=15.0, air_quality=50.0)
    )
    assert temp_extreme.status == "ANOMALOUS"
    assert temp_extreme.pattern == "single_feature"
    assert temp_extreme.detected_by is not None and "range_extreme" in temp_extreme.detected_by

    # 4. Multiple unusual features -> multi_feature
    multi_extreme = detector.assess(
        _valid_reading(temperature=65.0, humidity=30.0, smoke=550.0, air_quality=350.0)
    )
    assert multi_extreme.status == "ANOMALOUS"
    assert multi_extreme.pattern == "multi_feature"
    assert len(multi_extreme.deviating_features) >= 2

    # 5. Missing feature -> NOT_ASSESSED
    missing_smoke = _valid_reading()
    del missing_smoke["smoke"]
    missing_res = detector.assess(missing_smoke)
    assert missing_res.status == "NOT_ASSESSED"
    assert "Not scored" in missing_res.reason

    # 6. Invalid humidity -> NOT_ASSESSED
    invalid_hum = _valid_reading(humidity=140.0)
    invalid_res = detector.assess(invalid_hum)
    assert invalid_res.status == "NOT_ASSESSED"
    assert "outside scorable range" in invalid_res.reason


def test_member1_missing_artifact_and_incompatible_version_fallback(tmp_path):
    import joblib

    from ai_models.member1_anomaly.anomaly_detector import load_artifact
    from core.intelligence import Member1AnomalyDetector

    # 7. Missing model artifact activates fallback without crashing and exposes status
    missing_detector = Member1AnomalyDetector(artifact_path=tmp_path / "missing.joblib")
    result = missing_detector.assess(_valid_reading())
    assert missing_detector.is_fallback_active
    assert missing_detector.active_detector_name == Member1AnomalyDetector.FALLBACK_NAME
    assert missing_detector.load_error is not None
    assert result.is_fallback
    assert result.detector_name == Member1AnomalyDetector.FALLBACK_NAME
    assert "Fallback detector active" in result.reason
    assert result.status in {"NORMAL", "ANOMALOUS"}

    # 8. Incompatible sklearn_version artifact is rejected and triggers fallback
    bad_artifact_path = tmp_path / "bad_version.joblib"
    joblib.dump(
        {
            "model": None,
            "threshold": 0.5,
            "extreme_bounds": {},
            "baseline_median": {},
            "baseline_scale": {},
            "sklearn_version": "0.0.0-incompatible",
        },
        bad_artifact_path,
    )
    with pytest.raises(RuntimeError, match="Incompatible scikit-learn version"):
        load_artifact(bad_artifact_path)

    incompatible_detector = Member1AnomalyDetector(artifact_path=bad_artifact_path)
    fb_result = incompatible_detector.assess(_valid_reading())
    assert incompatible_detector.is_fallback_active
    assert "Incompatible scikit-learn version" in (incompatible_detector.load_error or "")
    assert fb_result.is_fallback
    assert fb_result.status in {"NORMAL", "ANOMALOUS"}


def test_member1_compatibility_and_responsibility_separation():
    from core.intelligence import Member1AnomalyDetector

    detector = Member1AnomalyDetector()
    # Low-temperature cold drop (5 C): extreme vs normal indoor training distribution,
    # yet valid/reliable and below MEDIUM/HIGH hazard thresholds.
    unusual_but_low_hazard = _valid_reading(
        sensor_id="S-J",
        room_id="JUNCTION",
        temperature=5.0,
        humidity=48.0,
        smoke=10.0,
        air_quality=50.0,
    )

    outputs = build_intelligence_outputs(
        {"S-J": "JUNCTION"},
        {"S-J": unusual_but_low_hazard},
        detector,
        now=datetime.fromisoformat(unusual_but_low_hazard["timestamp"]),
    )
    output = outputs[0]

    # 9. Compatible with IntelligenceOutput fields
    assert output.anomaly_status == "ANOMALOUS"
    assert output.anomaly_score is not None
    assert output.anomaly_threshold is not None
    assert output.anomaly_pattern == "single_feature"
    assert output.anomaly_detector_name == Member1AnomalyDetector.PRIMARY_NAME
    assert not output.anomaly_is_fallback

    # 10. Anomaly does NOT mark HIGH hazard, does NOT mark faulty, and does NOT block route
    assert output.hazard_level == "LOW"
    assert output.sensor_reliability.status == "RELIABLE"
    route = find_hazard_aware_route(_route_graph(), "START", outputs)
    assert route.available
    assert route.selected_exit == "EXIT-A"
    assert "JUNCTION" not in route.blocked_locations


def test_member1_dashboard_exposes_active_detector_and_survives_fallback(
    tmp_path,
    monkeypatch,
):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from app import get_anomaly_detector
    from core.intelligence import Member1AnomalyDetector

    # Normal Member 1 active detector visibility
    db_path = tmp_path / "member1-ui.sqlite3"
    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=60,
    )
    dashboard.session_state["_smartevac_database_path"] = str(db_path)
    dashboard.run()
    assert not dashboard.exception
    assert any(
        Member1AnomalyDetector.PRIMARY_NAME in item.value
        for item in dashboard.caption
    )

    # Fallback mode in dashboard exposes warning and never crashes
    import streamlit as st

    from ai_models.member1_anomaly.anomaly_detector import load_artifact

    st.cache_resource.clear()
    load_artifact.cache_clear()

    def _raise_missing(*args, **kwargs):
        raise FileNotFoundError("Simulated missing Member 1 artifact")

    monkeypatch.setattr(
        "ai_models.member1_anomaly.anomaly_detector.load_artifact",
        _raise_missing,
    )
    try:
        fb_dashboard = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=60,
        )
        fb_dashboard.session_state["_smartevac_database_path"] = str(
            tmp_path / "member1-fb.sqlite3"
        )
        fb_dashboard.run()
        assert not fb_dashboard.exception
        assert any(
            "Fallback anomaly detector is active" in w.value
            for w in fb_dashboard.warning
        )
    finally:
        monkeypatch.undo()
        st.cache_resource.clear()
        load_artifact.cache_clear()


def test_provisional_hazard_classifier_signals_combined_guard_and_unknown_handling():
    clf = MlHazardClassifier()
    assert clf.active_classifier_name == MlHazardClassifier.PRIMARY_NAME
    assert clf.is_provisional
    assert not clf.is_fallback_active

    # LOW: normal and non-hazardous humidity/cold variations
    for kw in (
        dict(smoke=5.0, air_quality=60.0, temperature=22.0, humidity=45.0),
        dict(smoke=5.0, air_quality=50.0, temperature=22.0, humidity=95.0),
        dict(smoke=5.0, air_quality=50.0, temperature=5.0, humidity=48.0),
    ):
        res = clf.classify(_valid_reading(**kw))
        assert res.hazard_level == "LOW"
        assert res.classifier_name == MlHazardClassifier.PRIMARY_NAME
        assert not res.is_fallback

    # MEDIUM: individual elevated signals
    for kw in (
        dict(smoke=28.0, air_quality=60.0, temperature=22.0, humidity=45.0),
        dict(smoke=5.0, air_quality=115.0, temperature=22.0, humidity=45.0),
        dict(smoke=5.0, air_quality=60.0, temperature=33.0, humidity=45.0),
    ):
        assert clf.classify(_valid_reading(**kw)).hazard_level == "MEDIUM"

    # HIGH: individual high signals and ALL three 2-signal combined MEDIUM pairs
    for kw in (
        dict(smoke=55.0, air_quality=60.0, temperature=22.0, humidity=45.0),
        dict(smoke=5.0, air_quality=165.0, temperature=22.0, humidity=45.0),
        dict(smoke=5.0, air_quality=60.0, temperature=45.0, humidity=45.0),
        dict(smoke=25.0, air_quality=60.0, temperature=32.0, humidity=45.0),
        dict(smoke=25.0, air_quality=115.0, temperature=22.0, humidity=45.0),
        dict(smoke=5.0, air_quality=115.0, temperature=32.0, humidity=45.0),
    ):
        assert clf.classify(_valid_reading(**kw)).hazard_level == "HIGH"

    # UNKNOWN / invalid / out-of-range inputs conservatively classify HIGH
    missing_field = _valid_reading()
    del missing_field["smoke"]
    for bad in (
        {},
        missing_field,
        _valid_reading(smoke=float("nan")),
        _valid_reading(smoke="bad"),
        _valid_reading(smoke=600.0),
        _valid_reading(humidity=140.0),
    ):
        res = clf.classify(bad)
        assert res.hazard_level == "HIGH"


def test_provisional_hazard_classifier_fallback_and_inference_error_safety():
    # Unfitted model falls back to deterministic thresholds
    unfitted = MlHazardClassifier([], [])
    assert unfitted.is_fallback_active
    assert unfitted.active_classifier_name == MlHazardClassifier.FALLBACK_NAME

    low_fb = unfitted.classify(_valid_reading(smoke=5.0, air_quality=60.0, temperature=22.0))
    med_fb = unfitted.classify(_valid_reading(smoke=25.0, air_quality=60.0, temperature=22.0))
    high_fb = unfitted.classify(_valid_reading(smoke=5.0, air_quality=115.0, temperature=32.0))
    assert low_fb.hazard_level == "LOW" and low_fb.is_fallback
    assert med_fb.hazard_level == "MEDIUM" and med_fb.is_fallback
    assert high_fb.hazard_level == "HIGH" and high_fb.is_fallback

    # Runtime inference failure falls back cleanly without crashing
    clf = MlHazardClassifier()

    class BrokenModel:
        def predict(self, _x):
            raise RuntimeError("Simulated inference crash")

    clf.model = BrokenModel()
    recovered = clf.classify(_valid_reading(smoke=25.0, air_quality=60.0, temperature=22.0))
    assert clf.is_fallback_active
    assert clf.active_classifier_name == MlHazardClassifier.FALLBACK_NAME
    assert recovered.hazard_level == "MEDIUM"
    assert recovered.is_fallback
    assert "Deterministic threshold fallback active" in recovered.reason


def test_phase3b_three_way_separation_routing_and_dashboard_clarity(tmp_path):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from core.intelligence import Member1AnomalyDetector

    anomaly_detector = Member1AnomalyDetector()
    hazard_clf = MlHazardClassifier()
    graph = _route_graph()

    # 1. Anomalous (5 C cold drop) + LOW hazard + RELIABLE -> route stays open via JUNCTION
    cold_reading = _valid_reading(
        sensor_id="S-J",
        room_id="JUNCTION",
        temperature=5.0,
        humidity=48.0,
        smoke=10.0,
        air_quality=50.0,
    )
    out_cold = build_intelligence_outputs(
        {"S-J": "JUNCTION"},
        {"S-J": cold_reading},
        anomaly_detector,
        now=datetime.fromisoformat(cold_reading["timestamp"]),
        hazard_classifier=hazard_clf,
    )
    assert out_cold[0].anomaly_status == "ANOMALOUS"
    assert out_cold[0].hazard_level == "LOW"
    assert out_cold[0].sensor_reliability.status == "RELIABLE"
    route_cold = find_hazard_aware_route(graph, "START", out_cold)
    assert route_cold.available and route_cold.selected_exit == "EXIT-A"

    # 2. Genuine HIGH hazard (smoke=65) even when Member 1 scores NORMAL -> route avoids JUNCTION
    high_smoke = _valid_reading(
        sensor_id="S-J",
        room_id="JUNCTION",
        smoke=65.0,
        air_quality=60.0,
        temperature=22.0,
        humidity=45.0,
    )
    out_high = build_intelligence_outputs(
        {"S-J": "JUNCTION"},
        {"S-J": high_smoke},
        anomaly_detector,
        now=datetime.fromisoformat(high_smoke["timestamp"]),
        hazard_classifier=hazard_clf,
    )
    assert out_high[0].anomaly_status == "NORMAL"
    assert out_high[0].hazard_level == "HIGH"
    route_high = find_hazard_aware_route(graph, "START", out_high)
    assert route_high.available and route_high.selected_exit == "EXIT-B"
    assert "JUNCTION" in route_high.blocked_locations

    # 3. Dashboard exposes active hazard classifier name and provisional/synthetic notice
    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=60,
    )
    dashboard.session_state["_smartevac_database_path"] = str(tmp_path / "phase3b.sqlite3")
    dashboard.run()
    assert not dashboard.exception
    assert any(
        MlHazardClassifier.PRIMARY_NAME in c.value for c in dashboard.caption
    )
    assert any(
        "awaiting Member 2 submission" in c.value for c in dashboard.caption
    )


def test_phase3c_end_to_end_pipeline_five_situations_and_digital_twin_consistency(tmp_path):
    from app import (
        _THEME_TOKENS,
        create_floor_plan_figure,
        effective_readings_for_intelligence,
        execute_demo_scenario,
    )
    from core.intelligence import Member1AnomalyDetector

    building = load_building_config(_building_config_path())
    base_graph = build_graph(building)
    registry = get_sensor_registry(base_graph)
    anomaly_detector = Member1AnomalyDetector()
    hazard_classifier = MlHazardClassifier()
    palette = _THEME_TOKENS["Dark"]

    def run_pipeline(db_path, readings_list=None, *, blocked_exits=(), unavailable=(), overrides=None, history_overrides=None, origin="R01"):
        if readings_list is not None:
            for item in readings_list:
                ingest_sensor_reading(db_path, item, registry, source="SIMULATION")
        latest = get_latest_sensor_readings(db_path, source="SIMULATION")
        current = effective_readings_for_intelligence(latest, unavailable, overrides)
        hist_map = {}
        h_ovr = history_overrides or {}
        for sid in registry:
            if sid in h_ovr:
                hist_map[sid] = h_ovr[sid]
            else:
                hist = get_sensor_history(
                    db_path, sid, sensor_registry=registry, limit=FROZEN_READING_REPEAT_COUNT, source="SIMULATION"
                )
                if hist and current.get(sid) is not None and hist[-1] == current[sid]:
                    hist = hist[:-1]
                hist_map[sid] = hist
        outputs = build_intelligence_outputs(
            registry,
            current,
            anomaly_detector,
            reading_history=hist_map,
            hazard_classifier=hazard_classifier,
        )
        r_graph = apply_runtime_blockages(base_graph, blocked_exits=blocked_exits)
        route = find_hazard_aware_route(r_graph, origin, outputs)
        fig = create_floor_plan_figure(building, r_graph, outputs, route, theme="Dark")
        node_trace = next(t for t in fig.data if t.mode == "markers+text")
        fig_status = {
            nid: meta[1]
            for nid, meta in zip(base_graph.nodes, node_trace.customdata)
        }
        fig_colors = {
            nid: color
            for nid, color in zip(base_graph.nodes, node_trace.marker.color)
        }
        blocked_trace = next((t for t in fig.data if t.name == "Blocked / avoided"), None)
        fig_blocked = set(blocked_trace.customdata) if blocked_trace is not None else set()
        return {o.location_id: o for o in outputs}, route, fig_status, fig_colors, fig_blocked

    # Situation A: Normal reading
    db_a = tmp_path / "sit_a.sqlite3"
    now_iso = datetime.now(timezone.utc).isoformat()
    normal_batch = generate_simulated_readings(registry, "normal", step=1, timestamp=now_iso)
    out_a, route_a, fig_st_a, fig_col_a, fig_blk_a = run_pipeline(db_a, normal_batch)
    assert all(o.anomaly_status == "NORMAL" and o.sensor_reliability.status == "RELIABLE" and o.hazard_level == "LOW" for o in out_a.values())
    assert all(fig_st_a[loc] == "LOW" and fig_col_a[loc] == palette["safe"] for loc in out_a)
    assert route_a.available and route_a.selected_exit == "EXIT-N"
    assert not fig_blk_a

    # Situation B: Unusual but non-hazardous (cold temperature=5 C at R04)
    db_b = tmp_path / "sit_b.sqlite3"
    unusual_batch = [
        {**r, "temperature": 5.0, "humidity": 48.0, "smoke": 10.0, "air_quality": 50.0}
        if r["room_id"] == "R04"
        else r
        for r in generate_simulated_readings(registry, "normal", step=2, timestamp=now_iso)
    ]
    out_b, route_b, fig_st_b, fig_col_b, fig_blk_b = run_pipeline(db_b, unusual_batch, origin="R04")
    assert out_b["R04"].anomaly_status == "ANOMALOUS"
    assert out_b["R04"].sensor_reliability.status == "RELIABLE"
    assert out_b["R04"].hazard_level == "LOW"
    assert fig_st_b["R04"] == "LOW" and fig_col_b["R04"] == palette["safe"]
    assert route_b.available and route_b.selected_exit == "EXIT-S"
    assert "R04" not in fig_blk_b

    # Situation C: Genuine environmental danger (smoke=65 at LAB01 while Member 1 scores NORMAL)
    db_c = tmp_path / "sit_c.sqlite3"
    danger_batch = [
        {**r, "smoke": 65.0, "air_quality": 60.0, "temperature": 22.0, "humidity": 45.0}
        if r["room_id"] == "LAB01"
        else r
        for r in generate_simulated_readings(registry, "normal", step=3, timestamp=now_iso)
    ]
    out_c, route_c, fig_st_c, fig_col_c, fig_blk_c = run_pipeline(db_c, danger_batch)
    assert out_c["LAB01"].anomaly_status == "NORMAL"
    assert out_c["LAB01"].sensor_reliability.status == "RELIABLE"
    assert out_c["LAB01"].hazard_level == "HIGH"
    assert fig_st_c["LAB01"] == "HIGH" and fig_col_c["LAB01"] == palette["critical"]
    assert "LAB01" in route_c.blocked_locations and "LAB01" in fig_blk_c

    # Situation D: Sensor failure (stale + missing) -> conservative exclusion & digital twin agreement
    db_d = tmp_path / "sit_d.sqlite3"
    stale_exec = execute_demo_scenario(db_d, base_graph, registry, "sensor_failure", target_location="R04", failure_mode="stale_sensor")
    out_d_stale, route_d_stale, fig_st_d1, fig_col_d1, fig_blk_d1 = run_pipeline(
        db_d, unavailable=stale_exec.unavailable_sensor_ids, overrides=stale_exec.reading_overrides
    )
    assert out_d_stale["R04"].sensor_reliability.status == "UNRELIABLE"
    assert fig_st_d1["R04"] == "UNRELIABLE" and fig_col_d1["R04"] == palette["unreliable"]
    assert "R04" in route_d_stale.blocked_locations and "R04" in fig_blk_d1

    miss_exec = execute_demo_scenario(db_d, base_graph, registry, "sensor_failure", target_location="R04", failure_mode="sensor_missing")
    out_d_miss, route_d_miss, fig_st_d2, fig_col_d2, fig_blk_d2 = run_pipeline(
        db_d, unavailable=miss_exec.unavailable_sensor_ids, overrides=miss_exec.reading_overrides
    )
    assert not out_d_miss["R04"].data_available
    assert out_d_miss["R04"].sensor_reliability.status == "UNAVAILABLE"
    assert fig_st_d2["R04"] == "UNRELIABLE" and fig_col_d2["R04"] == palette["unreliable"]
    assert "R04" in route_d_miss.blocked_locations and "R04" in fig_blk_d2

    # Situation E: Combined emergency (LAB01 HIGH + R04 frozen + EXIT-N blocked) -> alternative EXIT-S
    db_e = tmp_path / "sit_e.sqlite3"
    comb_exec = execute_demo_scenario(db_e, base_graph, registry, "combined_emergency", combined_preset="reroute_south")
    out_e, route_e, fig_st_e, fig_col_e, fig_blk_e = run_pipeline(
        db_e,
        blocked_exits=comb_exec.blocked_exits,
        unavailable=comb_exec.unavailable_sensor_ids,
        overrides=comb_exec.reading_overrides,
        history_overrides=comb_exec.history_overrides,
        origin="R01",
    )
    assert out_e["LAB01"].hazard_level == "HIGH"
    assert out_e["R04"].sensor_reliability.status == "UNRELIABLE"
    assert fig_st_e["LAB01"] == "HIGH" and fig_col_e["LAB01"] == palette["critical"]
    assert fig_st_e["R04"] == "UNRELIABLE" and fig_col_e["R04"] == palette["unreliable"]
    assert {"LAB01", "R04", "EXIT-N"}.issubset(fig_blk_e)
    assert route_e.available and route_e.selected_exit == "EXIT-S"


def test_phase3c_all_six_scenarios_and_inspector_consistency_in_dashboard(tmp_path):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "phase3c-ui.sqlite3"
    dashboard = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"),
        default_timeout=60,
    )
    dashboard.session_state["_smartevac_database_path"] = str(db_path)
    dashboard.run()
    assert not dashboard.exception

    # Scenario 1: Normal
    next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value("normal_operation").run()
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    assert not dashboard.exception
    assert any("EXIT-N" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))

    # Scenario 2: Smoke hazard (R01)
    next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value("smoke_hazard").run()
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    assert not dashboard.exception
    assert any("Smoke Hazard" in w.value for w in dashboard.warning)

    # Scenario 5: Sensor failure (sensor_missing on R04) -> Location Inspector must NOT show stale reading as current
    next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value("sensor_failure").run()
    next(w for w in dashboard.selectbox if w.key == "demo_failure_mode").set_value("sensor_missing").run()
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    assert not dashboard.exception
    assert any(
        "Current reading unavailable" in m.value
        for m in dashboard.markdown
    )

    # Restore normal
    next(w for w in dashboard.button if w.key == "demo_restore_normal").click().run()
    assert not dashboard.exception
    assert any("EXIT-N" in item.value and ("CONDITIONAL ROUTE" in item.value or "ROUTE AVAILABLE" in item.value) for item in (*dashboard.warning, *dashboard.success))
