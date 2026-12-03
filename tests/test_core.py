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
    build_graph,
    find_disconnected_components,
    get_emergency_exits,
    get_room_locations,
    get_sensor_registry,
    get_sensor_locations,
    load_building_config,
)
from core.intelligence import (
    AnomalyResult,
    IntelligenceOutput,
    IsolationForestAnomalyDetector,
    SensorReliabilityResult,
    assess_sensor_reliability,
    build_intelligence_outputs,
    classify_hazard,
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
    assert len(dashboard.get("plotly_chart")) == 1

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
    medium = classify_hazard(_valid_reading(smoke=HAZARD_THRESHOLDS["smoke_medium"]))
    high = classify_hazard(_valid_reading(smoke=HAZARD_THRESHOLDS["smoke_high"]))

    assert low.hazard_level == "LOW"
    assert "below" in low.reason
    assert medium.hazard_level == "MEDIUM"
    assert "smoke" in medium.reason
    assert high.hazard_level == "HIGH"
    assert "High demonstration threshold" in high.reason


def test_combined_medium_readings_classify_as_high():
    reading = _valid_reading(
        smoke=HAZARD_THRESHOLDS["smoke_medium"],
        temperature=HAZARD_THRESHOLDS["temperature_medium"],
    )

    result = classify_hazard(reading)

    assert result.hazard_level == "HIGH"
    assert "Combined elevated readings" in result.reason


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
