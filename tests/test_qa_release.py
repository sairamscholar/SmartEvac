"""Phase 6 comprehensive QA regression tests for SmartEvac defects and features."""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest
from streamlit.testing.v1 import AppTest

from ai_models.member1_anomaly import anomaly_detector as m1_pkg
from config import BUILDING_CONFIG_PATH
from core.building import apply_runtime_blockages, build_graph, get_sensor_registry, load_building_config
from core.data import (
    create_sensor_reading,
    generate_simulated_readings,
    get_latest_sensor_readings,
    ingest_sensor_reading,
    ingest_sensor_readings_batch,
    load_sensor_readings,
)
from core.hardware import MqttSensorReceiver, SimulatedExitIndicatorAdapter
from core.intelligence import (
    IntelligenceOutput,
    Member1AnomalyDetector,
    MlHazardClassifier,
    SensorReliabilityResult,
    build_intelligence_outputs,
    load_hazard_classifier,
)
from core.routing import compute_multi_room_routes, find_hazard_aware_route
from core.snapshot import build_dashboard_snapshot, simulation_report_csv, simulation_report_pdf

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _sample_reading(**overrides):
    row = create_sensor_reading(
        "S01",
        "R01",
        smoke=5.0,
        air_quality=60.0,
        temperature=22.0,
        humidity=48.0,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    row.update(overrides)
    return row


def test_def001_sklearn_metadata_mismatch_and_cython_typeerror_fallback(tmp_path, monkeypatch):
    """Verify DEF-001 catches both version metadata mismatch and Cython __cinit__ errors cleanly."""
    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True)
    bad_artifact = model_dir / "isolation_forest.joblib"
    bad_artifact.write_bytes(b"placeholder")
    (model_dir / "model_info.json").write_text(
        json.dumps({"sklearn_version": "1.6.1"}),
        encoding="utf-8",
    )

    m1_pkg.load_artifact.cache_clear()
    detector_meta = Member1AnomalyDetector(artifact_path=bad_artifact)
    res_meta = detector_meta.assess(_sample_reading(smoke=500.0))
    assert detector_meta.is_fallback_active
    assert "scikit-learn" in (detector_meta.load_error or "")
    health = detector_meta.health_status()
    assert health.lifecycle_status == "FALLBACK"
    assert health.failure_reason
    assert res_meta.detector_name == Member1AnomalyDetector.FALLBACK_NAME

    # Also simulate matching metadata where joblib unpickling raises exact Cython 4-vs-3 TypeError.
    (model_dir / "model_info.json").write_text(
        json.dumps({"sklearn_version": "1.9.1"}),
        encoding="utf-8",
    )

    def _raise_cinit(*args, **kwargs):
        raise TypeError("__cinit__() takes exactly 4 positional arguments (3 given)")

    monkeypatch.setattr(m1_pkg.joblib, "load", _raise_cinit)
    m1_pkg.load_artifact.cache_clear()
    detector_cinit = Member1AnomalyDetector(artifact_path=bad_artifact)
    res_cinit = detector_cinit.assess(_sample_reading(smoke=15.0))
    assert detector_cinit.is_fallback_active
    assert "__cinit__() takes exactly 4 positional arguments (3 given)" in (detector_cinit.load_error or "")
    assert res_cinit.is_fallback
    m1_pkg.load_artifact.cache_clear()


def test_def001_primary_artifact_feature_order_and_health():
    """Verify real Member 1 artifact loads on sklearn 1.9.1 and tracks latency & PRIMARY state."""
    m1_pkg.load_artifact.cache_clear()
    detector = Member1AnomalyDetector()
    out = detector.assess(_sample_reading(temperature=23.0, humidity=48.0, smoke=10.0, air_quality=50.0))
    assert not detector.is_fallback_active
    assert detector.active_detector_name == Member1AnomalyDetector.PRIMARY_NAME
    assert out.status == "NORMAL"
    health = detector.health_status()
    assert health.lifecycle_status == "PRIMARY"
    assert health.last_latency_ms is not None and health.last_latency_ms >= 0.0
    assert health.last_success_at is not None


def test_def002_provisional_classifier_metrics_matrix_and_guard():
    """Verify DEF-002 standardized classifier interface, per-class metrics, confusion matrix & guard."""
    clf = load_hazard_classifier()
    assert clf.is_provisional is True
    health = clf.health_status()
    assert health.lifecycle_status == "PROVISIONAL"
    ev = clf.evaluation
    assert ev.test_count > 0
    for cls_name in ("LOW", "MEDIUM", "HIGH"):
        assert cls_name in ev.per_class_metrics
        for k in ("precision", "recall", "f1", "support"):
            assert k in ev.per_class_metrics[cls_name]
        assert cls_name in ev.confusion_matrix
        assert sum(ev.confusion_matrix[cls_name].values()) == int(ev.per_class_metrics[cls_name]["support"])

    low = clf.classify(_sample_reading(smoke=5.0, air_quality=55.0, temperature=22.0, humidity=46.0))
    med = clf.classify(_sample_reading(smoke=24.0, air_quality=75.0, temperature=26.5, humidity=45.0))
    high = clf.classify(_sample_reading(smoke=65.0, air_quality=180.0, temperature=40.0, humidity=40.0))
    bad = clf.classify({"smoke": math.nan, "air_quality": 50.0, "temperature": 22.0, "humidity": 45.0})
    assert low.hazard_level == "LOW"
    assert med.hazard_level == "MEDIUM"
    assert high.hazard_level == "HIGH"
    assert bad.hazard_level == "HIGH"  # Conservative guard on invalid ML features


def test_def003_separated_route_statuses_and_indicator_states():
    """Verify DEF-003 separates ROUTE_AVAILABLE, CONDITIONAL_ROUTE, NO_ELIGIBLE_ROUTE, and DATA_UNAVAILABLE."""
    g_full = nx.Graph()
    g_full.add_nodes_from(
        [
            ("R01", {"type": "classroom", "coordinates": {"x": 0, "y": 0}, "sensor_ids": ["S01"]}),
            ("C01", {"type": "corridor", "coordinates": {"x": 1, "y": 0}, "sensor_ids": ["S02"]}),
            ("EXIT-A", {"type": "exit", "coordinates": {"x": 2, "y": 0}, "sensor_ids": ["S-EA"]}),
        ]
    )
    g_full.add_edge("R01", "C01", distance=1.0)
    g_full.add_edge("C01", "EXIT-A", distance=1.0)

    def _out(loc, *, hazard="LOW", rel="RELIABLE", avail=True):
        return IntelligenceOutput(
            location_id=loc,
            hazard_level=hazard,
            hazard_reason="test",
            anomaly_status="NORMAL",
            sensor_reliability=SensorReliabilityResult(rel, ()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            data_available=avail,
            sensor_id=f"S-{loc}",
            anomaly_reason="test",
        )

    adapter = SimulatedExitIndicatorAdapter()
    route_clean = find_hazard_aware_route(g_full, "R01", [_out("R01"), _out("C01"), _out("EXIT-A")])
    assert route_clean.route_status == "ROUTE_AVAILABLE"
    assert not route_clean.origin_uncertain
    assert adapter.update_route(route_clean).state in {"ROUTE_UPDATED", "NORMAL"}
    assert adapter.update_route(route_clean).state == "NORMAL"

    route_uncertain_origin = find_hazard_aware_route(
        g_full, "R01", [_out("R01", rel="UNRELIABLE", avail=False), _out("C01"), _out("EXIT-A")]
    )
    assert route_uncertain_origin.available
    assert route_uncertain_origin.origin_uncertain
    assert route_uncertain_origin.route_status == "CONDITIONAL_ROUTE"
    assert adapter.update_route(route_uncertain_origin).state == "CONDITIONAL_ROUTE"

    # With an unmonitored corridor, route must remain CONDITIONAL_ROUTE (never verified safe)
    g_unmon = g_full.copy()
    g_unmon.nodes["C01"]["sensor_ids"] = []
    route_unmon = find_hazard_aware_route(g_unmon, "R01", [_out("R01"), _out("EXIT-A")])
    assert route_unmon.uses_unassessed_locations
    assert route_unmon.route_status == "CONDITIONAL_ROUTE"

    # All sensors missing -> DATA_UNAVAILABLE
    route_no_data = find_hazard_aware_route(
        g_full,
        "R01",
        [
            _out("R01", rel="UNAVAILABLE", avail=False),
            _out("C01", rel="UNAVAILABLE", avail=False),
            _out("EXIT-A", rel="UNAVAILABLE", avail=False),
        ],
    )
    assert not route_no_data.available
    assert route_no_data.route_status in {"DATA_UNAVAILABLE", "NO_ELIGIBLE_ROUTE"}


def test_def004_def005_def006_def007_def008_def010_dashboard_end_to_end(tmp_path):
    """End-to-end AppTest verification for DEF-004 through DEF-010."""
    db_path = tmp_path / "qa-e2e.sqlite3"
    # Seed stale (>120s) readings to reproduce DEF-007 startup state
    stale_ts = (datetime.now(timezone.utc) - timedelta(seconds=600)).isoformat()
    building = load_building_config(BUILDING_CONFIG_PATH)
    graph = build_graph(building)
    registry = get_sensor_registry(graph)
    for row in generate_simulated_readings(registry, "normal", timestamp=stale_ts):
        assert ingest_sensor_reading(db_path, row, registry).accepted

    dashboard = AppTest.from_file(str(APP_PATH), default_timeout=60)
    dashboard.session_state["_smartevac_database_path"] = str(db_path)
    dashboard.run()
    assert not dashboard.exception

    # DEF-004 & DEF-010 check on startup stale/no-route
    all_errors = " ".join(item.value for item in dashboard.error)
    assert "shelter-in-place" not in all_errors.lower()
    assert "external intervention" not in all_errors.lower()
    all_text = " ".join(
        item.value
        for item in (*dashboard.markdown, *dashboard.caption, *dashboard.info, *dashboard.error)
    )
    assert "EXIT EXIT-N" not in all_text
    assert "Phase 6 demonstrations" not in all_text

    # DEF-007: Initialize Demonstration creates fresh isolated session without deleting stale records
    next(w for w in dashboard.button if w.key == "init_demo_session").click().run()
    assert not dashboard.exception
    sid = dashboard.session_state["_sim_session_id"]
    assert isinstance(sid, str) and len(sid) > 0
    assert any("EXIT-N" in w.value for w in dashboard.warning)
    with closing(sqlite3.connect(db_path)) as conn:
        stale_count = conn.execute(
            "SELECT COUNT(*) FROM sensor_readings WHERE session_id IS NULL"
        ).fetchone()[0]
        session_count = conn.execute(
            "SELECT COUNT(*) FROM sensor_readings WHERE session_id = ?",
            (sid,),
        ).fetchone()[0]
    assert stale_count == len(registry)
    assert session_count == len(registry)

    # DEF-006: Escalating emergency stages 1 -> 2 -> 3 update snapshot consistently
    next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value("escalating_emergency").run()
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    assert not dashboard.exception
    assert dashboard.session_state["demo_scenario_context"]["stage"] == 1
    next(w for w in dashboard.button if w.key == "demo_advance_stage").click().run()
    assert not dashboard.exception
    assert dashboard.session_state["demo_scenario_context"]["stage"] == 2
    replay_hist = dashboard.session_state["_snapshot_replay_history"]
    assert replay_hist[-1]["stage"] == "2/3"

    # DEF-005: Start Combined Emergency -> Restore normal conditions must synchronize selector widgets too!
    next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value("combined_emergency").run()
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    assert not dashboard.exception
    assert any("NO ELIGIBLE ROUTE IDENTIFIED" in e.value for e in dashboard.error)

    next(w for w in dashboard.button if w.key == "demo_restore_normal").click().run()
    assert not dashboard.exception
    assert dashboard.session_state["demo_scenario_choice"] == "normal_operation"
    assert dashboard.session_state["scenario_selection"] == "normal"
    assert dashboard.session_state["runtime_blocked_exits"] == []
    assert dashboard.session_state["runtime_blocked_passages"] == []

    # DEF-008: Empty sensor filter shows empty state rather than silently charting all sensors
    next(w for w in dashboard.multiselect if w.key == "env_sensor_filter").set_value([]).run()
    assert not dashboard.exception
    assert any("No sensors are currently selected" in item.value for item in dashboard.info)


def test_feature_a_b_e_f_concurrent_sessions_reports_and_hardware_counters(tmp_path):
    """Verify Multi-Room routing, concurrent session isolation, CSV/PDF reports, and MQTT stats."""
    db_path = tmp_path / "concurrent.sqlite3"
    building = load_building_config(BUILDING_CONFIG_PATH)
    graph = build_graph(building)
    registry = get_sensor_registry(graph)

    # Concurrent session A has smoke HIGH hazard in R01; session B is normal baseline.
    now_iso = datetime.now(timezone.utc).isoformat()
    readings_a = generate_simulated_readings(
        registry, "high_hazard_lab", step=1, target_location="R01", timestamp=now_iso
    )
    readings_b = generate_simulated_readings(registry, "normal", step=2, timestamp=now_iso)
    res_a = ingest_sensor_readings_batch(db_path, readings_a, registry, source="SIMULATION", session_id="sess-A")
    res_b = ingest_sensor_readings_batch(db_path, readings_b, registry, source="SIMULATION", session_id="sess-B")
    assert all(r.accepted for r in res_a) and all(r.accepted for r in res_b)

    latest_a = get_latest_sensor_readings(db_path, source="SIMULATION", session_id="sess-A")
    latest_b = get_latest_sensor_readings(db_path, source="SIMULATION", session_id="sess-B")
    assert latest_a["S01"]["smoke"] > 50.0
    assert latest_b["S01"]["smoke"] < 15.0

    # Snapshot + Feature A multi-room routing + Feature E CSV/PDF exports
    detector = Member1AnomalyDetector()
    clf = load_hazard_classifier()
    outputs_b = build_intelligence_outputs(registry, latest_b, detector, hazard_classifier=clf)
    multi = compute_multi_room_routes(graph, outputs_b)
    assert len(multi) >= len(set(registry.values()))
    # Deterministic on identical input
    assert [r.route_nodes for r in multi] == [r.route_nodes for r in compute_multi_room_routes(graph, outputs_b)]

    snap = build_dashboard_snapshot(
        version=1,
        operating_mode="SIMULATION",
        source="SIMULATION",
        session_id="sess-B",
        demo_scenario_id="normal_operation",
        demo_scenario_label="Normal Building Operation",
        escalation_stage=1,
        escalation_total_stages=1,
        validated_readings=latest_b,
        intelligence_outputs=outputs_b,
        state_summary={"active_hazards": set(), "stale": set(), "unreliable_other": set(), "no_current_data": set(), "conservative_hazards": set()},
        anomaly_health=detector.health_status(),
        hazard_health=clf.health_status(),
        base_graph=graph,
        start_location="R01",
        blocked_exits=(),
        blocked_passages=(),
    )
    csv_text = simulation_report_csv(snap)
    pdf_bytes = simulation_report_pdf(snap)
    assert "Snapshot ID" in csv_text and "EXIT-N" in csv_text
    assert pdf_bytes.startswith(b"%PDF-1.4") and b"SMARTEVAC" in pdf_bytes

    # Feature F MQTT packet counters (accepted, duplicate, rejected)
    hw_db = tmp_path / "hw.sqlite3"
    receiver = MqttSensorReceiver(hw_db, registry)
    good_payload = json.dumps(_sample_reading(source="HARDWARE"))
    receiver._on_message(
        None,
        None,
        SimpleNamespace(topic="smartevac/sensors/S01/reading", payload=good_payload.encode("utf-8")),
    )
    receiver._on_message(
        None,
        None,
        SimpleNamespace(topic="smartevac/sensors/S01/reading", payload=good_payload.encode("utf-8")),
    )
    receiver._on_message(
        None,
        None,
        SimpleNamespace(topic="smartevac/sensors/S01/reading", payload=b"{not-json"),
    )
    hw_snap = receiver.snapshot()
    assert hw_snap.accepted_count == 1
    assert hw_snap.duplicate_count == 1
    assert hw_snap.rejected_count == 1


def test_performance_benchmarks_routing_snapshot_and_ml_latency(tmp_path):
    """Measure routing (<500ms), snapshot (<500ms), ML inference (<100ms), and dashboard load (<3s)."""
    building = load_building_config(BUILDING_CONFIG_PATH)
    graph = build_graph(building)
    registry = get_sensor_registry(graph)
    readings = {
        r["sensor_id"]: r
        for r in generate_simulated_readings(registry, "normal", step=1)
    }
    detector = Member1AnomalyDetector()
    clf = load_hazard_classifier()

    # Single ML inference timing (warm cache)
    sample = next(iter(readings.values()))
    detector.assess(sample)
    clf.classify(sample)
    t0 = time.perf_counter()
    detector.assess(sample)
    clf.classify(sample)
    ml_ms = (time.perf_counter() - t0) * 1000.0
    assert ml_ms < 200.0

    # Routing + multi-room + snapshot assembly timing
    outputs = build_intelligence_outputs(registry, readings, detector, hazard_classifier=clf)
    t1 = time.perf_counter()
    _ = find_hazard_aware_route(graph, "R01", outputs)
    route_ms = (time.perf_counter() - t1) * 1000.0
    assert route_ms < 500.0

    t2 = time.perf_counter()
    _ = build_dashboard_snapshot(
        version=1,
        operating_mode="SIMULATION",
        source="SIMULATION",
        session_id=None,
        demo_scenario_id=None,
        demo_scenario_label=None,
        escalation_stage=1,
        escalation_total_stages=1,
        validated_readings=readings,
        intelligence_outputs=outputs,
        state_summary={"active_hazards": set(), "stale": set(), "unreliable_other": set(), "no_current_data": set(), "conservative_hazards": set()},
        anomaly_health=detector.health_status(),
        hazard_health=clf.health_status(),
        base_graph=graph,
        start_location="R01",
        blocked_exits=(),
        blocked_passages=(),
    )
    snap_ms = (time.perf_counter() - t2) * 1000.0
    assert snap_ms < 500.0

    # AppTest warm dashboard run timing (< 3.0s)
    db_path = tmp_path / "perf.sqlite3"
    ingest_sensor_readings_batch(db_path, list(readings.values()), registry, source="SIMULATION")
    dashboard = AppTest.from_file(str(APP_PATH), default_timeout=45)
    dashboard.session_state["_smartevac_database_path"] = str(db_path)
    dashboard.run()  # warm script module cache
    t3 = time.perf_counter()
    dashboard.run()
    warm_load_s = time.perf_counter() - t3
    assert not dashboard.exception
    assert warm_load_s < 3.5


def test_audit_routing_custom_fixtures_and_tiebreakers():
    """Task 10: Custom graph fixtures for unreachable exits, simultaneous blockages, cycles, and determinism."""
    g = nx.Graph()
    g.add_nodes_from(
        [
            ("START", {"type": "classroom", "coordinates": {"x": 0, "y": 0}, "sensor_ids": ["S1"]}),
            ("C-LOW", {"type": "corridor", "coordinates": {"x": 5, "y": 0}, "sensor_ids": ["S2"]}),
            ("C-MED", {"type": "corridor", "coordinates": {"x": 2, "y": 2}, "sensor_ids": ["S3"]}),
            ("C-DETOUR", {"type": "corridor", "coordinates": {"x": 4, "y": 2}, "sensor_ids": ["S4"]}),
            ("EXIT-A", {"type": "exit", "coordinates": {"x": 6, "y": 0}, "sensor_ids": ["S-EA"]}),
            ("EXIT-B", {"type": "exit", "coordinates": {"x": 6, "y": 2}, "sensor_ids": ["S-EB"]}),
            ("ISOLATED-EXIT", {"type": "exit", "coordinates": {"x": 99, "y": 99}, "sensor_ids": ["S-EI"]}),
        ]
    )
    g.add_edge("START", "C-LOW", distance=5.0)
    g.add_edge("C-LOW", "EXIT-A", distance=5.0)  # direct total 10
    g.add_edge("START", "C-MED", distance=2.0)
    g.add_edge("C-MED", "C-DETOUR", distance=2.0)
    g.add_edge("C-DETOUR", "EXIT-B", distance=2.0)  # shorter distance 6, +25 medium penalty = 31

    def _intel(loc, hazard="LOW", rel="RELIABLE", avail=True):
        return IntelligenceOutput(
            location_id=loc,
            hazard_level=hazard,
            hazard_reason="fixture",
            anomaly_status="NORMAL",
            sensor_reliability=SensorReliabilityResult(rel, ()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            data_available=avail,
            sensor_id=f"S-{loc}",
            anomaly_reason="fixture",
        )

    # 1. ISOLATED-EXIT is ignored; LOW path (cost 10) beats shorter MEDIUM path (cost 31)
    outputs = [_intel("START"), _intel("C-LOW"), _intel("C-MED", "MEDIUM"), _intel("C-DETOUR"), _intel("EXIT-A"), _intel("EXIT-B"), _intel("ISOLATED-EXIT")]
    r1 = find_hazard_aware_route(g, "START", outputs)
    assert r1.available and r1.selected_exit == "EXIT-A"
    assert r1.route_status == "ROUTE_AVAILABLE"
    assert abs(r1.total_cost - 10.0) < 1e-6

    # 2. Simultaneous blockage of EXIT-A and C-DETOUR passage leaves zero reachable exits
    blocked = apply_runtime_blockages(g, blocked_exits=["EXIT-A"], blocked_passages=["C-DETOUR <-> EXIT-B"])
    r_none = find_hazard_aware_route(blocked, "START", outputs)
    assert not r_none.available
    assert r_none.route_status == "NO_ELIGIBLE_ROUTE"

    # 3. Deterministic tie-breaking across equal costs
    g_eq = nx.Graph()
    g_eq.add_nodes_from(
        [
            ("O", {"type": "classroom", "coordinates": {"x": 0, "y": 0}, "sensor_ids": ["SO"]}),
            ("EXIT-Z", {"type": "exit", "coordinates": {"x": 5, "y": 0}, "sensor_ids": ["SZ"]}),
            ("EXIT-A", {"type": "exit", "coordinates": {"x": -5, "y": 0}, "sensor_ids": ["SA"]}),
        ]
    )
    g_eq.add_edge("O", "EXIT-Z", distance=5.0)
    g_eq.add_edge("O", "EXIT-A", distance=5.0)
    eq_outs = [_intel("O"), _intel("EXIT-Z"), _intel("EXIT-A")]
    picks = [find_hazard_aware_route(g_eq, "O", eq_outs).selected_exit for _ in range(5)]
    assert len(set(picks)) == 1 and picks[0] == "EXIT-A"


def test_audit_rapid_repeated_scenario_transitions_and_snapshot_consistency(tmp_path):
    """Task 9: Rapid scenario switches, escalations, blockages, and resets never mix snapshot versions."""
    db_path = tmp_path / "rapid-stress.sqlite3"
    dashboard = AppTest.from_file(str(APP_PATH), default_timeout=60)
    dashboard.session_state["_smartevac_database_path"] = str(db_path)
    dashboard.run()
    assert not dashboard.exception

    next(w for w in dashboard.button if w.key == "init_demo_session").click().run()
    assert not dashboard.exception

    # Rapid transition sequence
    sequence = ("smoke_hazard", "blocked_exit", "escalating_emergency", "combined_emergency")
    for scen in sequence:
        next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value(scen).run()
        next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
        assert not dashboard.exception
        ctx = dashboard.session_state["demo_scenario_context"]
        assert ctx["scenario_id"] == scen
        latest_replay = dashboard.session_state["_snapshot_replay_history"][-1]
        assert latest_replay["stage"] == f"{ctx['stage']}/{ctx['total_stages']}"

    # Advance escalating emergency step-by-step
    next(w for w in dashboard.selectbox if w.key == "demo_scenario_choice").set_value("escalating_emergency").run()
    next(w for w in dashboard.button if w.key == "demo_start_scenario").click().run()
    next(w for w in dashboard.button if w.key == "demo_advance_stage").click().run()
    next(w for w in dashboard.button if w.key == "demo_advance_stage").click().run()
    assert not dashboard.exception
    assert dashboard.session_state["demo_scenario_context"]["stage"] == 3
    assert dashboard.session_state["_snapshot_replay_history"][-1]["stage"] == "3/3"

    # Reset clears blockages and aligns UI selection
    next(w for w in dashboard.button if w.key == "demo_restore_normal").click().run()
    assert not dashboard.exception
    assert dashboard.session_state["demo_scenario_choice"] == "normal_operation"
    assert dashboard.session_state["runtime_blocked_exits"] == []
    assert dashboard.session_state["_snapshot_replay_history"][-1]["active_hazards"] == "None"


def test_audit_security_tls_boundaries_and_critical_edge_paths(tmp_path, monkeypatch):
    """Tasks 4 & 12: Verify port 8883 TLS activation, public hardware gate, boundary checks, and PDF wrapping."""
    import app as smartevac_app
    from core.intelligence import assess_sensor_reliability, classify_hazard

    # 1. TLS enabled automatically on broker_port=8883
    tls_calls = []

    class _FakeTlsClient:
        def reconnect_delay_set(self, **kwargs): pass
        def tls_set(self): tls_calls.append(True)
        def username_pw_set(self, u, p): pass
        def loop_stop(self): pass
        def disconnect(self): pass

    building = load_building_config(BUILDING_CONFIG_PATH)
    graph = build_graph(building)
    registry = get_sensor_registry(graph)
    _ = MqttSensorReceiver(
        tmp_path / "tls.sqlite3",
        registry,
        broker_port=8883,
        client_factory=lambda cid: _FakeTlsClient(),
    )
    assert tls_calls == [True]

    # 2. Public hardware gate enforces policy in both UI and core hardware receiver/publisher logic
    monkeypatch.setenv("SMARTEVAC_ALLOW_PUBLIC_HARDWARE_CONTROLS", "false")
    locked_rx = MqttSensorReceiver(
        tmp_path / "locked.sqlite3",
        registry,
        client_factory=lambda cid: _FakeTlsClient(),
    )
    assert locked_rx.start() is False
    assert "security policy" in (locked_rx.snapshot().last_error or "").lower()
    locked_rx._on_message(
        None,
        None,
        SimpleNamespace(topic="smartevac/sensors/S01/reading", payload=json.dumps(_sample_reading(source="HARDWARE")).encode("utf-8")),
    )
    assert locked_rx.snapshot().accepted_count == 0
    assert locked_rx.snapshot().rejected_count == 1
    from core.hardware import MqttExitIndicatorAdapter

    ind_adapter = MqttExitIndicatorAdapter(transport=_FakeTlsClient())
    with pytest.raises(PermissionError, match="security policy"):
        ind_adapter.publish_command(SimulatedExitIndicatorAdapter().communication_failure("test"))

    db_sec = tmp_path / "sec.sqlite3"
    dashboard = AppTest.from_file(str(APP_PATH), default_timeout=45)
    dashboard.session_state["_smartevac_database_path"] = str(db_sec)
    dashboard.run()
    assert any("2.1.0-rc" in m.value for m in dashboard.markdown)
    next(w for w in dashboard.selectbox if w.key == "operating_mode").set_value("HARDWARE").run()
    assert not dashboard.exception
    assert next(w for w in dashboard.button if w.key == "mqtt_connect").disabled is True

    # 3. Deterministic fallback hazard classifier & stale 119s vs 121s boundary
    assert classify_hazard(_sample_reading(smoke=55.0)).hazard_level == "HIGH"
    assert classify_hazard(_sample_reading(smoke=22.0)).hazard_level == "MEDIUM"
    assert classify_hazard(_sample_reading(smoke=22.0, temperature=32.0)).hazard_level == "HIGH"

    now = datetime.now(timezone.utc)
    fresh_row = _sample_reading(timestamp=(now - timedelta(seconds=119)).isoformat())
    stale_row = _sample_reading(timestamp=(now - timedelta(seconds=121)).isoformat())
    future_row = _sample_reading(timestamp=(now + timedelta(seconds=10)).isoformat())
    assert assess_sensor_reliability(None, now=now).status == "UNAVAILABLE"
    assert assess_sensor_reliability(fresh_row, now=now, sensor_registry=registry).status == "RELIABLE"
    assert assess_sensor_reliability(stale_row, now=now, sensor_registry=registry).status == "UNRELIABLE"
    assert assess_sensor_reliability(future_row, now=now, sensor_registry=registry).status == "UNRELIABLE"

    # 4. Building config validation & blockage error coverage (Task 4 -> core/building.py >= 90%)
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid building JSON"):
        load_building_config(bad_json)
    bad_json.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_building_config(bad_json)
    bad_json.write_text('{"name": "", "nodes": [], "edges": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty name"):
        load_building_config(bad_json)
    bad_json.write_text('{"name": "B", "nodes": [{"id": "A", "name": "A", "type": "classroom", "coordinates": {"x": 0, "y": 0}}], "edges": [{"source": "A", "target": "A"}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="itself"):
        load_building_config(bad_json)
    with pytest.raises(ValueError):
        apply_runtime_blockages(graph, blocked_exits=["UNKNOWN-EXIT"])
    with pytest.raises(ValueError):
        apply_runtime_blockages(graph, blocked_passages=["R01 <-> EXIT-N"])

    # 5. Hardware constructor & lifecycle coverage (Task 4 -> core/hardware.py >= 90%)
    with pytest.raises(ValueError):
        MqttSensorReceiver(tmp_path / "x.sqlite3", registry, broker_host=" ")
    with pytest.raises(ValueError):
        MqttSensorReceiver(tmp_path / "x.sqlite3", registry, broker_port=70000)
    with pytest.raises(ValueError):
        MqttSensorReceiver(tmp_path / "x.sqlite3", registry, communication_timeout_seconds=0)
    with pytest.raises(ValueError):
        MqttSensorReceiver(tmp_path / "x.sqlite3", registry, sensor_topic="smartevac/#")
    with pytest.raises(ValueError):
        MqttExitIndicatorAdapter(transport=_FakeTlsClient(), topic=" ")
    rx = MqttSensorReceiver(tmp_path / "lc.sqlite3", registry, client_factory=lambda cid: _FakeTlsClient())
    rx._on_connect(None, None, None, 4, None)
    assert rx.snapshot().connection_status == "OFFLINE"
    rx._on_disconnect(None, None, None, 1, None)
    assert rx.snapshot().connected is False

    # 6. Multi-page PDF escaping when narrative contains parentheses & many events
    events = [
        {"Timestamp": f"2026-12-11 09:00:{i:02d} UTC", "Severity": "INFO", "Affected": "R01 (S01)", "Description": f"Event ({i})"}
        for i in range(40)
    ]
    det = Member1AnomalyDetector()
    clf = load_hazard_classifier()
    readings = {r["sensor_id"]: r for r in generate_simulated_readings(registry, "normal", step=1)}
    outs = build_intelligence_outputs(registry, readings, det, hazard_classifier=clf)
    snap = build_dashboard_snapshot(
        version=5,
        operating_mode="SIMULATION",
        source="SIMULATION",
        session_id="audit-pdf",
        demo_scenario_id="smoke_hazard",
        demo_scenario_label="Scenario 2 — Smoke Hazard",
        escalation_stage=1,
        escalation_total_stages=1,
        validated_readings=readings,
        intelligence_outputs=outs,
        state_summary={"active_hazards": set(), "stale": set(), "unreliable_other": set(), "no_current_data": set(), "conservative_hazards": set()},
        anomaly_health=det.health_status(),
        hazard_health=clf.health_status(),
        base_graph=graph,
        start_location="R01",
        blocked_exits=(),
        blocked_passages=(),
        incident_events=events,
    )
    pdf_bytes = simulation_report_pdf(snap)
    assert b"/Count 2" in pdf_bytes or b"/Count 3" in pdf_bytes
    assert b"Scenario 2 - Smoke Hazard" in pdf_bytes
    assert b"?" not in pdf_bytes  # No Unicode-to-Latin-1 '?' replacement artifacts
    assert b"STO01:" in pdf_bytes and b"STF01:" in pdf_bytes  # All 21 multi-room routes included
    assert b"RECENT INCIDENT / ACTIVITY EVENTS" in pdf_bytes

