"""Streamlit dashboard for the SmartEvac simulation prototype."""

import html
import math
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from textwrap import dedent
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
    HAZARD_THRESHOLDS,
)
from core.building import (
    ROOM_TYPES,
    apply_runtime_blockages,
    build_graph,
    get_emergency_exits,
    get_passages,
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
    load_sensor_readings,
)
from core.intelligence import (
    IntelligenceOutput,
    Member1AnomalyDetector,
    MlHazardClassifier,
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
    "smoke_increasing",
    "temperature_increasing",
    "combined_increasing",
    "sensor_missing",
    "sensor_invalid",
    "stale_sensor",
    "frozen_sensor",
    "no_safe_route",
)

_SCENARIO_TARGET_TYPES = {
    "smoke_classroom": "classroom",
    "high_hazard_lab": "laboratory",
    "high_hazard_corridor": "corridor",
    "sensor_missing": "classroom",
    "sensor_invalid": "classroom",
    "stale_sensor": "classroom",
    "frozen_sensor": "classroom",
    "no_safe_route": "corridor",
}

_PROGRESSIVE_SCENARIOS: set[SimulationScenario] = {
    "smoke_increasing",
    "temperature_increasing",
    "combined_increasing",
}

_AUTO_TARGET_OPTION = "__AUTO__"

DemoScenarioId = Literal[
    "normal_operation",
    "smoke_hazard",
    "escalating_emergency",
    "blocked_exit",
    "sensor_failure",
    "combined_emergency",
]

DEMO_SCENARIO_ORDER: tuple[DemoScenarioId, ...] = (
    "normal_operation",
    "smoke_hazard",
    "escalating_emergency",
    "blocked_exit",
    "sensor_failure",
    "combined_emergency",
)

DEMO_SCENARIO_LABELS: dict[DemoScenarioId, str] = {
    "normal_operation": "Scenario 1 — Normal Building Operation",
    "smoke_hazard": "Scenario 2 — Smoke Hazard",
    "escalating_emergency": "Scenario 3 — Escalating Emergency",
    "blocked_exit": "Scenario 4 — Blocked Emergency Exit",
    "sensor_failure": "Scenario 5 — Sensor Failure",
    "combined_emergency": "Scenario 6 — Combined Emergency",
}

DEMO_SCENARIO_DESCRIPTIONS: dict[DemoScenarioId, str] = {
    "normal_operation": (
        "All monitored sensors report baseline simulated readings within normal "
        "limits, with no active hazards or runtime blockages."
    ),
    "smoke_hazard": (
        "Introduces elevated smoke in a selected monitored location while other "
        "sensors remain normal, updating the digital twin, trends, and route."
    ),
    "escalating_emergency": (
        "Begins with a moderate environmental elevation and steps through three "
        "controlled severity stages (Moderate → Worsening → Critical HIGH) to "
        "demonstrate dynamic alerts and evacuation updates."
    ),
    "blocked_exit": (
        "Applies a runtime blockage to a primary emergency exit or passage under "
        "normal telemetry, forcing route recalculation to an alternative exit."
    ),
    "sensor_failure": (
        "Simulates a frozen, stale, missing, or invalid sensor input so reliability "
        "warnings trigger and untrusted locations are excluded conservatively."
    ),
    "combined_emergency": (
        "Combines an active HIGH environmental hazard, sensor degradation, and a "
        "runtime exit blockage to test multi-fault routing and NO SAFE ROUTE alerting."
    ),
}

_ESCALATION_STAGE_STEPS: tuple[int, ...] = (1, 3, 6)
_ESCALATION_STAGE_NAMES: tuple[str, ...] = (
    "Stage 1 of 3 — Moderate early elevation",
    "Stage 2 of 3 — Worsening smoke & temperature",
    "Stage 3 of 3 — Critical HIGH hazard",
)

_SENSOR_FAILURE_MODES: dict[str, str] = {
    "frozen_sensor": "Frozen sensor (5 identical repeated readings)",
    "stale_sensor": "Stale sensor (>120s outdated timestamp)",
    "sensor_missing": "Disconnected / missing field (rejected input)",
    "sensor_invalid": "Invalid / corrupted reading (rejected input)",
}

_COMBINED_PRESETS: dict[str, str] = {
    "critical_no_route": "Critical — C-N HIGH hazard + R04 frozen sensor + EXIT-N blocked (No Safe Route from R01)",
    "reroute_south": "Reroute — LAB01 HIGH hazard + R04 frozen sensor + EXIT-N blocked (Alternative via EXIT-S)",
}

_THEME_TOKENS = {
    "Dark": {
        "background": "#101C20",
        "surface": "#1C3034",
        "surface_secondary": "#263B3F",
        "surface_elevated": "#1C3034",
        "border": "#354B4F",
        "text": "#F0FDFA",
        "muted": "#A3B5B6",
        "primary": "#0D9488",
        "primary_hover": "#2DD4BF",
        "primary_contrast": "#FFFFFF",
        "safe": "#4ADE80",
        "warning": "#FBBF24",
        "critical": "#F87171",
        "unknown": "#71717A",
        "unreliable": "#A1A1AA",
        "nav": "#60A5FA",
        "shadow": "0 2px 8px rgba(0, 0, 0, 0.28)",
        "alert_error_bg": "rgba(248, 113, 113, 0.14)",
        "alert_warning_bg": "rgba(251, 191, 36, 0.14)",
        "alert_success_bg": "rgba(74, 222, 128, 0.14)",
        "alert_info_bg": "rgba(13, 148, 136, 0.16)",
        "map_boundary": "#1C3034",
        "map_boundary_line": "#4A6468",
        "map_courtyard": "#101C20",
        "map_courtyard_line": "#2E6A63",
        "map_room": "#23383C",
        "map_room_line": "#435C60",
        "map_connection": "#4A6468",
        "map_corridor": "#6F888C",
        "map_sensor_outline": "#F0FDFA",
        "map_route": "#60A5FA",
        "map_blocked": "#F87171",
        "map_courtyard_text": "#87ADA8",
    },
    "Light": {
        "background": "#F4F7F7",
        "surface": "#FFFFFF",
        "surface_secondary": "#EAF0F0",
        "surface_elevated": "#FFFFFF",
        "border": "#DCE5E5",
        "text": "#243B3B",
        "muted": "#64748B",
        "primary": "#0D9488",
        "primary_hover": "#0F766E",
        "primary_contrast": "#FFFFFF",
        "safe": "#16A34A",
        "warning": "#D97706",
        "critical": "#DC2626",
        "unknown": "#94A3B8",
        "unreliable": "#64748B",
        "nav": "#2563EB",
        "shadow": "0 1px 3px rgba(36, 59, 59, 0.07), 0 1px 2px rgba(36, 59, 59, 0.04)",
        "alert_error_bg": "rgba(220, 38, 38, 0.08)",
        "alert_warning_bg": "rgba(217, 119, 6, 0.09)",
        "alert_success_bg": "rgba(22, 163, 74, 0.08)",
        "alert_info_bg": "rgba(13, 148, 136, 0.09)",
        "map_boundary": "#FFFFFF",
        "map_boundary_line": "#6B8484",
        "map_courtyard": "#F4F7F7",
        "map_courtyard_line": "#538B84",
        "map_room": "#EAF0F0",
        "map_room_line": "#9AB0B0",
        "map_connection": "#94AAAA",
        "map_corridor": "#6F8888",
        "map_sensor_outline": "#243B3B",
        "map_route": "#2563EB",
        "map_blocked": "#DC2626",
        "map_courtyard_text": "#45746E",
    },
}

_CHART_SERIES_COLORS = {
    "Dark": ("#2DD4BF", "#60A5FA", "#A78BFA", "#FBBF24", "#4ADE80", "#F472B6", "#CBD5E1"),
    "Light": ("#0D9488", "#2563EB", "#7C3AED", "#D97706", "#16A34A", "#BE185D", "#475569"),
}


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert a 6-digit hex color string into an RGBA CSS/Plotly string."""
    cleaned = hex_color.lstrip("#")
    if len(cleaned) != 6:
        return hex_color
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


@dataclass(frozen=True)
class ScenarioApplicationResult:
    """Outcome of one deliberate simulated scenario application."""

    target_location: str | None
    accepted_count: int
    rejected_readings: tuple[tuple[str, str], ...]
    reading_overrides: dict[str, dict[str, object]] | None = None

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
    target_location: str | None = None,
) -> ScenarioApplicationResult:
    """Generate, validate, and ingest one user-requested demonstration scenario."""
    if scenario not in DASHBOARD_SCENARIOS:
        raise ValueError(f"Unsupported dashboard scenario: {scenario}")
    resolved_target = (
        target_location
        if target_location is not None
        else _resolve_scenario_target(scenario, graph, sensor_registry)
    )
    readings = generate_simulated_readings(
        sensor_registry,
        scenario=scenario,
        step=step,
        target_location=resolved_target,
    )
    accepted_count = 0
    rejected: list[tuple[str, str]] = []
    reading_overrides: dict[str, dict[str, object]] = {}
    for reading in readings:
        result = ingest_sensor_reading(database_path, reading, sensor_registry)
        if result.accepted:
            accepted_count += 1
            if (
                scenario == "stale_sensor"
                and resolved_target is not None
                and reading.get("room_id") == resolved_target
            ):
                reading_overrides[str(reading["sensor_id"])] = dict(reading)
        else:
            rejected.append(
                (
                    str(reading.get("sensor_id", "Unknown sensor")),
                    result.error or "Reading rejected without an error reason.",
                )
            )
    return ScenarioApplicationResult(
        target_location=resolved_target,
        accepted_count=accepted_count,
        rejected_readings=tuple(rejected),
        reading_overrides=reading_overrides or None,
    )


@dataclass(frozen=True)
class DemoExecutionResult:
    """Grounded summary of one Scenario Demonstration Centre execution."""

    scenario_id: DemoScenarioId
    label: str
    stage: int
    total_stages: int
    what_changed: str
    affected_locations: tuple[str, ...]
    affected_sensors: tuple[str, ...]
    blocked_exits: tuple[str, ...]
    blocked_passages: tuple[str, ...]
    recommended_origin: str | None
    accepted_count: int
    rejected_readings: tuple[tuple[str, str], ...]
    unavailable_sensor_ids: tuple[str, ...]
    reading_overrides: dict[str, dict[str, object]]
    underlying_scenario: SimulationScenario
    history_overrides: dict[str, list[dict[str, object]]] = field(default_factory=dict)
    is_reset: bool = False


def _next_non_frozen_step(current_step: int = 1) -> int:
    """Cycle simulation step across 1..9 so normal restores differ from step-0 frozen values."""
    if current_step < 1 or current_step >= 9:
        return 1
    return current_step + 1


def apply_combined_emergency_scenario(
    database_path: Path,
    graph: nx.Graph,
    sensor_registry: Mapping[str, str],
    *,
    hazard_location: str,
    degraded_location: str,
    step: int = 1,
) -> ScenarioApplicationResult:
    """Compose normal baseline + HIGH hazard + frozen sensor degradation via existing generators."""
    if hazard_location not in sensor_registry.values():
        raise ValueError(f"No configured sensor is mapped to {hazard_location!r}")
    if degraded_location not in sensor_registry.values():
        raise ValueError(f"No configured sensor is mapped to {degraded_location!r}")
    if hazard_location == degraded_location:
        raise ValueError("Hazard and degraded locations must be distinct in Combined Emergency.")

    base_ts = datetime.now(timezone.utc).isoformat()
    normal_readings = generate_simulated_readings(
        sensor_registry,
        scenario="normal",
        step=step,
        timestamp=base_ts,
    )
    hazard_scenario: SimulationScenario = (
        "high_hazard_corridor"
        if graph.nodes[hazard_location].get("type") == "corridor"
        else "high_hazard_lab"
    )
    hazard_readings = [
        reading
        for reading in generate_simulated_readings(
            sensor_registry,
            scenario=hazard_scenario,
            step=step,
            timestamp=base_ts,
            target_location=hazard_location,
        )
        if reading.get("room_id") == hazard_location
    ]
    frozen_readings = [
        reading
        for reading in generate_simulated_readings(
            sensor_registry,
            scenario="frozen_sensor",
            step=step,
            timestamp=base_ts,
            target_location=degraded_location,
        )
        if reading.get("room_id") == degraded_location
    ]

    combined_readings = [
        reading
        for reading in normal_readings
        if reading.get("room_id") not in {hazard_location, degraded_location}
    ]
    combined_readings.extend(hazard_readings)
    combined_readings.extend(frozen_readings)

    accepted_count = 0
    rejected: list[tuple[str, str]] = []
    reading_overrides: dict[str, dict[str, object]] = {}
    history_overrides: dict[str, list[dict[str, object]]] = {}
    frozen_by_sensor: dict[str, list[dict[str, object]]] = {}
    for reading in combined_readings:
        result = ingest_sensor_reading(database_path, reading, sensor_registry)
        if result.accepted:
            accepted_count += 1
            if reading.get("room_id") == degraded_location:
                sid = str(reading["sensor_id"])
                frozen_by_sensor.setdefault(sid, []).append(dict(reading))
        else:
            rejected.append(
                (
                    str(reading.get("sensor_id", "Unknown sensor")),
                    result.error or "Reading rejected without an error reason.",
                )
            )
    for sid, group in frozen_by_sensor.items():
        if len(group) >= 2:
            history_overrides[sid] = group[:-1]
            reading_overrides[sid] = group[-1]
    return ScenarioApplicationResult(
        target_location=hazard_location,
        accepted_count=accepted_count,
        rejected_readings=tuple(rejected),
        reading_overrides=reading_overrides or None,
    ), history_overrides


def execute_demo_scenario(
    database_path: Path,
    graph: nx.Graph,
    sensor_registry: Mapping[str, str],
    scenario_id: DemoScenarioId,
    *,
    step: int = 1,
    stage: int = 1,
    target_location: str | None = None,
    blockage_target: str | None = None,
    failure_mode: SimulationScenario = "frozen_sensor",
    combined_preset: str = "critical_no_route",
) -> DemoExecutionResult:
    """Execute one structured Scenario Demonstration Centre scenario in SIMULATION mode."""
    if scenario_id not in DEMO_SCENARIO_LABELS:
        raise ValueError(f"Unknown demonstration scenario: {scenario_id!r}")

    sensors_by_location: dict[str, list[str]] = {}
    for sensor_id, location_id in sorted(sensor_registry.items()):
        sensors_by_location.setdefault(location_id, []).append(sensor_id)

    safe_step = _next_non_frozen_step(step - 1)
    exits = {exit_info["id"] for exit_info in get_emergency_exits(graph)}
    passages = {passage["id"] for passage in get_passages(graph)}
    default_origin = "R01" if "R01" in graph else sorted(graph.nodes)[0]

    if scenario_id == "normal_operation":
        app_result = apply_simulated_scenario(
            database_path,
            graph,
            sensor_registry,
            "normal",
            step=safe_step,
        )
        return DemoExecutionResult(
            scenario_id=scenario_id,
            label=DEMO_SCENARIO_LABELS[scenario_id],
            stage=1,
            total_stages=1,
            what_changed=(
                f"Restored normal baseline simulated telemetry across all {len(sensor_registry)} "
                "sensors and cleared scenario blockages."
            ),
            affected_locations=tuple(sorted(set(sensor_registry.values()))),
            affected_sensors=tuple(sorted(sensor_registry)),
            blocked_exits=(),
            blocked_passages=(),
            recommended_origin=default_origin,
            accepted_count=app_result.accepted_count,
            rejected_readings=app_result.rejected_readings,
            unavailable_sensor_ids=app_result.unavailable_sensor_ids,
            reading_overrides=dict(app_result.reading_overrides or {}),
            underlying_scenario="normal",
        )

    if scenario_id == "smoke_hazard":
        resolved_target = (
            target_location
            if target_location in sensors_by_location
            else ("R01" if "R01" in sensors_by_location else sorted(sensors_by_location)[0])
        )
        app_result = apply_simulated_scenario(
            database_path,
            graph,
            sensor_registry,
            "smoke_classroom",
            step=safe_step,
            target_location=resolved_target,
        )
        affected_sensors = tuple(sensors_by_location.get(resolved_target, ()))
        return DemoExecutionResult(
            scenario_id=scenario_id,
            label=DEMO_SCENARIO_LABELS[scenario_id],
            stage=1,
            total_stages=1,
            what_changed=(
                f"Injected elevated smoke (+25 demo units) at {resolved_target} while "
                "all other monitored sensors remained at normal baseline levels."
            ),
            affected_locations=(resolved_target,),
            affected_sensors=affected_sensors,
            blocked_exits=(),
            blocked_passages=(),
            recommended_origin=default_origin,
            accepted_count=app_result.accepted_count,
            rejected_readings=app_result.rejected_readings,
            unavailable_sensor_ids=app_result.unavailable_sensor_ids,
            reading_overrides=dict(app_result.reading_overrides or {}),
            underlying_scenario="smoke_classroom",
        )

    if scenario_id == "escalating_emergency":
        clamped_stage = max(1, min(stage, len(_ESCALATION_STAGE_STEPS)))
        escalation_step = _ESCALATION_STAGE_STEPS[clamped_stage - 1]
        resolved_target = (
            target_location
            if target_location in sensors_by_location
            else ("C-N" if "C-N" in sensors_by_location else sorted(sensors_by_location)[0])
        )
        app_result = apply_simulated_scenario(
            database_path,
            graph,
            sensor_registry,
            "combined_increasing",
            step=escalation_step,
            target_location=resolved_target,
        )
        affected_sensors = tuple(sensors_by_location.get(resolved_target, ()))
        stage_name = _ESCALATION_STAGE_NAMES[clamped_stage - 1]
        return DemoExecutionResult(
            scenario_id=scenario_id,
            label=DEMO_SCENARIO_LABELS[scenario_id],
            stage=clamped_stage,
            total_stages=len(_ESCALATION_STAGE_STEPS),
            what_changed=(
                f"Applied {stage_name} at {resolved_target} "
                f"(combined_increasing step={escalation_step}: smoke +{8 * (escalation_step + 1):g}, "
                f"temperature +{1.5 * (escalation_step + 1):g})."
            ),
            affected_locations=(resolved_target,),
            affected_sensors=affected_sensors,
            blocked_exits=(),
            blocked_passages=(),
            recommended_origin=default_origin if clamped_stage == 1 else None,
            accepted_count=app_result.accepted_count,
            rejected_readings=app_result.rejected_readings,
            unavailable_sensor_ids=app_result.unavailable_sensor_ids,
            reading_overrides=dict(app_result.reading_overrides or {}),
            underlying_scenario="combined_increasing",
        )

    if scenario_id == "blocked_exit":
        resolved_blockage = blockage_target or ("EXIT-N" if "EXIT-N" in exits else sorted(exits)[0])
        if resolved_blockage in exits:
            blocked_exits = (resolved_blockage,)
            blocked_passages: tuple[str, ...] = ()
            blockage_desc = f"emergency exit {resolved_blockage}"
        elif resolved_blockage in passages:
            blocked_exits = ()
            blocked_passages = (resolved_blockage,)
            blockage_desc = f"passage {resolved_blockage}"
        else:
            raise ValueError(f"Unknown exit or passage target: {resolved_blockage!r}")

        app_result = apply_simulated_scenario(
            database_path,
            graph,
            sensor_registry,
            "normal",
            step=safe_step,
        )
        return DemoExecutionResult(
            scenario_id=scenario_id,
            label=DEMO_SCENARIO_LABELS[scenario_id],
            stage=1,
            total_stages=1,
            what_changed=(
                f"Maintained normal simulated sensor readings and applied a runtime blockage on "
                f"{blockage_desc} via apply_runtime_blockages."
            ),
            affected_locations=blocked_exits,
            affected_sensors=(),
            blocked_exits=blocked_exits,
            blocked_passages=blocked_passages,
            recommended_origin=default_origin,
            accepted_count=app_result.accepted_count,
            rejected_readings=app_result.rejected_readings,
            unavailable_sensor_ids=app_result.unavailable_sensor_ids,
            reading_overrides=dict(app_result.reading_overrides or {}),
            underlying_scenario="normal",
        )

    if scenario_id == "sensor_failure":
        if failure_mode not in _SENSOR_FAILURE_MODES:
            raise ValueError(f"Unsupported sensor failure mode: {failure_mode!r}")
        resolved_target = (
            target_location
            if target_location in sensors_by_location
            else ("R04" if "R04" in sensors_by_location else sorted(sensors_by_location)[0])
        )
        app_result = apply_simulated_scenario(
            database_path,
            graph,
            sensor_registry,
            failure_mode,
            step=safe_step,
            target_location=resolved_target,
        )
        affected_sensors = tuple(sensors_by_location.get(resolved_target, ()))
        reading_overrides = dict(app_result.reading_overrides or {})
        history_overrides: dict[str, list[dict[str, object]]] = {}
        if failure_mode == "frozen_sensor":
            frozen_all = generate_simulated_readings(
                sensor_registry,
                scenario="frozen_sensor",
                step=safe_step,
                target_location=resolved_target,
            )
            for sid in affected_sensors:
                group = [dict(r) for r in frozen_all if r.get("sensor_id") == sid]
                if len(group) >= 2:
                    history_overrides[sid] = group[:-1]
                    reading_overrides[sid] = group[-1]
        return DemoExecutionResult(
            scenario_id=scenario_id,
            label=DEMO_SCENARIO_LABELS[scenario_id],
            stage=1,
            total_stages=1,
            what_changed=(
                f"Simulated {_SENSOR_FAILURE_MODES[failure_mode].lower()} at {resolved_target} "
                f"({', '.join(affected_sensors)})."
            ),
            affected_locations=(resolved_target,),
            affected_sensors=affected_sensors,
            blocked_exits=(),
            blocked_passages=(),
            recommended_origin=default_origin,
            accepted_count=app_result.accepted_count,
            rejected_readings=app_result.rejected_readings,
            unavailable_sensor_ids=app_result.unavailable_sensor_ids,
            reading_overrides=reading_overrides,
            underlying_scenario=failure_mode,
            history_overrides=history_overrides,
        )

    # scenario_id == "combined_emergency"
    if combined_preset not in _COMBINED_PRESETS:
        raise ValueError(f"Unknown combined preset: {combined_preset!r}")
    if combined_preset == "reroute_south" and "LAB01" in sensors_by_location:
        hazard_loc = "LAB01"
        underlying: SimulationScenario = "high_hazard_lab"
    else:
        hazard_loc = "C-N" if "C-N" in sensors_by_location else sorted(sensors_by_location)[0]
        underlying = "high_hazard_corridor"
    degraded_loc = (
        "R04"
        if "R04" in sensors_by_location and "R04" != hazard_loc
        else next(loc for loc in sorted(sensors_by_location) if loc != hazard_loc)
    )
    blocked_exit = "EXIT-N" if "EXIT-N" in exits else sorted(exits)[0]
    app_result, history_overrides = apply_combined_emergency_scenario(
        database_path,
        graph,
        sensor_registry,
        hazard_location=hazard_loc,
        degraded_location=degraded_loc,
        step=safe_step,
    )
    affected_locs = (hazard_loc, degraded_loc, blocked_exit)
    affected_sensors = tuple(
        sensors_by_location.get(hazard_loc, ()) + sensors_by_location.get(degraded_loc, ())
    )
    return DemoExecutionResult(
        scenario_id=scenario_id,
        label=DEMO_SCENARIO_LABELS[scenario_id],
        stage=1,
        total_stages=1,
        what_changed=(
            f"Combined three conditions: HIGH smoke hazard at {hazard_loc}, frozen sensor "
            f"degradation at {degraded_loc}, and runtime blockage of {blocked_exit}."
        ),
        affected_locations=affected_locs,
        affected_sensors=affected_sensors,
        blocked_exits=(blocked_exit,),
        blocked_passages=(),
        recommended_origin=default_origin,
        accepted_count=app_result.accepted_count,
        rejected_readings=app_result.rejected_readings,
        unavailable_sensor_ids=app_result.unavailable_sensor_ids,
        reading_overrides=dict(app_result.reading_overrides or {}),
        underlying_scenario=underlying,
        history_overrides=history_overrides,
    )


def effective_readings_for_intelligence(
    latest_readings: Mapping[str, Mapping[str, object]],
    unavailable_sensor_ids: tuple[str, ...],
    reading_overrides: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, Mapping[str, object]]:
    """Exclude rejected attempts and apply active session overrides without mutating DB."""
    unavailable = set(unavailable_sensor_ids)
    effective: dict[str, Mapping[str, object]] = {
        sensor_id: reading
        for sensor_id, reading in latest_readings.items()
        if sensor_id not in unavailable
    }
    if reading_overrides:
        for sensor_id, reading in reading_overrides.items():
            if sensor_id not in unavailable:
                effective[sensor_id] = reading
    return effective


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


def _node_text_position(graph: nx.Graph, node_id: str) -> str:
    """Choose a label position that avoids perimeter clipping and edge overlap."""
    metadata = graph.nodes[node_id]
    node_type = metadata.get("type")
    coords = metadata["coordinates"]
    if node_type == "exit":
        return "bottom center"
    if node_type in ROOM_TYPES:
        if coords["y"] >= 85:
            return "top center"
        if coords["y"] <= 15:
            return "bottom center"
        return "top center"
    if node_type == "courtyard":
        return "bottom center"

    edge_angles: list[float] = []
    for neighbor in graph.neighbors(node_id):
        neighbor_coords = graph.nodes[neighbor]["coordinates"]
        dx = neighbor_coords["x"] - coords["x"]
        dy = neighbor_coords["y"] - coords["y"]
        if dx or dy:
            edge_angles.append(math.atan2(dy, dx))
    if not edge_angles:
        return "top center"

    # Prefer diagonal/clear placements first when orthogonal corridor edges exist.
    candidates = (
        ("top right", math.pi / 4),
        ("top left", 3 * math.pi / 4),
        ("bottom right", -math.pi / 4),
        ("bottom left", -3 * math.pi / 4),
        ("top center", math.pi / 2),
        ("bottom center", -math.pi / 2),
        ("middle right", 0.0),
        ("middle left", math.pi),
    )
    best_position = "top center"
    best_clearance = -1.0
    for position, angle in candidates:
        clearance = min(
            abs((angle - edge_angle + math.pi) % (2 * math.pi) - math.pi)
            for edge_angle in edge_angles
        )
        if clearance > best_clearance + 1e-6:
            best_clearance = clearance
            best_position = position
    return best_position


def create_floor_plan_figure(
    building: dict[str, Any],
    graph: nx.Graph,
    intelligence_outputs: list[IntelligenceOutput],
    route_result: HazardAwareRoute | None,
    theme: str = "Dark",
) -> go.Figure:
    """Render the configured locations and connectivity as a schematic floor plan."""
    if theme not in _THEME_TOKENS:
        raise ValueError(f"Unsupported dashboard theme: {theme}")
    palette = _THEME_TOKENS[theme]
    hazard_colors = {
        "LOW": palette["safe"],
        "MEDIUM": palette["warning"],
        "HIGH": palette["critical"],
        "UNASSESSED": palette["unknown"],
        "UNRELIABLE": palette["unreliable"],
    }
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

    boundaries = [
        ("outer_boundary", palette["map_boundary"], palette["map_boundary_line"])
    ]
    if "courtyard_boundary" in floorplan:
        boundaries.append(
            (
                "courtyard_boundary",
                palette["map_courtyard"],
                palette["map_courtyard_line"],
            )
        )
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

    room_fill_by_status = {
        "LOW": _hex_to_rgba(palette["safe"], 0.14 if theme == "Dark" else 0.10),
        "MEDIUM": _hex_to_rgba(palette["warning"], 0.20 if theme == "Dark" else 0.15),
        "HIGH": _hex_to_rgba(palette["critical"], 0.24 if theme == "Dark" else 0.17),
        "UNRELIABLE": _hex_to_rgba(palette["unreliable"], 0.16 if theme == "Dark" else 0.14),
        "UNASSESSED": palette["map_room"],
    }
    room_size = floorplan["display_room_size"]
    rooms = get_room_locations(graph)
    for room in rooms:
        room_id = room["id"]
        room_status = status_by_location.get(room_id, "UNASSESSED")
        x, y = room["coordinates"]["x"], room["coordinates"]["y"]
        width, height = room_size["width"], room_size["height"]
        figure.add_shape(
            type="rect",
            x0=x - width / 2,
            x1=x + width / 2,
            y0=y - height / 2,
            y1=y + height / 2,
            fillcolor=room_fill_by_status.get(room_status, palette["map_room"]),
            line={
                "color": (
                    hazard_colors[room_status]
                    if room_status in {"HIGH", "MEDIUM", "UNRELIABLE"}
                    else palette["map_room_line"]
                ),
                "width": 2 if room_status in {"HIGH", "MEDIUM", "UNRELIABLE"} else 1,
            },
            layer="below",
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
                        palette["map_connection"]
                        if source_type in ROOM_TYPES or target_type in ROOM_TYPES
                        else palette["map_corridor"]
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
        route_halo_color = _hex_to_rgba(
            palette["map_route"],
            0.24 if theme == "Dark" else 0.18,
        )
        figure.add_trace(
            go.Scatter(
                x=[point["x"] for point in route_coordinates],
                y=[point["y"] for point in route_coordinates],
                mode="lines",
                line={"color": route_halo_color, "width": 10},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=[point["x"] for point in route_coordinates],
                y=[point["y"] for point in route_coordinates],
                mode="lines",
                line={"color": palette["map_route"], "width": 4},
                name="Recommended route",
                hoverinfo="skip",
            )
        )
        mid_x: list[float] = []
        mid_y: list[float] = []
        angles: list[float] = []
        for idx in range(len(route_coordinates) - 1):
            p1, p2 = route_coordinates[idx], route_coordinates[idx + 1]
            dx, dy = p2["x"] - p1["x"], p2["y"] - p1["y"]
            if dx or dy:
                mid_x.append((p1["x"] + p2["x"]) / 2)
                mid_y.append((p1["y"] + p2["y"]) / 2)
                # Plotly triangle-up points North (0 deg); rotate clockwise from North.
                angles.append(90.0 - math.degrees(math.atan2(dy, dx)))
        if mid_x:
            figure.add_trace(
                go.Scatter(
                    x=mid_x,
                    y=mid_y,
                    mode="markers",
                    marker={
                        "symbol": "triangle-up",
                        "size": 11,
                        "color": palette["map_route"],
                        "angle": angles,
                    },
                    showlegend=False,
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
                    _node_text_position(graph, node_id)
                    for node_id in node_ids
                ],
                textfont={"size": 10, "color": palette["text"]},
                marker={
                    "symbol": [
                        symbol_by_type.get(graph.nodes[node_id]["type"], "circle")
                        for node_id in node_ids
                    ],
                    "size": [
                        15 if graph.nodes[node_id]["type"] == "exit" else 13
                        for node_id in node_ids
                    ],
                    "color": [
                        hazard_colors[status_by_location[node_id]]
                        for node_id in node_ids
                    ],
                    "line": {
                        "width": [
                            3 if _sensor_ids_for_node(graph.nodes[node_id]) else 1
                            for node_id in node_ids
                        ],
                        "color": [
                            palette["map_sensor_outline"]
                            if _sensor_ids_for_node(graph.nodes[node_id])
                            else palette["surface"]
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

    for status, color in hazard_colors.items():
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
                "color": palette["map_sensor_outline"],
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
                    mode="markers",
                    marker={
                        "symbol": "circle-open",
                        "size": 21,
                        "color": palette["map_blocked"],
                        "line": {"width": 2, "color": palette["map_blocked"]},
                    },
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=[graph.nodes[node_id]["coordinates"]["x"] + 3.8 for node_id in blocked_nodes],
                    y=[graph.nodes[node_id]["coordinates"]["y"] + 2.8 for node_id in blocked_nodes],
                    text=[blocked_node_reasons[node_id] for node_id in blocked_nodes],
                    customdata=blocked_nodes,
                    mode="markers",
                    marker={
                        "symbol": "x",
                        "size": 10,
                        "color": palette["map_blocked"],
                        "line": {"width": 2, "color": palette["map_blocked"]},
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
                        line={
                            "color": palette["map_blocked"],
                            "width": 6,
                            "dash": "dash",
                        },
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
                y=court["y"] - 10,
                text=metadata["name"].upper(),
                showarrow=False,
                font={"size": 11, "color": palette["map_courtyard_text"]},
            )
    figure.update_layout(
        height=700,
        margin={"l": 10, "r": 10, "t": 18, "b": 54},
        font={"color": palette["text"], "size": 12, "family": "Inter, Segoe UI, system-ui, sans-serif"},
        plot_bgcolor=palette["background"],
        paper_bgcolor=palette["background"],
        hoverlabel={
            "bgcolor": palette["surface_elevated"],
            "bordercolor": palette["border"],
            "font": {"color": palette["text"], "size": 12},
        },
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.03,
            "x": 0.5,
            "xanchor": "center",
            "font": {"color": palette["text"], "size": 11},
        },
        xaxis={"visible": False, "range": [-5, 125], "scaleanchor": "y", "constrain": "domain"},
        yaxis={"visible": False, "range": [-5, 105], "constrain": "domain"},
    )
    return figure


def render_scenario_controls(
    graph: nx.Graph,
    sensor_registry: Mapping[str, str],
    database_path: Path,
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...], dict[str, dict[str, object]]]:
    """Apply scenarios only on explicit form submission, never on a rerun."""
    st.subheader("Scenario demonstration")
    st.caption(
        "SIMULATED data only. Applying a scenario validates and appends fresh "
        "readings without deleting historical SQLite records; rejected attempts "
        "are reported and treated as unavailable."
    )
    monitored_locations = sorted(set(sensor_registry.values()))
    target_options = [_AUTO_TARGET_OPTION, *monitored_locations]
    with st.form("scenario_application"):
        selected_scenario = st.selectbox(
            "Choose a simulated scenario",
            options=list(DASHBOARD_SCENARIOS),
            format_func=SIMULATION_SCENARIOS.get,
            key="scenario_selection",
        )
        selected_target_option = st.selectbox(
            "Target sensor location (optional override)",
            options=target_options,
            format_func=lambda location_id: (
                "Auto (scenario default)"
                if location_id == _AUTO_TARGET_OPTION
                else f"{graph.nodes[location_id].get('name', location_id)} · {location_id}"
            ),
            key="scenario_target_location",
        )
        escalation_step = int(
            st.number_input(
                "Escalation step (progressive scenarios)",
                min_value=0,
                max_value=20,
                step=1,
                key="scenario_escalation_step",
            )
        )
        apply_selected = st.form_submit_button("Apply selected scenario")
        restore_normal = st.form_submit_button("Restore normal conditions")

    unavailable_sensor_ids = tuple(
        st.session_state.get("scenario_unavailable_sensor_ids", ())
    )
    rejected_readings = tuple(st.session_state.get("scenario_rejected_readings", ()))
    reading_overrides = dict(st.session_state.get("scenario_reading_overrides", {}))
    if apply_selected or restore_normal:
        scenario = "normal" if restore_normal else selected_scenario
        target_location = (
            None
            if restore_normal or selected_target_option == _AUTO_TARGET_OPTION
            else selected_target_option
        )
        step = (
            escalation_step
            if not restore_normal and scenario in _PROGRESSIVE_SCENARIOS
            else _next_non_frozen_step(st.session_state.get("simulation_step", 1))
        )
        try:
            result = apply_simulated_scenario(
                database_path,
                graph,
                sensor_registry,
                scenario,
                step=step,
                target_location=target_location,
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
            reading_overrides = dict(result.reading_overrides or {})
            st.session_state["active_scenario"] = scenario
            st.session_state["scenario_unavailable_sensor_ids"] = (
                unavailable_sensor_ids
            )
            st.session_state["scenario_rejected_readings"] = rejected_readings
            st.session_state["scenario_reading_overrides"] = reading_overrides
            _clear_demo_state()
            if restore_normal or scenario not in _PROGRESSIVE_SCENARIOS:
                st.session_state["simulation_step"] = _next_non_frozen_step(step)
            if scenario == "no_safe_route" and "R01" in graph:
                st.session_state["route_start_location"] = "R01"
            target_note = (
                f" at {result.target_location}" if result.target_location else ""
            )
            st.success(
                f"Applied SIMULATED scenario: {SIMULATION_SCENARIOS[scenario]}"
                f"{target_note}. Accepted {result.accepted_count}; rejected "
                f"{len(result.rejected_readings)}."
            )

    active_scenario = st.session_state.get("active_scenario")
    if active_scenario and not database_path.exists():
        st.session_state.pop("active_scenario", None)
        st.session_state.pop("scenario_unavailable_sensor_ids", None)
        st.session_state.pop("scenario_rejected_readings", None)
        st.session_state.pop("scenario_reading_overrides", None)
        active_scenario = None
        unavailable_sensor_ids = ()
        rejected_readings = ()
        reading_overrides = {}
    if active_scenario:
        st.caption(f"Active scenario: SIMULATED — {SIMULATION_SCENARIOS[active_scenario]}")
    else:
        st.info("No scenario has been applied in this session.")
    return unavailable_sensor_ids, rejected_readings, reading_overrides


def _format_freshness(timestamp: object, now: datetime) -> str:
    """Return human-readable age for a valid ISO-8601 timestamp."""
    if not isinstance(timestamp, str) or not timestamp.strip():
        return "No data"
    try:
        parsed = datetime.fromisoformat(timestamp).astimezone(timezone.utc)
    except ValueError:
        return "Invalid timestamp"
    age_seconds = (now - parsed).total_seconds()
    if age_seconds < 0:
        return "Future timestamp"
    if age_seconds < 60:
        return f"{int(age_seconds)}s ago"
    if age_seconds < 3600:
        return f"{int(age_seconds // 60)}m ago"
    return f"{age_seconds / 3600:.1f}h ago"


def _themed_dataframe(df: pd.DataFrame, theme: str = "Dark") -> Any:
    """Apply Light-theme cell styling while keeping native Dark config defaults."""
    if theme != "Light":
        return df
    palette = _THEME_TOKENS["Light"]
    return (
        df.style.format(
            lambda value: (
                "—"
                if pd.isna(value)
                else f"{value:g}"
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else value
            )
        ).set_properties(
            **{
                "background-color": palette["surface"],
                "color": palette["text"],
            }
        )
    )


def render_sensor_dashboard(
    sensor_registry: Mapping[str, str],
    latest_readings: Mapping[str, Mapping[str, object]],
    intelligence_outputs: list[IntelligenceOutput],
    unavailable_sensor_ids: tuple[str, ...],
    rejected_readings: tuple[tuple[str, str], ...],
    database_path: Path,
    source: DataSource,
    communication_status: Mapping[str, str] | None = None,
    *,
    theme: str = "Dark",
) -> None:
    """Render source-separated values, health filtering, warnings, and history."""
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

    health_filter = st.selectbox(
        "Filter sensors by health state",
        options=["All sensors", "Healthy", "Degraded", "Offline", "Anomalous", "Unknown"],
        key="sensor_health_filter",
    )
    now = datetime.now(timezone.utc)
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
        communication = statuses.get(sensor_id, "OFFLINE")
        if source == "HARDWARE":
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
        hazard_level = (
            "UNRELIABLE"
            if output is None
            or not output.data_available
            or output.sensor_reliability.status != "RELIABLE"
            else output.hazard_level
        )
        reliability_status = (
            "UNAVAILABLE"
            if unavailable or output is None
            else output.sensor_reliability.status
        )
        anomaly_label = (
            "NOT_ASSESSED"
            if output is None
            else (
                f"{output.anomaly_status} ({output.anomaly_score:.3f})"
                if output.anomaly_score is not None
                else output.anomaly_status
            )
        )
        issues_label = (
            "None"
            if output is None or not output.sensor_reliability.issues
            else "; ".join(output.sensor_reliability.issues)
        )

        is_offline = source == "HARDWARE" and communication in {"OFFLINE", "NO DATA"}
        is_healthy = (
            output is not None
            and output.data_available
            and output.sensor_reliability.status == "RELIABLE"
            and not is_offline
        )
        is_degraded = output is not None and output.sensor_reliability.status == "UNRELIABLE"
        is_anomalous = output is not None and output.anomaly_status == "ANOMALOUS"
        is_unknown = (
            output is None
            or not output.data_available
            or output.sensor_reliability.status == "UNAVAILABLE"
        )
        if health_filter == "Healthy" and not is_healthy:
            continue
        if health_filter == "Degraded" and not is_degraded:
            continue
        if health_filter == "Offline" and not is_offline:
            continue
        if health_filter == "Anomalous" and not is_anomalous:
            continue
        if health_filter == "Unknown" and not is_unknown:
            continue

        ts_raw = None if hide_current or reading is None else reading.get("timestamp")
        ts_display = None
        if isinstance(ts_raw, str) and ts_raw.strip():
            try:
                ts_display = (
                    datetime.fromisoformat(ts_raw)
                    .astimezone(timezone.utc)
                    .strftime("%Y-%m-%d %H:%M:%S UTC")
                )
            except ValueError:
                ts_display = ts_raw
        rows.append(
            {
                "Sensor": sensor_id,
                "Location": location_id,
                "Communication": data_status,
                "Hazard": hazard_level,
                "Reliability": reliability_status,
                "Freshness": (
                    "Unavailable"
                    if hide_current or reading is None
                    else _format_freshness(reading.get("timestamp"), now)
                ),
                "Anomaly": anomaly_label,
                "Smoke": None if hide_current or reading is None else reading["smoke"],
                "Air qual.": (
                    None if hide_current or reading is None else reading["air_quality"]
                ),
                "Temp (°C)": (
                    None if hide_current or reading is None else reading["temperature"]
                ),
                "Humidity (%)": (
                    None if hide_current or reading is None else reading["humidity"]
                ),
                "Last valid timestamp": ts_display,
                "Issue / Validation": (
                    rejected_by_sensor.get(sensor_id)
                    or ("" if issues_label == "None" else issues_label)
                ),
            }
        )
    if rows:
        st.dataframe(
            _themed_dataframe(pd.DataFrame(rows), theme=theme),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info(f"No sensors match the '{health_filter}' filter.")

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
            formatted_history = []
            for item in history[::-1]:
                ts_val = str(item.get("timestamp", ""))
                try:
                    ts_fmt = (
                        datetime.fromisoformat(ts_val)
                        .astimezone(timezone.utc)
                        .strftime("%Y-%m-%d %H:%M:%S UTC")
                    )
                except ValueError:
                    ts_fmt = ts_val
                formatted_history.append(
                    {
                        "Timestamp (UTC)": ts_fmt,
                        "Sensor": item.get("sensor_id"),
                        "Location": item.get("room_id"),
                        "Smoke (demo)": item.get("smoke"),
                        "Air quality (demo)": item.get("air_quality"),
                        "Temp (°C demo)": item.get("temperature"),
                        "Humidity (%)": item.get("humidity"),
                    }
                )
            st.dataframe(
                _themed_dataframe(pd.DataFrame(formatted_history), theme=theme),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No valid historical readings are stored for this sensor yet.")


@st.cache_resource
def get_anomaly_detector() -> Member1AnomalyDetector:
    """Cache the Member 1 anomaly detector (with fallback) between Streamlit reruns."""
    return Member1AnomalyDetector()


@st.cache_resource
def get_hazard_classifier() -> MlHazardClassifier:
    """Cache the provisional ML hazard classifier until Member 2's adapter is supplied."""
    return MlHazardClassifier()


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
    if route_result is None:
        command = adapter.communication_failure(
            "Route recommendation is unavailable; no indicator state was selected."
        )
    elif mode == "HARDWARE" and (
        receiver_snapshot is None or not receiver_snapshot.connected
    ):
        command = (
            adapter.update_route(route_result)
            if not route_result.available
            else adapter.communication_failure(
                "MQTT is unavailable; physical output delivery is not possible."
            )
        )
    elif mode == "OFFLINE" and (
        route_result.available
    ):
        command = adapter.communication_failure(
            "OFFLINE mode; physical output delivery is not possible."
        )
    else:
        command = adapter.update_route(route_result)
    with st.container(border=True):
        st.subheader("Exit indicator output")
        status_column, exit_column = st.columns([1.3, 1])
        status_column.markdown(f"**State**  \n`{command.state}`")
        exit_column.markdown(
            "**Selected exit**  \n"
            + (
                f"`{command.exit_id or route_result.selected_exit}`"
                if route_result is not None
                and route_result.available
                and (command.exit_id or route_result.selected_exit)
                else "Unavailable"
            )
        )
        if command.state == "NO_SAFE_ROUTE":
            st.error("NO SAFE ROUTE — do not follow a route recommendation.")
        elif command.state == "COMMUNICATION_FAILURE":
            st.warning(command.detail)
        elif route_result is not None and route_result.available:
            st.markdown("**Recommended path**")
            st.write(" → ".join(command.route_nodes) or "Route sequence unavailable.")
        else:
            st.warning("Route information is not currently available.")
        if command.state not in {"NO_SAFE_ROUTE", "COMMUNICATION_FAILURE"}:
            st.caption(command.detail)
        st.caption(
            "Simulated indicator state only; no physical LED is configured or verified."
        )


def render_intelligence_dashboard(
    intelligence_outputs: list[IntelligenceOutput],
) -> None:
    """Display hazard, statistical anomaly, and reliability as separate results."""
    st.header("Environmental intelligence")
    hazard_classifier = get_hazard_classifier()
    hazard_eval = getattr(hazard_classifier, "evaluation", None)
    active_hazard_name = getattr(
        hazard_classifier,
        "active_classifier_name",
        type(hazard_classifier).__name__,
    )
    hazard_is_fallback = bool(getattr(hazard_classifier, "is_fallback_active", False))
    hazard_load_error = getattr(hazard_classifier, "load_error", None)
    hazard_is_provisional = bool(getattr(hazard_classifier, "is_provisional", True))

    anomaly_detector = get_anomaly_detector()
    if hasattr(anomaly_detector, "ensure_loaded"):
        anomaly_detector.ensure_loaded()
    anomaly_eval = getattr(anomaly_detector, "evaluation", None)
    active_anomaly_name = getattr(
        anomaly_detector,
        "active_detector_name",
        type(anomaly_detector).__name__,
    )
    is_fallback = bool(getattr(anomaly_detector, "is_fallback_active", False))
    load_error = getattr(anomaly_detector, "load_error", None)
    threshold_val = getattr(anomaly_detector, "threshold", None)

    eval_notes: list[str] = [f"Active hazard classifier: {active_hazard_name}"]
    if hazard_is_provisional:
        eval_notes.append(
            "Provisional/synthetic hazard model (awaiting Member 2 submission; "
            "not real-world fire-safety validated)"
        )
    if hazard_eval is not None:
        eval_notes.append(
            f"Synthetic held-out test (n={hazard_eval.test_count}): "
            f"accuracy {hazard_eval.accuracy:.1%}, macro-F1 {hazard_eval.macro_f1:.3f}"
        )
    if is_fallback:
        eval_notes.append(f"Active anomaly detector: {active_anomaly_name}")
        if anomaly_eval is not None:
            eval_notes.append(
                f"Fallback Isolation Forest (synthetic held-out n={anomaly_eval.test_count}): "
                f"normal specificity {anomaly_eval.normal_specificity:.1%}, "
                f"anomaly recall {anomaly_eval.anomaly_recall:.1%}"
            )
    else:
        threshold_note = (
            f", threshold {threshold_val:.4f}" if threshold_val is not None else ""
        )
        eval_notes.append(
            f"Active anomaly detector: {active_anomaly_name} "
            f"(synthetic training/calibration data{threshold_note})"
        )
    st.caption(
        "Hazard classification, statistical anomaly, and sensor reliability are "
        "independent assessments. Experimental synthetic models are not certified."
    )
    if eval_notes:
        st.caption(" · ".join(eval_notes))
    if hazard_is_fallback:
        st.warning(
            f"Fallback hazard classifier is active ({active_hazard_name}). "
            f"Reason: {hazard_load_error or 'ML hazard model unavailable.'}"
        )
    if is_fallback:
        st.warning(
            f"Fallback anomaly detector is active ({active_anomaly_name}). "
            f"Reason: {load_error or 'Member 1 model unavailable.'}"
        )
    if not intelligence_outputs:
        st.info("No monitored locations are configured.")
        return
    for output in intelligence_outputs:
        data_trustworthy = (
            output.data_available
            and output.sensor_reliability.status == "RELIABLE"
        )
        status_tag = output.hazard_level if data_trustworthy else "UNTRUSTED"
        with st.expander(
            f"[{status_tag}] {output.location_id} · {output.sensor_id} — "
            f"Anomaly: {output.anomaly_status} · Reliability: {output.sensor_reliability.status}"
        ):
            hazard_color = (
                {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}[
                    output.hazard_level
                ]
                if data_trustworthy
                else "gray"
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
            if output.hazard_classifier_name:
                hazard_source = (
                    "Deterministic fallback"
                    if output.hazard_is_fallback
                    else "Provisional ML + safety guard"
                )
                hazard_column.caption(
                    f"Classifier: {output.hazard_classifier_name} ({hazard_source})"
                )
            hazard_column.write(output.hazard_reason)
            anomaly_text = f"Anomaly: {output.anomaly_status}"
            if output.anomaly_score is not None:
                if output.anomaly_threshold is not None:
                    anomaly_text += (
                        f" (score {output.anomaly_score:.3f} / "
                        f"threshold {output.anomaly_threshold:.3f})"
                    )
                else:
                    anomaly_text += f" (score {output.anomaly_score:.3f})"
            anomaly_column.write(anomaly_text)
            meta_bits: list[str] = []
            if output.anomaly_pattern:
                meta_bits.append(f"Pattern: {output.anomaly_pattern}")
            if output.anomaly_detected_by:
                meta_bits.append(f"Detected by: {output.anomaly_detected_by}")
            if output.anomaly_detector_name:
                meta_bits.append(f"Detector: {output.anomaly_detector_name}")
            if meta_bits:
                anomaly_column.caption(" · ".join(meta_bits))
            anomaly_column.caption(output.anomaly_reason)
            reliability_column.write(
                f"Sensor reliability: {output.sensor_reliability.status}"
            )
            for issue in output.sensor_reliability.issues:
                reliability_column.caption(issue)
            ts_fmt = output.timestamp or "Unavailable"
            if isinstance(output.timestamp, str) and output.timestamp.strip():
                try:
                    ts_fmt = (
                        datetime.fromisoformat(output.timestamp)
                        .astimezone(timezone.utc)
                        .strftime("%Y-%m-%d %H:%M:%S UTC")
                    )
                except ValueError:
                    pass
            st.caption(
                f"Data available: {'Yes' if output.data_available else 'No'} · "
                f"Timestamp: {ts_fmt}"
            )


def _reset_runtime_blockages() -> None:
    st.session_state["runtime_blocked_exits"] = []
    st.session_state["runtime_blocked_passages"] = []
    st.session_state.pop("_demo_applied_blockages", None)


def _clear_demo_blockages() -> None:
    """Remove only blockages introduced by the Scenario Demonstration Centre."""
    applied = st.session_state.pop("_demo_applied_blockages", None)
    if not isinstance(applied, Mapping):
        return
    applied_exits = set(applied.get("exits", ()))
    applied_passages = set(applied.get("passages", ()))
    if applied_exits:
        st.session_state["runtime_blocked_exits"] = [
            item
            for item in st.session_state.get("runtime_blocked_exits", ())
            if item not in applied_exits
        ]
    if applied_passages:
        st.session_state["runtime_blocked_passages"] = [
            item
            for item in st.session_state.get("runtime_blocked_passages", ())
            if item not in applied_passages
        ]


def _clear_demo_state() -> None:
    """Clear active Scenario Demonstration Centre metadata and scenario blockages."""
    _clear_demo_blockages()
    st.session_state.pop("demo_active_scenario", None)
    st.session_state.pop("demo_scenario_context", None)
    st.session_state.pop("scenario_history_overrides", None)


def _apply_demo_execution_to_session(
    execution: DemoExecutionResult,
    previous_route: Mapping[str, object] | None,
    *,
    action_kind: str,
) -> None:
    """Persist scenario execution outcomes to session_state without altering HARDWARE."""
    _clear_demo_blockages()
    st.session_state["runtime_blocked_exits"] = list(execution.blocked_exits)
    st.session_state["runtime_blocked_passages"] = list(execution.blocked_passages)
    st.session_state["_demo_applied_blockages"] = {
        "exits": list(execution.blocked_exits),
        "passages": list(execution.blocked_passages),
    }
    st.session_state["scenario_unavailable_sensor_ids"] = execution.unavailable_sensor_ids
    st.session_state["scenario_rejected_readings"] = execution.rejected_readings
    st.session_state["scenario_reading_overrides"] = execution.reading_overrides
    st.session_state["scenario_history_overrides"] = execution.history_overrides
    st.session_state["active_scenario"] = execution.underlying_scenario
    st.session_state["simulation_step"] = _next_non_frozen_step(
        st.session_state.get("simulation_step", 1)
    )
    if execution.recommended_origin:
        st.session_state["route_start_location"] = execution.recommended_origin
    if execution.affected_locations:
        st.session_state["inspect_location_id"] = execution.affected_locations[0]

    seq = int(st.session_state.get("demo_execution_seq", 0)) + 1
    st.session_state["demo_execution_seq"] = seq
    if execution.is_reset:
        st.session_state.pop("demo_active_scenario", None)
        st.session_state["demo_last_event"] = (
            "Scenario reset; restored normal simulated conditions and cleared blockages."
        )
    else:
        st.session_state["demo_active_scenario"] = execution.scenario_id
        st.session_state["demo_last_event"] = (
            f"{execution.label} ({action_kind}): {execution.what_changed}"
        )

    st.session_state["demo_scenario_context"] = {
        "scenario_id": execution.scenario_id,
        "label": execution.label,
        "stage": execution.stage,
        "total_stages": execution.total_stages,
        "what_changed": execution.what_changed,
        "affected_locations": execution.affected_locations,
        "affected_sensors": execution.affected_sensors,
        "blocked_exits": execution.blocked_exits,
        "blocked_passages": execution.blocked_passages,
        "accepted_count": execution.accepted_count,
        "rejected_readings": execution.rejected_readings,
        "previous_route": dict(previous_route) if previous_route else None,
        "is_reset": execution.is_reset,
    }


def _describe_route_transition(
    previous_route: Mapping[str, object] | None,
    route_result: HazardAwareRoute | None,
) -> str:
    """Summarize how evacuation routing responded after a scenario execution."""
    if route_result is None:
        return "Route calculation is currently unavailable."

    current_desc = (
        f"{route_result.selected_exit} ({' → '.join(route_result.route_nodes)}, "
        f"cost {route_result.total_cost:.2f})"
        if route_result.available and route_result.total_cost is not None
        else f"NO SAFE ROUTE AVAILABLE from {route_result.start_location}"
    )
    if not previous_route:
        return f"Computed evacuation route: {current_desc}."

    prev_avail = bool(previous_route.get("available"))
    prev_exit = previous_route.get("selected_exit")
    prev_nodes = tuple(previous_route.get("route_nodes") or ())
    prev_origin = previous_route.get("start_location")

    if prev_origin != route_result.start_location:
        return f"From origin {route_result.start_location}: {current_desc}."
    if prev_avail and not route_result.available:
        return (
            f"Route degraded from {prev_exit} ({' → '.join(prev_nodes)}) to "
            f"NO SAFE ROUTE AVAILABLE."
        )
    if not prev_avail and route_result.available:
        return f"Route recovered from NO SAFE ROUTE to {current_desc}."
    if not prev_avail and not route_result.available:
        return f"NO SAFE ROUTE AVAILABLE remains active from {route_result.start_location}."
    if prev_exit != route_result.selected_exit:
        return f"Rerouted from {prev_exit} to alternative exit {current_desc}."
    if prev_nodes != route_result.route_nodes:
        return f"Path adjusted to {current_desc}."
    return f"Maintained route via {current_desc}."


def render_scenario_demonstration_centre(
    graph: nx.Graph,
    sensor_registry: Mapping[str, str],
    database_path: Path,
    mode: OperatingMode,
) -> tuple[
    tuple[str, ...],
    tuple[tuple[str, str], ...],
    dict[str, dict[str, object]],
    Any,
]:
    """Render the Scenario Demonstration Centre and return active scenario overrides + feedback slot."""
    with st.container(border=True):
        st.header("Scenario demonstration centre")
        st.caption(
            "SIMULATION ONLY — Execute repeatable emergency workflows through the "
            "live validation, SQLite, intelligence, and routing pipeline. Simulated "
            "scenarios never write to HARDWARE data and do not prove real-world fire safety."
        )
        if mode != "SIMULATION":
            st.info(
                f"Scenario execution is disabled in {mode} mode to guarantee strict "
                "source isolation. Switch Operating mode to SIMULATION to run demonstrations."
            )
            return (
                (),
                (),
                {},
                None,
            )

        unavailable_sensor_ids = tuple(
            st.session_state.get("scenario_unavailable_sensor_ids", ())
        )
        rejected_readings = tuple(
            st.session_state.get("scenario_rejected_readings", ())
        )
        reading_overrides = dict(
            st.session_state.get("scenario_reading_overrides", {})
        )
        active_demo_id = st.session_state.get("demo_active_scenario")
        context = st.session_state.get("demo_scenario_context")
        if active_demo_id and not database_path.exists():
            _clear_demo_state()
            active_demo_id = None
            context = None

        status_slot = st.empty()

        monitored_locations = sorted(set(sensor_registry.values()))
        exits = sorted(exit_info["id"] for exit_info in get_emergency_exits(graph))
        passages = [passage["id"] for passage in get_passages(graph)]
        blockage_choices = [*exits, *passages]

        sel_col, param_col = st.columns([1.3, 1.2])
        selected_demo: DemoScenarioId = sel_col.selectbox(
            "Demonstration scenario",
            options=list(DEMO_SCENARIO_ORDER),
            format_func=DEMO_SCENARIO_LABELS.get,
            key="demo_scenario_choice",
        )
        sel_col.caption(DEMO_SCENARIO_DESCRIPTIONS[selected_demo])

        demo_target: str | None = None
        demo_blockage: str | None = None
        demo_failure_mode: SimulationScenario = "frozen_sensor"
        demo_combined_preset = "critical_no_route"

        with param_col:
            if selected_demo == "normal_operation":
                st.caption(
                    f"Target: all {len(sensor_registry)} monitored sensors · "
                    "Clears all scenario blockages and restores baseline routing."
                )
            elif selected_demo in {"smoke_hazard", "escalating_emergency"}:
                default_loc = (
                    "C-N"
                    if selected_demo == "escalating_emergency" and "C-N" in monitored_locations
                    else ("R01" if "R01" in monitored_locations else monitored_locations[0])
                )
                target_key = f"demo_target_{selected_demo}"
                if st.session_state.get(target_key) not in monitored_locations:
                    st.session_state[target_key] = default_loc
                demo_target = st.selectbox(
                    "Target room / corridor",
                    options=monitored_locations,
                    format_func=lambda loc: (
                        f"{graph.nodes[loc].get('name', loc)} · {loc}"
                    ),
                    key=target_key,
                )
                if selected_demo == "escalating_emergency":
                    st.caption(
                        "Progression: Stage 1 (Moderate) → Stage 2 (Worsening) → "
                        "Stage 3 (Critical HIGH)."
                    )
            elif selected_demo == "blocked_exit":
                default_block = "EXIT-N" if "EXIT-N" in blockage_choices else blockage_choices[0]
                if st.session_state.get("demo_blockage_target") not in blockage_choices:
                    st.session_state["demo_blockage_target"] = default_block
                demo_blockage = st.selectbox(
                    "Exit or passage to block",
                    options=blockage_choices,
                    format_func=lambda item: (
                        f"Exit {item} ({graph.nodes[item].get('name', item)})"
                        if item in graph
                        else f"Passage {item}"
                    ),
                    key="demo_blockage_target",
                )
            elif selected_demo == "sensor_failure":
                demo_failure_mode = st.selectbox(
                    "Failure mechanism",
                    options=list(_SENSOR_FAILURE_MODES),
                    format_func=_SENSOR_FAILURE_MODES.get,
                    key="demo_failure_mode",
                )
                default_fail_loc = (
                    "R04" if "R04" in monitored_locations else monitored_locations[0]
                )
                if st.session_state.get("demo_failure_target") not in monitored_locations:
                    st.session_state["demo_failure_target"] = default_fail_loc
                demo_target = st.selectbox(
                    "Affected sensor location",
                    options=monitored_locations,
                    format_func=lambda loc: (
                        f"{graph.nodes[loc].get('name', loc)} · {loc}"
                    ),
                    key="demo_failure_target",
                )
            elif selected_demo == "combined_emergency":
                demo_combined_preset = st.selectbox(
                    "Combined emergency configuration",
                    options=list(_COMBINED_PRESETS),
                    format_func=_COMBINED_PRESETS.get,
                    key="demo_combined_preset",
                )

        btn_cols = st.columns(3)
        start_clicked = btn_cols[0].button(
            "Start scenario",
            key="demo_start_scenario",
            type="primary",
            width="stretch",
        )
        reset_clicked = btn_cols[1].button(
            "Reset scenario",
            key="demo_reset_scenario",
            width="stretch",
        )
        restore_clicked = btn_cols[2].button(
            "Restore normal conditions",
            key="demo_restore_normal",
            width="stretch",
        )

        previous_route = st.session_state.get("_last_route_snapshot")
        if start_clicked or reset_clicked or restore_clicked:
            try:
                if reset_clicked or restore_clicked:
                    execution = execute_demo_scenario(
                        database_path,
                        graph,
                        sensor_registry,
                        "normal_operation",
                        step=st.session_state.get("simulation_step", 1),
                    )
                    execution = DemoExecutionResult(
                        scenario_id=execution.scenario_id,
                        label=execution.label,
                        stage=1,
                        total_stages=1,
                        what_changed=(
                            "Reset active demonstration scenario, cleared scenario blockages, "
                            "and restored baseline simulated readings."
                            if reset_clicked
                            else execution.what_changed
                        ),
                        affected_locations=execution.affected_locations,
                        affected_sensors=execution.affected_sensors,
                        blocked_exits=(),
                        blocked_passages=(),
                        recommended_origin=execution.recommended_origin,
                        accepted_count=execution.accepted_count,
                        rejected_readings=execution.rejected_readings,
                        unavailable_sensor_ids=execution.unavailable_sensor_ids,
                        reading_overrides=execution.reading_overrides,
                        underlying_scenario="normal",
                        history_overrides={},
                        is_reset=reset_clicked,
                    )
                    action_kind = "reset" if reset_clicked else "restore"
                else:
                    execution = execute_demo_scenario(
                        database_path,
                        graph,
                        sensor_registry,
                        selected_demo,
                        step=st.session_state.get("simulation_step", 1),
                        stage=1,
                        target_location=demo_target,
                        blockage_target=demo_blockage,
                        failure_mode=demo_failure_mode,
                        combined_preset=demo_combined_preset,
                    )
                    action_kind = "started"
            except ValueError as error:
                st.error(f"Could not execute scenario: {error}")
            except (OSError, sqlite3.Error) as error:
                st.error(
                    "Could not execute the simulated scenario because the SQLite "
                    f"database is unavailable: {error}"
                )
            else:
                _apply_demo_execution_to_session(
                    execution,
                    previous_route,
                    action_kind=action_kind,
                )
                unavailable_sensor_ids = execution.unavailable_sensor_ids
                rejected_readings = execution.rejected_readings
                reading_overrides = dict(execution.reading_overrides)

        active_demo_id = st.session_state.get("demo_active_scenario")
        context = st.session_state.get("demo_scenario_context")
        if active_demo_id == "escalating_emergency" and isinstance(context, Mapping):
            progress_slot = st.empty()
            current_stage = int(context.get("stage", 1))
            total_stages = len(_ESCALATION_STAGE_STEPS)
            advance_clicked = st.button(
                "Advance escalation stage",
                key="demo_advance_stage",
                disabled=current_stage >= total_stages,
            )
            if advance_clicked and current_stage < total_stages:
                next_stage = current_stage + 1
                escalate_target = (
                    context["affected_locations"][0]
                    if context.get("affected_locations")
                    else demo_target
                )
                try:
                    execution = execute_demo_scenario(
                        database_path,
                        graph,
                        sensor_registry,
                        "escalating_emergency",
                        step=st.session_state.get("simulation_step", 1),
                        stage=next_stage,
                        target_location=escalate_target,
                    )
                except (ValueError, OSError, sqlite3.Error) as error:
                    st.error(f"Could not advance escalation stage: {error}")
                else:
                    _apply_demo_execution_to_session(
                        execution,
                        previous_route,
                        action_kind=f"stage {next_stage}",
                    )
                    unavailable_sensor_ids = execution.unavailable_sensor_ids
                    rejected_readings = execution.rejected_readings
                    reading_overrides = dict(execution.reading_overrides)
                    context = st.session_state.get("demo_scenario_context")
                    current_stage = next_stage
            progress_slot.progress(
                current_stage / total_stages,
                text=_ESCALATION_STAGE_NAMES[current_stage - 1],
            )

        active_demo_id = st.session_state.get("demo_active_scenario")
        context = st.session_state.get("demo_scenario_context")
        if active_demo_id in DEMO_SCENARIO_LABELS:
            stage_note = ""
            if isinstance(context, Mapping) and int(context.get("total_stages", 1)) > 1:
                stage_idx = int(context.get("stage", 1))
                stage_note = f" · {_ESCALATION_STAGE_NAMES[stage_idx - 1]}"
            status_slot.markdown(
                f'<div class="se-demo-status se-demo-status-active">'
                f'<span>ACTIVE SIMULATION</span>'
                f'<strong>{DEMO_SCENARIO_LABELS[active_demo_id]}{stage_note}</strong>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            status_slot.markdown(
                '<div class="se-demo-status se-demo-status-idle">'
                '<span>DEMONSTRATION STATUS</span>'
                '<strong>IDLE — Select a scenario below and click Start scenario</strong>'
                '</div>',
                unsafe_allow_html=True,
            )

        feedback_container = st.container()
    return unavailable_sensor_ids, rejected_readings, reading_overrides, feedback_container


def render_demo_feedback(
    feedback_container: Any,
    intelligence_outputs: list[IntelligenceOutput],
    route_result: HazardAwareRoute | None,
) -> None:
    """Populate the Scenario Demonstration Centre with grounded 5-question feedback."""
    if feedback_container is None:
        return
    context = st.session_state.get("demo_scenario_context")
    if not isinstance(context, Mapping):
        return

    with feedback_container:
        affected_locs = set(context.get("affected_locations") or ())
        affected_sensors = set(context.get("affected_sensors") or ())
        blocked_exits = tuple(context.get("blocked_exits") or ())
        blocked_passages = tuple(context.get("blocked_passages") or ())
        is_reset = bool(context.get("is_reset"))

        relevant_outputs = [
            output
            for output in intelligence_outputs
            if output.location_id in affected_locs or output.sensor_id in affected_sensors
        ]
        if not relevant_outputs:
            relevant_outputs = intelligence_outputs

        intelligence_bits: list[str] = []
        for output in relevant_outputs[:4]:
            trust_note = (
                output.sensor_reliability.status
                if output.data_available
                else "UNAVAILABLE"
            )
            anomaly_note = (
                f", Anomaly={output.anomaly_status}"
                if output.anomaly_status == "ANOMALOUS"
                else ""
            )
            intelligence_bits.append(
                f"{output.location_id} ({output.sensor_id}): "
                f"Hazard={output.hazard_level}, Reliability={trust_note}{anomaly_note}"
            )
        if len(relevant_outputs) > 4:
            intelligence_bits.append(
                f"+ {len(relevant_outputs) - 4} additional monitored sensors evaluated"
            )
        intelligence_summary = " | ".join(intelligence_bits) or "No intelligence outputs."

        affected_items = [
            *tuple(context.get("affected_locations") or ()),
            *blocked_exits,
            *blocked_passages,
        ]
        sensor_label = (
            f" (Sensors: {', '.join(context.get('affected_sensors') or ())})"
            if context.get("affected_sensors")
            else ""
        )
        affected_summary = (", ".join(dict.fromkeys(affected_items)) or "All monitored locations") + sensor_label

        route_impact = _describe_route_transition(
            context.get("previous_route"),
            route_result,
        )

        rationale_parts: list[str] = []
        if route_result is not None:
            if route_result.blocked_locations:
                rationale_parts.append(
                    "Blocked locations: "
                    + "; ".join(
                        f"{loc} ({reason})"
                        for loc, reason in sorted(route_result.blocked_locations.items())
                    )
                )
            if route_result.avoided_exits:
                rationale_parts.append(
                    "Avoided exits: "
                    + "; ".join(
                        f"{ex} ({reason})"
                        for ex, reason in sorted(route_result.avoided_exits.items())
                    )
                )
            if route_result.blocked_passages:
                rationale_parts.append(
                    "Blocked passages: "
                    + "; ".join(
                        f"{psg} ({reason})"
                        for psg, reason in sorted(route_result.blocked_passages.items())
                    )
                )
            rationale_parts.append(route_result.explanation)
        decision_rationale = " ".join(rationale_parts) or "Awaiting route evaluation."

        # Concise outcome banner
        if route_result is not None and not route_result.available:
            st.error(
                f"Scenario outcome (SIMULATED): NO SAFE ROUTE AVAILABLE from "
                f"{route_result.start_location}. Immediate shelter-in-place / external "
                "intervention required."
            )
        elif is_reset or context.get("scenario_id") == "normal_operation":
            st.success(
                f"Scenario outcome (SIMULATED): Normal building operation active — "
                f"route to {route_result.selected_exit if route_result else 'exit'} available."
            )
        else:
            st.warning(
                f"Scenario outcome (SIMULATED): {context.get('label')} active — "
                f"{route_impact}"
            )

        st.markdown(
            dedent(f"""
            <div class="se-demo-feedback">
              <div class="se-demo-fb-title">Demonstration Feedback (Grounded Runtime State)</div>
              <div class="se-demo-fb-grid">
                <div><span>1. What changed</span><p>{html.escape(str(context.get('what_changed', '')))}</p></div>
                <div><span>2. Affected room / sensor / exit</span><p>{html.escape(affected_summary)}</p></div>
                <div><span>3. Intelligence identification</span><p>{html.escape(intelligence_summary)}</p></div>
                <div><span>4. Evacuation route impact</span><p>{html.escape(route_impact)}</p></div>
                <div class="se-demo-fb-wide"><span>5. Decision rationale</span><p>{html.escape(decision_rationale)}</p></div>
              </div>
            </div>
            """).strip(),
            unsafe_allow_html=True,
        )


def summarize_sensor_states(
    intelligence_outputs: list[IntelligenceOutput],
) -> dict[str, set[str]]:
    """Categorize monitored locations by data availability, trust, and hazard."""
    current_valid: set[str] = set()
    active_hazards: set[str] = set()
    stale: set[str] = set()
    unreliable_other: set[str] = set()
    no_current_data: set[str] = set()
    conservative_hazards: set[str] = set()

    for output in intelligence_outputs:
        trusted = (
            output.data_available
            and output.sensor_reliability.status == "RELIABLE"
        )
        if trusted:
            current_valid.add(output.location_id)
            if output.hazard_level in {"MEDIUM", "HIGH"}:
                active_hazards.add(output.location_id)
        else:
            if output.hazard_level in {"MEDIUM", "HIGH"}:
                conservative_hazards.add(output.location_id)
            if not output.data_available or output.sensor_reliability.status == "UNAVAILABLE":
                no_current_data.add(output.location_id)
            elif any(
                "Reading is stale" in issue
                for issue in output.sensor_reliability.issues
            ):
                stale.add(output.location_id)
            else:
                unreliable_other.add(output.location_id)

    return {
        "current_valid": current_valid,
        "active_hazards": active_hazards,
        "stale": stale,
        "unreliable_other": unreliable_other,
        "no_current_data": no_current_data,
        "conservative_hazards": conservative_hazards,
    }


def current_dashboard_route(
    graph: nx.Graph,
    intelligence_outputs: list[IntelligenceOutput],
) -> tuple[nx.Graph, HazardAwareRoute | None]:
    """Resolve the current session blockages and route without rendering widgets."""
    exits = sorted(
        exit_info["id"] for exit_info in get_emergency_exits(graph)
    )
    passages = [passage["id"] for passage in get_passages(graph)]
    blocked_exits = [
        exit_id
        for exit_id in st.session_state.get("runtime_blocked_exits", ())
        if exit_id in exits
    ]
    blocked_passages = [
        passage_id
        for passage_id in st.session_state.get("runtime_blocked_passages", ())
        if passage_id in passages
    ]
    try:
        runtime_graph = apply_runtime_blockages(
            graph,
            blocked_exits=blocked_exits,
            blocked_passages=blocked_passages,
        )
    except ValueError:
        return graph, None
    locations = sorted(runtime_graph.nodes)
    preferred_start = "R01" if "R01" in runtime_graph else locations[0]
    start = st.session_state.get("route_start_location")
    if not isinstance(start, str) or start not in runtime_graph:
        start = preferred_start
    try:
        return (
            runtime_graph,
            find_hazard_aware_route(runtime_graph, start, intelligence_outputs),
        )
    except ValueError:
        return runtime_graph, None


def render_location_inspector(
    graph: nx.Graph,
    intelligence_outputs: list[IntelligenceOutput],
    latest_readings: Mapping[str, Mapping[str, object]],
    route_result: HazardAwareRoute | None,
) -> None:
    """Display grounded room-level telemetry, intelligence, and route status."""
    node_ids = sorted(graph.nodes)
    default_node = (
        st.session_state.get("route_start_location")
        if st.session_state.get("route_start_location") in graph
        else ("R01" if "R01" in graph else node_ids[0])
    )
    if st.session_state.get("inspect_location_id") not in graph:
        st.session_state["inspect_location_id"] = default_node
    selected_id = st.selectbox(
        "Inspect room / location",
        options=node_ids,
        format_func=lambda nid: f"{graph.nodes[nid].get('name', nid)} · {nid}",
        key="inspect_location_id",
    )
    meta = graph.nodes[selected_id]
    neighbors = sorted(graph.neighbors(selected_id))
    sensor_ids = _sensor_ids_for_node(meta)
    outputs_by_loc = [o for o in intelligence_outputs if o.location_id == selected_id]

    route_role = "Traversable"
    if route_result is not None:
        if selected_id in route_result.blocked_locations:
            route_role = f"Blocked ({route_result.blocked_locations[selected_id]})"
        elif selected_id in route_result.avoided_exits:
            route_role = f"Avoided exit ({route_result.avoided_exits[selected_id]})"
        elif route_result.available and selected_id in route_result.route_nodes:
            if selected_id == route_result.start_location:
                route_role = "Active evacuation origin"
            elif selected_id == route_result.selected_exit:
                route_role = "Selected evacuation exit"
            else:
                route_role = "On active evacuation route"
        elif selected_id in route_result.unassessed_locations:
            route_role = "Unmonitored (unassessed, traversable)"

    with st.expander(f"Location inspector · {meta.get('name', selected_id)} ({selected_id})", expanded=True):
        st.caption(
            f"Type: {str(meta.get('type', 'unknown')).replace('_', ' ').title()} · "
            f"Connections: {', '.join(neighbors) or 'None'} · "
            f"Assigned sensors: {', '.join(sensor_ids) or 'None'}"
        )
        if not outputs_by_loc:
            st.markdown(
                f'<div class="se-inspector-card">'
                f'<div class="se-inspector-row"><span>Evacuation routing status</span><strong>{html.escape(route_role)}</strong></div>'
                f'<div class="se-inspector-note">Unmonitored space — no environmental sensor is installed; traversable unless marked unsafe.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        for out in outputs_by_loc:
            reading = latest_readings.get(out.sensor_id)
            if reading is not None and out.data_available:
                readings_html = (
                    f'<div class="se-inspector-readings">'
                    f'<span>Smoke: <b>{reading["smoke"]:g}</b></span>'
                    f'<span>Air quality: <b>{reading["air_quality"]:g}</b></span>'
                    f'<span>Temp: <b>{reading["temperature"]:g} °C</b></span>'
                    f'<span>Humidity: <b>{reading["humidity"]:g}%</b></span>'
                    f'</div>'
                )
            else:
                readings_html = (
                    '<div class="se-inspector-readings se-inspector-unavailable">'
                    'Current reading unavailable (superseded historical records are not treated as current).'
                    '</div>'
                )
            score_text = f" (score {out.anomaly_score:.3f})" if out.anomaly_score is not None else ""
            rel_issues = (
                f" — {'; '.join(out.sensor_reliability.issues)}"
                if out.sensor_reliability.issues
                else ""
            )
            st.markdown(
                dedent(f"""
                <div class="se-inspector-card">
                  <div class="se-inspector-head">
                    <strong>Sensor {html.escape(out.sensor_id)}</strong>
                    <span>{html.escape(route_role)}</span>
                  </div>
                  {readings_html}
                  <div class="se-inspector-grid">
                    <div><span>Hazard classification</span><strong>{html.escape(out.hazard_level)}</strong><small>{html.escape(out.hazard_reason)}</small></div>
                    <div><span>Anomaly status</span><strong>{html.escape(out.anomaly_status + score_text)}</strong><small>{html.escape(out.anomaly_reason)}</small></div>
                    <div><span>Sensor reliability</span><strong>{html.escape(out.sensor_reliability.status)}</strong><small>{html.escape(rel_issues.lstrip(' —') or 'All validity, range, freshness, and freeze checks passed.')}</small></div>
                  </div>
                </div>
                """).strip(),
                unsafe_allow_html=True,
            )


def render_environmental_monitoring(
    database_path: Path,
    sensor_registry: Mapping[str, str],
    display_readings: Mapping[str, Mapping[str, object]],
    reading_overrides: Mapping[str, Mapping[str, object]],
    source: DataSource,
    theme: str,
) -> None:
    """Render Plotly environmental time-series and room-wise comparison charts."""
    st.header("Environmental monitoring")
    st.caption(
        "Time-series trends and threshold reference lines from stored "
        f"{source} readings (experimental demonstration units; not calibrated)."
    )
    palette = _THEME_TOKENS.get(theme, _THEME_TOKENS["Dark"])
    try:
        all_readings = load_sensor_readings(database_path, source=source)
    except (OSError, sqlite3.Error) as error:
        st.error(f"Could not load environmental history from SQLite: {error}")
        return

    if reading_overrides and source == "SIMULATION":
        all_readings = [*all_readings, *reading_overrides.values()]

    if not all_readings:
        st.info("No stored environmental readings are available yet for this source.")
        return

    filter_col1, filter_col2 = st.columns([1, 3.8])
    time_window = filter_col1.selectbox(
        "Time range",
        options=["All stored readings", "Last 15 minutes", "Last 1 hour", "Last 24 hours"],
        key="env_time_window",
    )
    sensor_options = sorted(sensor_registry)
    selected_sensors = filter_col2.multiselect(
        "Filter sensors / rooms",
        options=sensor_options,
        default=sensor_options,
        format_func=lambda sid: f"{sid} · {sensor_registry[sid]}",
        key="env_sensor_filter",
    )
    active_sensors = set(selected_sensors) if selected_sensors else set(sensor_options)

    now_utc = datetime.now(timezone.utc)
    cutoff_map = {
        "Last 15 minutes": now_utc - timedelta(minutes=15),
        "Last 1 hour": now_utc - timedelta(hours=1),
        "Last 24 hours": now_utc - timedelta(hours=24),
    }
    cutoff = cutoff_map.get(time_window)

    filtered_rows: list[dict[str, object]] = []
    for row in all_readings:
        if row["sensor_id"] not in active_sensors:
            continue
        parsed_ts = datetime.fromisoformat(str(row["timestamp"])).astimezone(timezone.utc)
        if cutoff is not None and parsed_ts < cutoff:
            continue
        filtered_rows.append(
            {
                **row,
                "label": f"{row['sensor_id']} ({row['room_id']})",
                "parsed_ts": parsed_ts,
            }
        )

    if not filtered_rows:
        st.info(
            f"No {source} readings found in '{time_window}'. "
            "Select 'All stored readings' or trigger new readings to view trends."
        )
    else:
        df = pd.DataFrame(filtered_rows).sort_values("parsed_ts")
        series_palette = _CHART_SERIES_COLORS.get(theme, _CHART_SERIES_COLORS["Dark"])
        grid_color = _hex_to_rgba(palette["border"], 0.65)
        anno_bg = _hex_to_rgba(palette["surface"], 0.90)
        metrics_spec = (
            ("smoke", "Smoke (demo units)", "smoke_medium", "smoke_high"),
            ("air_quality", "Air quality (demo units)", "air_quality_medium", "air_quality_high"),
            ("temperature", "Temperature (°C demo)", "temperature_medium", "temperature_high"),
            ("humidity", "Humidity (%)", None, None),
        )
        col_left, col_right = st.columns(2)
        for idx, (field, title, med_key, high_key) in enumerate(metrics_spec):
            fig = go.Figure()
            for trace_idx, (label, group) in enumerate(df.groupby("label", sort=True)):
                trace_color = series_palette[trace_idx % len(series_palette)]
                fig.add_trace(
                    go.Scatter(
                        x=group["parsed_ts"],
                        y=group[field],
                        mode="lines+markers",
                        name=str(label),
                        line={"color": trace_color, "width": 2},
                        marker={"color": trace_color, "size": 5},
                        hovertemplate=(
                            f"<b>{label}</b><br>Time: %{{x|%Y-%m-%d %H:%M:%S UTC}}<br>"
                            f"{title}: %{{y:.2f}}<extra></extra>"
                        ),
                    )
                )
            if med_key is not None:
                fig.add_hline(
                    y=HAZARD_THRESHOLDS[med_key],
                    line_dash="dot",
                    line_color=palette["warning"],
                    annotation_text=f"Medium ({HAZARD_THRESHOLDS[med_key]:g})",
                    annotation_position="top right",
                    annotation_bgcolor=anno_bg,
                    annotation_borderpad=2,
                    annotation_font={"color": palette["warning"], "size": 10},
                )
            if high_key is not None:
                fig.add_hline(
                    y=HAZARD_THRESHOLDS[high_key],
                    line_dash="dash",
                    line_color=palette["critical"],
                    annotation_text=f"High ({HAZARD_THRESHOLDS[high_key]:g})",
                    annotation_position="top right",
                    annotation_bgcolor=anno_bg,
                    annotation_borderpad=2,
                    annotation_font={"color": palette["critical"], "size": 10},
                )
            fig.update_layout(
                title={
                    "text": title,
                    "x": 0.01,
                    "xanchor": "left",
                    "y": 0.97,
                    "yanchor": "top",
                    "font": {"size": 14, "color": palette["text"]},
                },
                height=400,
                margin={"l": 60, "r": 18, "t": 48, "b": 118},
                plot_bgcolor=palette["background"],
                paper_bgcolor=palette["surface"],
                font={"color": palette["text"], "size": 11, "family": "Inter, Segoe UI, system-ui, sans-serif"},
                hoverlabel={
                    "bgcolor": palette["surface_elevated"],
                    "bordercolor": palette["border"],
                    "font": {"color": palette["text"], "size": 12},
                },
                xaxis={
                    "title": {"text": "Time (UTC)", "standoff": 10},
                    "tickformat": "%m-%d %H:%M",
                    "nticks": 5,
                    "automargin": True,
                    "gridcolor": grid_color,
                    "zeroline": False,
                },
                yaxis={
                    "title": title,
                    "automargin": True,
                    "gridcolor": grid_color,
                    "zeroline": False,
                },
                legend={
                    "orientation": "h",
                    "yanchor": "top",
                    "y": -0.26,
                    "xanchor": "left",
                    "x": 0,
                    "font": {"size": 10},
                },
            )
            target_col = col_left if idx % 2 == 0 else col_right
            target_col.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                config={"displaylogo": False},
                key=f"env_chart_{field}",
            )

    # Room-wise current comparison across monitored locations
    if display_readings:
        comp_rows = [
            {
                "Room": f"{reading['room_id']} ({sid})",
                "Smoke": float(reading["smoke"]),
                "Air quality": float(reading["air_quality"]),
                "Temperature": float(reading["temperature"]),
                "Humidity": float(reading["humidity"]),
            }
            for sid, reading in sorted(display_readings.items())
            if sid in active_sensors
        ]
        if comp_rows:
            comp_df = pd.DataFrame(comp_rows)
            grid_color = _hex_to_rgba(palette["border"], 0.65)
            comp_fig = go.Figure()
            for field, color in (
                ("Smoke", "#64748B" if theme == "Light" else "#94A3B8"),
                ("Air quality", palette["nav"]),
                ("Temperature", palette["warning"]),
                ("Humidity", palette["primary"] if theme == "Light" else palette["primary_hover"]),
            ):
                comp_fig.add_trace(
                    go.Bar(
                        x=comp_df["Room"],
                        y=comp_df[field],
                        name=field,
                        marker_color=color,
                        hovertemplate=f"<b>%{{x}}</b><br>{field}: %{{y:.2f}} demo units<extra></extra>",
                    )
                )
            comp_fig.update_layout(
                title={
                    "text": "Latest reading comparison by room (demo units)",
                    "x": 0.01,
                    "xanchor": "left",
                    "y": 0.97,
                    "yanchor": "top",
                    "font": {"size": 14, "color": palette["text"]},
                },
                barmode="group",
                height=370,
                margin={"l": 60, "r": 18, "t": 48, "b": 104},
                plot_bgcolor=palette["background"],
                paper_bgcolor=palette["surface"],
                font={"color": palette["text"], "size": 11, "family": "Inter, Segoe UI, system-ui, sans-serif"},
                hoverlabel={
                    "bgcolor": palette["surface_elevated"],
                    "bordercolor": palette["border"],
                    "font": {"color": palette["text"], "size": 12},
                },
                xaxis={"automargin": True, "tickangle": -15, "zeroline": False},
                yaxis={
                    "title": "Value (demo units)",
                    "automargin": True,
                    "gridcolor": grid_color,
                    "zeroline": False,
                },
                legend={
                    "orientation": "h",
                    "yanchor": "top",
                    "y": -0.26,
                    "xanchor": "left",
                    "x": 0,
                    "font": {"size": 10},
                },
            )
            st.plotly_chart(
                comp_fig,
                width="stretch",
                theme=None,
                config={"displaylogo": False},
                key="env_room_comparison",
            )


def render_routing_dashboard(
    graph: nx.Graph | None,
    intelligence_outputs: list[IntelligenceOutput],
    precomputed_route: HazardAwareRoute | None = None,
) -> HazardAwareRoute | None:
    """Recalculate route guidance from the current intelligence on each run."""
    st.markdown('<div class="se-evac-panel"></div>', unsafe_allow_html=True)
    st.header("Evacuation guidance")
    st.caption(
        "Routes use current sensor intelligence and schematic demonstration "
        "costs (not travel-time estimates or certified life-safety guidance)."
    )
    if graph is None:
        st.info("Routing is unavailable until a valid building model is loaded.")
        return None

    exit_options = sorted(
        exit_info["id"] for exit_info in get_emergency_exits(graph)
    )
    passage_options = [passage["id"] for passage in get_passages(graph)]
    st.session_state.setdefault("runtime_blocked_exits", [])
    st.session_state.setdefault("runtime_blocked_passages", [])
    st.session_state["runtime_blocked_exits"] = [
        exit_id
        for exit_id in st.session_state["runtime_blocked_exits"]
        if exit_id in exit_options
    ]
    st.session_state["runtime_blocked_passages"] = [
        passage_id
        for passage_id in st.session_state["runtime_blocked_passages"]
        if passage_id in passage_options
    ]

    blocked_exits = st.multiselect(
        "Block emergency exits (runtime)",
        options=exit_options,
        key="runtime_blocked_exits",
    )
    blocked_passages = st.multiselect(
        "Block passages (runtime)",
        options=passage_options,
        key="runtime_blocked_passages",
    )
    st.button(
        "Reset runtime blockages",
        key="reset_runtime_blockages",
        on_click=_reset_runtime_blockages,
        width="stretch",
    )

    try:
        runtime_graph = apply_runtime_blockages(
            graph,
            blocked_exits=blocked_exits,
            blocked_passages=blocked_passages,
        )
    except ValueError as error:
        st.error(f"Could not apply runtime blockages: {error}")
        return None

    location_ids = sorted(runtime_graph.nodes)
    preferred_start = "R01" if "R01" in runtime_graph else location_ids[0]
    if st.session_state.get("route_start_location") not in location_ids:
        st.session_state["route_start_location"] = preferred_start
    selected_start = st.selectbox(
        "Starting room/location",
        options=location_ids,
        format_func=lambda node_id: (
            f"{runtime_graph.nodes[node_id].get('name', node_id)} · {node_id}"
        ),
        key="route_start_location",
    )
    if precomputed_route is not None:
        result = precomputed_route
    else:
        try:
            result = find_hazard_aware_route(
                runtime_graph,
                selected_start,
                intelligence_outputs,
            )
        except ValueError as error:
            st.error(f"Could not calculate a route: {error}")
            return None

    if result.available:
        st.success(f"SAFE ROUTE AVAILABLE · Recommended exit: {result.selected_exit}")
        route_column, cost_column = st.columns(2)
        route_column.write(f"Origin: **{result.start_location}**")
        route_column.write(" → ".join(result.route_nodes))
        cost_column.metric(
            "Demonstration route cost",
            f"{result.total_cost:.2f}" if result.total_cost is not None else "Unavailable",
        )
        st.write(result.explanation)

        # Compute alternative route by temporarily excluding the primary selected exit.
        if result.selected_exit is not None:
            try:
                alt_graph = apply_runtime_blockages(
                    runtime_graph,
                    blocked_exits=[result.selected_exit],
                )
                alt_route = find_hazard_aware_route(
                    alt_graph,
                    selected_start,
                    intelligence_outputs,
                )
            except ValueError:
                alt_route = None
            if alt_route is not None and alt_route.available:
                st.info(
                    f"Alternative route (if {result.selected_exit} becomes unavailable): "
                    f"**{alt_route.selected_exit}** (cost {alt_route.total_cost:.2f}) — "
                    + " → ".join(alt_route.route_nodes)
                )
            else:
                st.caption("No alternative exit route is currently available.")
    else:
        st.error(f"NO SAFE ROUTE AVAILABLE (origin: {result.start_location})")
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


def render_command_header(
    mode: OperatingMode,
    source: DataSource,
    palette: Mapping[str, str],
    *,
    building_name: str = "Monitored Building",
    state_summary: Mapping[str, set[str]] | None = None,
    route_result: HazardAwareRoute | None = None,
    last_update: str | None = None,
    sensor_connectivity: str = "Unavailable",
) -> str:
    """Render a compact command-centre header with building identity and live status."""
    if mode == "OFFLINE":
        active_state = "OFFLINE MONITOR"
        state_color = palette["muted"]
    elif route_result is not None and not route_result.available:
        active_state = "NO SAFE ROUTE"
        state_color = palette["critical"]
    elif state_summary and state_summary.get("active_hazards"):
        active_state = "HAZARD DETECTED"
        state_color = palette["warning"]
    elif state_summary and (
        state_summary.get("stale")
        or state_summary.get("unreliable_other")
        or state_summary.get("no_current_data")
    ):
        active_state = "DEGRADED TELEMETRY"
        state_color = palette["warning"]
    else:
        active_state = "NORMAL MONITORING"
        state_color = palette["safe"]
    health_label = (
        "DEGRADED"
        if active_state in {"OFFLINE MONITOR", "NO SAFE ROUTE", "DEGRADED TELEMETRY"}
        else "OPERATIONAL"
    )
    active_hazards = len(state_summary.get("active_hazards", set())) if state_summary else "—"
    return dedent(f"""
        <div class="se-command-header">
          <div>
            <div class="se-brand">SMARTEVAC <span>· EOC</span></div>
            <div class="se-subtitle">Emergency Operations Command Centre · {html.escape(building_name)}</div>
          </div>
          <div class="se-header-status">
            <div><span class="se-label">OPERATING MODE</span><strong>{html.escape(mode)}</strong></div>
            <div><span class="se-label">DATA SOURCE</span><strong>{html.escape(source)}</strong></div>
            <div><span class="se-label">SYSTEM HEALTH</span><strong>{health_label}</strong></div>
            <div><span class="se-label">CONNECTIVITY</span><strong>{html.escape(sensor_connectivity)}</strong></div>
            <div><span class="se-label">ACTIVE HAZARDS</span><strong>{active_hazards}</strong></div>
            <div><span class="se-label">LAST UPDATE</span><strong>{html.escape(last_update or 'Unavailable')}</strong></div>
            <div><span class="se-label">SYSTEM STATE</span><strong style="color:{state_color}">{active_state}</strong></div>
          </div>
        </div>
        """).strip()


def render_operational_kpis(
    sensor_registry: Mapping[str, str],
    intelligence_outputs: list[IntelligenceOutput],
    graph: nx.Graph,
    state_summary: Mapping[str, set[str]],
    route_result: HazardAwareRoute | None,
    palette: Mapping[str, str] | None = None,
) -> None:
    """Render actual current operational metrics in a compact styled 6-card strip."""
    reliable_count = sum(
        output.data_available
        and output.sensor_reliability.status == "RELIABLE"
        for output in intelligence_outputs
    )
    unreliable_count = max(0, len(sensor_registry) - reliable_count)
    active_hazards = len(state_summary["active_hazards"])
    total_exits = len(get_emergency_exits(graph))
    if route_result is not None:
        available_exits = max(0, total_exits - len(route_result.avoided_exits))
    else:
        available_exits = len(
            [
                exit_info
                for exit_info in get_emergency_exits(graph)
                if exit_info.get("available", True)
                and exit_info.get("status") != "blocked"
            ]
        )
    evacuation_state = (
        "NO SAFE ROUTE"
        if route_result is not None and not route_result.available
        else f"EXIT {route_result.selected_exit}"
        if route_result is not None and route_result.available
        else "PENDING"
    )
    colors = palette or _THEME_TOKENS["Dark"]
    cards = (
        ("MONITORED SENSORS", f"{len(sensor_registry)}", "Configured nodes", colors["primary"]),
        (
            "OPERATIONAL SENSORS",
            f"{reliable_count} / {len(sensor_registry)}",
            "Trusted & current",
            colors["safe"] if reliable_count == len(sensor_registry) else colors["warning"],
        ),
        (
            "UNRELIABLE / OFFLINE",
            f"{unreliable_count}",
            "Excluded from safe trust",
            colors["safe"] if unreliable_count == 0 else colors["unreliable"],
        ),
        (
            "ACTIVE HAZARDS",
            f"{active_hazards}",
            "Trusted MEDIUM/HIGH",
            colors["safe"] if active_hazards == 0 else colors["critical"],
        ),
        (
            "AVAILABLE EXITS",
            f"{available_exits} / {total_exits}",
            "Eligible egress points",
            colors["safe"] if available_exits == total_exits else colors["warning"],
        ),
        (
            "EVACUATION GUIDANCE",
            evacuation_state,
            "Current route decision",
            colors["critical"]
            if evacuation_state == "NO SAFE ROUTE"
            else colors["nav"]
            if route_result is not None and route_result.available
            else colors["muted"],
        ),
    )
    kpi_html = "".join(
        f'<div class="se-kpi" style="border-top: 3px solid {accent};">'
        f"<span>{label}</span>"
        f"<strong>{html.escape(value)}</strong>"
        f"<small>{sub}</small>"
        f"</div>"
        for label, value, sub, accent in cards
    )
    st.markdown(f'<div class="se-kpi-strip">{kpi_html}</div>', unsafe_allow_html=True)


def render_intelligence_alerts(
    intelligence_outputs: list[IntelligenceOutput],
) -> None:
    """Render prioritized compact operational alerts beside the digital twin."""
    st.subheader("Live intelligence alerts")
    if not intelligence_outputs:
        st.info("No monitored locations are configured.")
        return
    high = [
        output for output in intelligence_outputs
        if output.data_available
        and output.sensor_reliability.status == "RELIABLE"
        and output.hazard_level == "HIGH"
    ]
    medium = [
        output for output in intelligence_outputs
        if output.data_available
        and output.sensor_reliability.status == "RELIABLE"
        and output.hazard_level == "MEDIUM"
    ]
    warnings = [
        output for output in intelligence_outputs
        if not output.data_available
        or output.sensor_reliability.status != "RELIABLE"
    ]
    anomalies = [
        output for output in intelligence_outputs
        if output.anomaly_status == "ANOMALOUS"
    ]

    if high:
        st.markdown(
            '<div class="se-alert se-alert-critical"><b>HIGH HAZARD</b>'
            + "".join(
                f'<div><span>{output.location_id}</span><small>{output.sensor_id}</small></div>'
                for output in high
            )
            + "</div>",
            unsafe_allow_html=True,
        )
    if medium:
        st.markdown(
            '<div class="se-alert se-alert-warning"><b>MEDIUM HAZARD</b>'
            + "".join(
                f'<div><span>{output.location_id}</span><small>{output.sensor_id}</small></div>'
                for output in medium
            )
            + "</div>",
            unsafe_allow_html=True,
        )
    if warnings:
        st.markdown(
            '<div class="se-alert se-alert-reliability"><b>SENSOR RELIABILITY</b>'
            + "".join(
                f'<div><span>{output.location_id}</span><small>{"; ".join(output.sensor_reliability.issues) or output.sensor_reliability.status}</small></div>'
                for output in warnings
            )
            + "</div>",
            unsafe_allow_html=True,
        )
    if anomalies:
        st.markdown(
            '<div class="se-alert se-alert-info"><b>ANOMALIES</b>'
            + "".join(
                f'<div><span>{output.location_id}</span><small>{output.anomaly_reason}</small></div>'
                for output in anomalies
            )
            + "</div>",
            unsafe_allow_html=True,
        )
    if not (high or medium or warnings or anomalies):
        st.success("No active hazards or sensor warnings.")


def _latest_reading_label(readings: Mapping[str, Mapping[str, object]]) -> str:
    """Return formatted local timestamp of the most recent stored reading."""
    latest: datetime | None = None
    for reading in readings.values():
        ts = reading.get("timestamp")
        if not isinstance(ts, str):
            continue
        try:
            parsed = datetime.fromisoformat(ts).astimezone(timezone.utc)
        except ValueError:
            continue
        if latest is None or parsed > latest:
            latest = parsed
    if latest is None:
        return "No readings"
    return latest.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def record_dashboard_activity(
    readings: Mapping[str, Mapping[str, object]],
    state_summary: Mapping[str, set[str]],
    intelligence_outputs: list[IntelligenceOutput],
    route_result: HazardAwareRoute | None,
    mode: OperatingMode,
    connection_status: str,
) -> list[dict[str, str]]:
    """Track only newly observed session events; never synthesize history."""
    now_label = datetime.now().astimezone().strftime("%H:%M:%S")
    previous = st.session_state.get("_dashboard_activity_state")
    anomalous_locs = tuple(
        sorted(o.location_id for o in intelligence_outputs if o.anomaly_status == "ANOMALOUS")
    )
    degraded_locs = tuple(
        sorted(state_summary["stale"] | state_summary["unreliable_other"] | state_summary["no_current_data"])
    )
    blockages = (
        tuple(sorted(st.session_state.get("runtime_blocked_exits", ()))),
        tuple(sorted(st.session_state.get("runtime_blocked_passages", ()))),
    )
    current = {
        "readings": {
            sensor_id: str(reading.get("timestamp", ""))
            for sensor_id, reading in readings.items()
        },
        "hazards": tuple(sorted(state_summary["active_hazards"])),
        "anomalies": anomalous_locs,
        "degraded": degraded_locs,
        "blockages": blockages,
        "route": (
            route_result.available,
            route_result.route_nodes,
            route_result.selected_exit,
        )
        if route_result is not None
        else None,
        "mode": mode,
        "connection": connection_status,
        "scenario": st.session_state.get("active_scenario"),
        "demo_seq": st.session_state.get("demo_execution_seq", 0),
    }
    if isinstance(previous, dict):
        events = list(st.session_state.get("_dashboard_activity_events", ()))
        if previous.get("hazards") != current["hazards"]:
            if current["hazards"]:
                events.append(
                    {
                        "Timestamp": now_label,
                        "Scope": "Active Session",
                        "Severity": "CRITICAL",
                        "Affected": ", ".join(current["hazards"]),
                        "Description": "Active environmental hazard detected.",
                        "System response": "Updated route exclusions and hazard alerts.",
                    }
                )
            else:
                events.append(
                    {
                        "Timestamp": now_label,
                        "Scope": "Active Session",
                        "Severity": "RECOVERY",
                        "Affected": "All monitored",
                        "Description": "Active trusted hazards cleared.",
                        "System response": "Restored normal hazard-free routing.",
                    }
                )
        if previous.get("anomalies") != current["anomalies"]:
            events.append(
                {
                    "Timestamp": now_label,
                    "Scope": "Active Session",
                    "Severity": "INFO" if not current["anomalies"] else "WARNING",
                    "Affected": ", ".join(current["anomalies"]) or "All monitored",
                    "Description": (
                        "Isolation Forest flagged statistically unusual reading."
                        if current["anomalies"]
                        else "Statistical anomaly flags cleared."
                    ),
                    "System response": "Logged separately without altering route safety.",
                }
            )
        if previous.get("degraded") != current["degraded"]:
            events.append(
                {
                    "Timestamp": now_label,
                    "Scope": "Active Session",
                    "Severity": "WARNING" if current["degraded"] else "RECOVERY",
                    "Affected": ", ".join(current["degraded"]) or "All monitored",
                    "Description": (
                        "Sensor(s) became stale, frozen, unreliable, or unavailable."
                        if current["degraded"]
                        else "All monitored sensors recovered to RELIABLE."
                    ),
                    "System response": (
                        "Excluded untrusted locations conservatively from routing."
                        if current["degraded"]
                        else "Included sensors in active routing."
                    ),
                }
            )
        if previous.get("blockages") != current["blockages"]:
            exits_b, passages_b = blockages
            affected = ", ".join([*exits_b, *passages_b]) or "None"
            events.append(
                {
                    "Timestamp": now_label,
                    "Scope": "Active Session",
                    "Severity": "WARNING" if (exits_b or passages_b) else "RECOVERY",
                    "Affected": affected,
                    "Description": (
                        "Runtime exit/passage blockage applied."
                        if (exits_b or passages_b)
                        else "Runtime exit/passage blockages cleared."
                    ),
                    "System response": "Recalculated evacuation graph.",
                }
            )
        if previous.get("route") != current["route"] and route_result is not None:
            events.append(
                {
                    "Timestamp": now_label,
                    "Scope": "Active Session",
                    "Severity": "INFO" if route_result.available else "CRITICAL",
                    "Affected": route_result.start_location,
                    "Description": (
                        f"Route updated to {route_result.selected_exit}: "
                        + " -> ".join(route_result.route_nodes)
                        if route_result.available
                        else "No safe evacuation route available."
                    ),
                    "System response": (
                        "Exit indicator updated."
                        if route_result.available
                        else "Raised NO_SAFE_ROUTE alert."
                    ),
                }
            )
        if previous.get("mode") != mode or previous.get("connection") != connection_status:
            events.append(
                {
                    "Timestamp": now_label,
                    "Scope": "Active Session",
                    "Severity": "INFO",
                    "Affected": mode,
                    "Description": f"Operating mode / connectivity changed to {mode} ({connection_status}).",
                    "System response": "Switched active data source.",
                }
            )
        if previous.get("demo_seq") != current["demo_seq"]:
            demo_detail = st.session_state.get("demo_last_event")
            if isinstance(demo_detail, str) and demo_detail:
                events.append(
                    {
                        "Timestamp": now_label,
                        "Scope": "Active Session",
                        "Severity": "INFO",
                        "Affected": "Scenario Centre",
                        "Description": demo_detail,
                        "System response": "Executed simulated demonstration step.",
                    }
                )
        elif previous.get("scenario") != current["scenario"]:
            events.append(
                {
                    "Timestamp": now_label,
                    "Scope": "Active Session",
                    "Severity": "INFO",
                    "Affected": "Simulator",
                    "Description": f"Scenario set to {current['scenario'] or 'cleared'}.",
                    "System response": "Validated and ingested scenario readings.",
                }
            )
        st.session_state["_dashboard_activity_events"] = events[-50:]
    else:
        st.session_state["_dashboard_activity_events"] = []
    st.session_state["_dashboard_activity_state"] = current
    return list(st.session_state.get("_dashboard_activity_events", ()))


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _render_dashboard()


@st.fragment(run_every="4s")
def _render_dashboard() -> None:
    st.session_state.setdefault("ui_theme", "Dark")
    theme = st.session_state["ui_theme"]
    if theme not in _THEME_TOKENS:
        theme = "Dark"
        st.session_state["ui_theme"] = theme
    palette = _THEME_TOKENS[theme]
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: {"dark" if theme == "Dark" else "light"};
            --background-color: {palette["background"]};
            --secondary-background-color: {palette["surface"]};
            --text-color: {palette["text"]};
            --primary-color: {palette["primary"]};
            --se-background: {palette["background"]};
            --se-surface: {palette["surface"]};
            --se-surface-2: {palette["surface_secondary"]};
            --se-elevated: {palette["surface_elevated"]};
            --se-border: {palette["border"]};
            --se-text: {palette["text"]};
            --se-muted: {palette["muted"]};
            --se-primary: {palette["primary"]};
            --se-primary-hover: {palette["primary_hover"]};
            --se-primary-contrast: {palette["primary_contrast"]};
            --se-safe: {palette["safe"]};
            --se-warning: {palette["warning"]};
            --se-critical: {palette["critical"]};
            --se-unknown: {palette["unknown"]};
            --se-unreliable: {palette["unreliable"]};
            --se-nav: {palette["nav"]};
            --se-shadow: {palette["shadow"]};
            --se-radius: 10px;
            --se-radius-lg: 12px;
        }}
        html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: var(--se-background);
            color: var(--se-text);
            font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
        }}
        header[data-testid="stHeader"],
        [data-testid="stAppHeader"],
        [data-testid="stToolbar"] {{
            display: none;
        }}
        h1, h2, h3, h4, p, label {{
            color: var(--se-text);
            font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
        }}
        hr {{
            border-color: var(--se-border);
        }}
        [data-testid="stMetricValue"] {{
            color: var(--se-text);
            font-size: 1.65rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }}
        [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {{
            color: var(--se-muted);
        }}
        [data-testid="stButton"] button,
        [data-testid="stFormSubmitButton"] button {{
            background-color: var(--se-surface);
            color: var(--se-text);
            border: 1px solid var(--se-border);
            border-radius: var(--se-radius);
            font-weight: 500;
            transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
        }}
        [data-testid="stButton"] button:hover,
        [data-testid="stFormSubmitButton"] button:hover {{
            background-color: var(--se-surface-2);
            color: var(--se-text);
            border-color: var(--se-primary);
        }}
        [data-testid="stBaseButton-primary"],
        [data-testid="stButton"] button[kind="primary"],
        [data-testid="stFormSubmitButton"] button[kind="primary"] {{
            background-color: var(--se-primary) !important;
            color: var(--se-primary-contrast) !important;
            border-color: var(--se-primary) !important;
            font-weight: 600;
        }}
        [data-testid="stBaseButton-primary"] p,
        [data-testid="stButton"] button[kind="primary"] p,
        [data-testid="stFormSubmitButton"] button[kind="primary"] p {{
            color: var(--se-primary-contrast) !important;
        }}
        [data-testid="stBaseButton-primary"]:hover,
        [data-testid="stButton"] button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {{
            background-color: var(--se-primary-hover) !important;
            border-color: var(--se-primary-hover) !important;
            color: {"#101C20" if theme == "Dark" else "#FFFFFF"} !important;
        }}
        [data-testid="stBaseButton-primary"]:hover p,
        [data-testid="stButton"] button[kind="primary"]:hover p,
        [data-testid="stFormSubmitButton"] button[kind="primary"]:hover p {{
            color: {"#101C20" if theme == "Dark" else "#FFFFFF"} !important;
        }}
        textarea,
        [data-testid="stNumberInputContainer"] {{
            background-color: var(--se-elevated) !important;
            color: var(--se-text) !important;
            border-color: var(--se-border) !important;
            border-radius: var(--se-radius) !important;
            font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
        }}
        [data-testid="stSelectbox"] div:has(> input),
        [data-testid="stMultiSelect"] div:has(> [data-testid="stMultiSelectTagsContainer"]) {{
            background-color: var(--se-elevated) !important;
            color: var(--se-text) !important;
            border: 1px solid var(--se-border) !important;
            border-radius: var(--se-radius) !important;
            min-height: 40px;
            max-height: none !important;
            height: auto !important;
            font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif;
        }}
        [data-testid="stSelectbox"] div:has(> input)[data-focus-within="true"],
        [data-testid="stMultiSelect"] div:has(> [data-testid="stMultiSelectTagsContainer"])[data-focus-within="true"] {{
            border-color: var(--se-primary) !important;
            box-shadow: 0 0 0 1px var(--se-primary) !important;
        }}
        [data-testid="stSelectbox"] input,
        [data-testid="stMultiSelect"] input {{
            background: transparent !important;
            border: none !important;
            color: var(--se-text) !important;
            box-shadow: none !important;
        }}
        [data-testid="stSelectbox"] div:has(> input) > div,
        [data-testid="stSelectbox"] div:has(> input) button,
        [data-testid="stMultiSelect"] div:has(> [data-testid="stMultiSelectTagsContainer"]) > div,
        [data-testid="stMultiSelect"] div:has(> [data-testid="stMultiSelectTagsContainer"]) button {{
            background: transparent !important;
        }}
        [data-testid="stMultiSelectTagsContainer"] {{
            flex-wrap: wrap !important;
            max-height: none !important;
            height: auto !important;
            overflow: visible !important;
            gap: 4px;
            padding-top: 3px;
            padding-bottom: 3px;
            background: transparent !important;
        }}
        [data-testid="stMultiSelect"] [data-tag] {{
            background-color: var(--se-surface-2) !important;
            color: var(--se-text) !important;
            border: 1px solid var(--se-border) !important;
            border-radius: 6px !important;
        }}
        [data-testid="stMultiSelect"] [data-tag] *,
        [data-testid="stSelectbox"] span,
        [data-testid="stSelectboxVirtualDropdown"] *,
        [data-testid="stMultiSelectDropdown"] *,
        [role="listbox"] *,
        [role="option"] {{
            color: var(--se-text) !important;
        }}
        [data-testid="stSelectboxIcon"],
        [data-testid="stSelectbox"] svg,
        [data-testid="stMultiSelect"] svg {{
            color: var(--se-muted) !important;
            fill: var(--se-muted) !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"],
        [data-testid="stMultiSelectDropdown"],
        [role="listbox"] {{
            background-color: var(--se-elevated) !important;
            border: 1px solid var(--se-border) !important;
            border-radius: var(--se-radius) !important;
        }}
        [role="option"]:hover,
        [role="option"][aria-selected="true"],
        [data-item-hl="true"] {{
            background-color: var(--se-surface-2) !important;
        }}
        [data-testid="stNumberInput"] button {{
            background-color: var(--se-surface-2) !important;
            color: var(--se-text) !important;
            border-color: var(--se-border) !important;
        }}
        [data-testid="stProgress"] > div > div > div {{
            background-color: var(--se-primary) !important;
        }}
        input::placeholder, textarea::placeholder {{
            color: var(--se-muted) !important;
            opacity: 1;
        }}
        [data-testid="stTabs"] [role="tablist"] {{
            border-bottom: 1px solid var(--se-border);
            gap: 0.35rem;
        }}
        [data-testid="stTab"],
        [data-testid="stTabs"] button[role="tab"] {{
            color: var(--se-muted) !important;
            font-weight: 500;
        }}
        [data-testid="stTab"]:hover,
        [data-testid="stTab"]:hover p,
        [data-testid="stTabs"] button[role="tab"]:hover {{
            color: var(--se-primary-hover) !important;
        }}
        [data-testid="stTab"][aria-selected="true"],
        [data-testid="stTab"][aria-selected="true"] p,
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            color: var(--se-primary) !important;
            font-weight: 600 !important;
        }}
        [data-testid="stAlert"] {{
            background: transparent !important;
            border: none !important;
        }}
        [data-testid="stAlert"] > div,
        [data-testid="stAlert"] [data-baseweb="notification"] {{
            background-color: var(--se-surface) !important;
            color: var(--se-text) !important;
            border: 1px solid var(--se-border) !important;
            border-radius: var(--se-radius) !important;
            box-shadow: var(--se-shadow);
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) > div {{
            background-color: {palette["alert_error_bg"]} !important;
            border-left: 4px solid var(--se-critical) !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) > div {{
            background-color: {palette["alert_warning_bg"]} !important;
            border-left: 4px solid var(--se-warning) !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) > div {{
            background-color: {palette["alert_success_bg"]} !important;
            border-left: 4px solid var(--se-safe) !important;
        }}
        [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) > div {{
            background-color: {palette["alert_info_bg"]} !important;
            border-left: 4px solid var(--se-primary) !important;
        }}
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] div {{
            color: var(--se-text) !important;
        }}
        .block-container {{
            max-width: 1760px;
            color: var(--se-text);
            padding: 0.85rem clamp(1.1rem, 2.5vw, 2.2rem) 1.75rem;
        }}
        .se-disclaimer-bar {{
            display: inline-block;
            color: var(--se-muted);
            font-size: 0.78rem;
            padding: 0.3rem 0.72rem;
            border: 1px solid var(--se-border);
            border-left: 3px solid var(--se-primary);
            border-radius: 8px;
            background: var(--se-surface-2);
            margin-bottom: 0.4rem;
        }}
        h1 {{ font-size: 1.5rem; font-weight: 700; margin-bottom: 0.15rem; letter-spacing: -0.01em; }}
        h2 {{ font-size: 1.22rem; font-weight: 650; margin-bottom: 0.55rem; letter-spacing: -0.01em; }}
        h3 {{ font-size: 1.04rem; font-weight: 600; }}
        [data-testid="stVerticalBlock"] {{ gap: 0.6rem; }}
        [data-testid="stExpander"],
        [data-testid="stExpander"] details {{
            border: 1px solid var(--se-border) !important;
            border-radius: var(--se-radius) !important;
            background: var(--se-surface) !important;
            box-shadow: var(--se-shadow);
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary:hover,
        [data-testid="stExpander"] summary:focus {{
            background-color: var(--se-surface) !important;
            color: var(--se-text) !important;
            border-radius: var(--se-radius);
        }}
        [data-testid="stExpander"] summary p {{
            color: var(--se-text) !important;
            font-weight: 600;
        }}
        [data-testid="stDataFrame"] {{
            border: 1px solid var(--se-border);
            border-radius: var(--se-radius);
            overflow: hidden;
            box-shadow: var(--se-shadow);
            --gdg-accent-color: var(--se-primary);
        }}
        [data-testid="stPlotlyChart"] {{
            border: 1px solid var(--se-border);
            border-radius: var(--se-radius-lg);
            overflow: hidden;
            box-shadow: var(--se-shadow);
        }}
        .se-command-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            min-height: 74px;
            padding: 0.85rem 1.15rem;
            border: 1px solid var(--se-border);
            border-left: 4px solid var(--se-primary);
            border-radius: var(--se-radius-lg);
            background: var(--se-surface);
            box-shadow: var(--se-shadow);
            margin-bottom: 0.75rem;
        }}
        .se-brand {{
            color: var(--se-text);
            font-size: 1.38rem;
            line-height: 1.15;
            font-weight: 800;
            letter-spacing: 0.06em;
        }}
        .se-brand span {{ color: var(--se-primary); }}
        .se-subtitle {{
            color: var(--se-muted);
            font-size: 0.78rem;
            margin-top: 0.25rem;
            letter-spacing: 0.02em;
            font-weight: 500;
        }}
        .se-header-status {{
            display: flex;
            gap: 1.1rem;
            text-align: right;
            flex-wrap: wrap;
            justify-content: flex-end;
        }}
        .se-header-status div {{
            display: flex;
            flex-direction: column;
            min-width: 88px;
        }}
        .se-header-status strong {{
            color: var(--se-text);
            font-size: 0.9rem;
            font-variant-numeric: tabular-nums;
            margin-top: 0.16rem;
        }}
        .se-label {{
            color: var(--se-muted);
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.07em;
        }}
        .se-kpi-strip {{
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.25rem 0 0.9rem;
        }}
        .se-kpi {{
            min-height: 82px;
            padding: 0.7rem 0.85rem;
            border: 1px solid var(--se-border);
            border-radius: var(--se-radius);
            background: var(--se-surface);
            box-shadow: var(--se-shadow);
        }}
        .se-kpi span {{
            display: block;
            color: var(--se-muted);
            font-size: 0.7rem;
            letter-spacing: 0.06em;
            font-weight: 700;
        }}
        .se-kpi strong {{
            display: block;
            color: var(--se-text);
            font-size: 1.24rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            margin-top: 0.3rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .se-kpi small {{
            color: var(--se-muted);
            display: block;
            margin-top: 0.14rem;
            font-size: 0.76rem;
        }}
        .se-section-title {{
            color: var(--se-text);
            font-size: 1.02rem;
            font-weight: 700;
            margin: 0.15rem 0 0.45rem;
        }}
        .se-alert {{
            border: 1px solid var(--se-border);
            border-left-width: 4px;
            border-radius: var(--se-radius);
            background: var(--se-surface);
            box-shadow: var(--se-shadow);
            padding: 0.6rem 0.75rem;
            margin-bottom: 0.5rem;
        }}
        .se-alert > b {{
            display: block;
            color: var(--se-muted);
            font-size: 0.68rem;
            letter-spacing: 0.06em;
            margin-bottom: 0.3rem;
        }}
        .se-alert div {{
            display: flex;
            justify-content: space-between;
            gap: 0.5rem;
            padding: 0.14rem 0;
        }}
        .se-alert span {{ color: var(--se-text); font-size: 0.86rem; font-weight: 700; white-space: nowrap; flex-shrink: 0; }}
        .se-alert small {{ color: var(--se-muted); font-size: 0.76rem; text-align: right; }}
        .se-inspector-card {{
            border: 1px solid var(--se-border);
            border-radius: var(--se-radius);
            background: var(--se-surface-2);
            padding: 0.75rem 0.9rem;
            margin-top: 0.35rem;
        }}
        .se-inspector-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            margin-bottom: 0.5rem;
            flex-wrap: wrap;
        }}
        .se-inspector-head strong {{
            color: var(--se-text);
            font-size: 0.92rem;
        }}
        .se-inspector-head span {{
            color: var(--se-muted);
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .se-inspector-readings {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem 1.15rem;
            padding: 0.5rem 0.7rem;
            border-radius: 8px;
            background: var(--se-surface);
            border: 1px solid var(--se-border);
            font-size: 0.84rem;
            margin-bottom: 0.55rem;
        }}
        .se-inspector-readings span {{
            color: var(--se-muted);
            font-variant-numeric: tabular-nums;
        }}
        .se-inspector-readings b {{
            color: var(--se-text);
        }}
        .se-inspector-unavailable {{
            padding: 0.45rem 0.7rem;
            border-radius: 8px;
            background: var(--se-surface);
            border: 1px dashed var(--se-border);
            color: var(--se-warning);
            font-size: 0.82rem;
            font-weight: 600;
            margin-bottom: 0.55rem;
        }}
        .se-inspector-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.55rem 0.85rem;
        }}
        .se-inspector-grid > div {{
            display: flex;
            flex-direction: column;
            gap: 0.16rem;
            padding: 0.5rem 0.65rem;
            border: 1px solid var(--se-border);
            border-radius: 8px;
            background: var(--se-surface);
        }}
        .se-inspector-grid span,
        .se-inspector-row span {{
            display: block;
            color: var(--se-muted);
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}
        .se-inspector-grid strong,
        .se-inspector-row strong {{
            display: block;
            color: var(--se-text);
            font-size: 0.88rem;
            font-weight: 700;
            line-height: 1.3;
        }}
        .se-inspector-grid small {{
            display: block;
            color: var(--se-muted);
            font-size: 0.77rem;
            line-height: 1.38;
        }}
        .se-inspector-row {{
            display: flex;
            flex-direction: column;
            gap: 0.1rem;
            padding: 0.25rem 0;
        }}
        .se-inspector-note {{
            color: var(--se-muted);
            font-size: 0.8rem;
            margin-top: 0.3rem;
        }}
        [data-testid="stWidgetLabel"] p {{ font-size: 0.92rem; font-weight: 500; }}
        [data-testid="stMarkdownContainer"] p {{ font-size: 0.95rem; }}
        .se-alert-critical {{ border-left-color: var(--se-critical); }}
        .se-alert-warning {{ border-left-color: var(--se-warning); }}
        .se-alert-reliability {{ border-left-color: var(--se-unreliable); }}
        .se-alert-info {{ border-left-color: var(--se-primary); }}
        .se-demo-status {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 0.5rem 0.85rem;
            border: 1px solid var(--se-border);
            border-left-width: 4px;
            border-radius: var(--se-radius);
            background: var(--se-surface-2);
            margin-bottom: 0.6rem;
            flex-wrap: wrap;
        }}
        .se-demo-status span {{
            font-size: 0.7rem;
            letter-spacing: 0.07em;
            font-weight: 700;
            color: var(--se-muted);
        }}
        .se-demo-status strong {{
            font-size: 0.9rem;
            color: var(--se-text);
        }}
        .se-demo-status-active {{ border-left-color: var(--se-warning); }}
        .se-demo-status-idle {{ border-left-color: var(--se-primary); }}
        .se-demo-feedback {{
            border: 1px solid var(--se-border);
            border-radius: var(--se-radius);
            background: var(--se-surface-2);
            padding: 0.7rem 0.9rem;
            margin-top: 0.5rem;
        }}
        .se-demo-fb-title {{
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: var(--se-primary);
            margin-bottom: 0.45rem;
        }}
        .se-demo-fb-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.55rem 0.9rem;
        }}
        .se-demo-fb-grid span {{
            display: block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: var(--se-muted);
            margin-bottom: 0.12rem;
        }}
        .se-demo-fb-grid p {{
            margin: 0;
            font-size: 0.88rem;
            color: var(--se-text);
            line-height: 1.38;
        }}
        .se-demo-fb-wide {{
            grid-column: 1 / -1;
        }}
        @media (max-width: 1080px) {{
            .se-kpi-strip {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
        }}
        @media (max-width: 960px) {{
            [data-testid="stHorizontalBlock"]:has(.se-evac-panel) {{
                flex-wrap: wrap !important;
            }}
            [data-testid="stHorizontalBlock"]:has(.se-evac-panel) > [data-testid="stColumn"] {{
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }}
        }}
        @media (max-width: 1000px) {{
            .se-demo-fb-grid {{ grid-template-columns: 1fr; }}
            .se-header-status {{ gap: 0.55rem; }}
            .se-command-header {{ align-items: flex-start; flex-direction: column; gap: 0.7rem; }}
            .se-header-status {{ justify-content: flex-start; text-align: left; }}
        }}
        @media (max-width: 680px) {{
            .se-kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .se-inspector-grid {{ grid-template-columns: 1fr; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    title_column, theme_column = st.columns([6.5, 1.1])
    with title_column:
        st.header("System overview")
        st.markdown(
            '<div class="se-disclaimer-bar">Academic proof of concept only — '
            "this prototype is not a certified fire detection or life-safety system.</div>",
            unsafe_allow_html=True,
        )
    with theme_column:
        st.selectbox("Theme", tuple(_THEME_TOKENS), key="ui_theme")
    overview_slot = st.empty()

    try:
        building = load_building_config(BUILDING_CONFIG_PATH)
        graph = build_graph(building)
        sensor_registry = get_sensor_registry(graph)
    except (OSError, ValueError) as error:
        st.error(f"Could not load the temporary building model: {error}")
        st.stop()

    database_path = _dashboard_database_path()
    mode, receiver_snapshot = render_operating_mode_controls(
        database_path,
        sensor_registry,
    )
    if mode == "SIMULATION":
        source: DataSource = "SIMULATION"
        with st.expander("Simulation scenario controls", expanded=False):
            (
                unavailable_sensor_ids,
                rejected_readings,
                reading_overrides,
            ) = render_scenario_controls(
                graph,
                sensor_registry,
                database_path,
            )
        with st.expander(
            "Scenario demonstration centre — preset emergency demonstrations",
            expanded=bool(st.session_state.get("demo_last_scenario")),
        ):
            (
                unavailable_sensor_ids,
                rejected_readings,
                reading_overrides,
                demo_feedback_container,
            ) = render_scenario_demonstration_centre(
                graph,
                sensor_registry,
                database_path,
                mode,
            )
        communication_status = {
            sensor_id: "SIMULATED"
            for sensor_id in sensor_registry
        }
    else:
        source = "HARDWARE"
        _clear_demo_state()
        reading_overrides = {}
        with st.expander(
            "Scenario demonstration centre — preset emergency demonstrations",
            expanded=False,
        ):
            _, _, _, demo_feedback_container = render_scenario_demonstration_centre(
                graph,
                sensor_registry,
                database_path,
                mode,
            )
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
        active_hardware_set = {
            sensor_id
            for sensor_id, status in communication_status.items()
            if status in {"LIVE", "DUPLICATE"}
        }
        rejected_readings = tuple(
            (str(event["sensor_id"] or "Unknown sensor"), str(event["detail"]))
            for event in message_events
            if event["status"] == "REJECTED"
            and event["sensor_id"] not in active_hardware_set
        )

    try:
        stored_readings = get_latest_sensor_readings(database_path, source=source)
        if mode == "SIMULATION":
            current_readings = effective_readings_for_intelligence(
                stored_readings,
                unavailable_sensor_ids,
                reading_overrides,
            )
            display_readings = {**stored_readings, **reading_overrides}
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
            display_readings = stored_readings
        history_overrides = (
            dict(st.session_state.get("scenario_history_overrides", {}))
            if mode == "SIMULATION"
            else {}
        )
        history_by_sensor: dict[str, list[dict[str, object]]] = {}
        for sensor_id in sensor_registry:
            if sensor_id in history_overrides:
                history_by_sensor[sensor_id] = history_overrides[sensor_id]
                continue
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
        display_readings = {}
        current_readings = {}
        history_by_sensor = {}
    intelligence_outputs = build_intelligence_outputs(
        sensor_registry,
        current_readings,
        get_anomaly_detector(),
        reading_history=history_by_sensor,
        hazard_classifier=get_hazard_classifier(),
    )

    state_summary = summarize_sensor_states(intelligence_outputs)
    if state_summary["conservative_hazards"]:
        st.caption(
            "Conservative hazards from untrusted/stale data (excluded from "
            "active trusted hazards): "
            + ", ".join(sorted(state_summary["conservative_hazards"]))
            + "."
        )
    if (
        mode == "SIMULATION"
        and state_summary["stale"]
        and not st.session_state.get("active_scenario")
    ):
        st.warning(
            "Stored SIMULATION readings are stale historical records (>120s old) "
            "and are not treated as current or healthy. Use 'Restore normal "
            "conditions' above to append fresh normal readings without deleting "
            "historical records."
        )
    st.caption(
        "Unassessed locations have no configured sensor and are not confirmed safe."
    )

    runtime_graph, route_result = current_dashboard_route(
        graph,
        intelligence_outputs,
    )
    if mode == "SIMULATION":
        render_demo_feedback(
            demo_feedback_container,
            intelligence_outputs,
            route_result,
        )
    if route_result is not None:
        st.session_state["_last_route_snapshot"] = {
            "available": route_result.available,
            "selected_exit": route_result.selected_exit,
            "route_nodes": route_result.route_nodes,
            "total_cost": route_result.total_cost,
            "start_location": route_result.start_location,
        }
    with overview_slot.container():
        st.markdown(
            render_command_header(
                mode,
                source,
                palette,
                building_name=str(building.get("name", "Monitored Building")),
                state_summary=state_summary,
                route_result=route_result,
                last_update=_latest_reading_label(display_readings),
                sensor_connectivity=(
                    "SIMULATION"
                    if mode == "SIMULATION"
                    else "OFFLINE"
                    if mode == "OFFLINE"
                    else (
                        f"{sum(status in {'LIVE', 'DUPLICATE'} for status in communication_status.values())}"
                        f"/{len(sensor_registry)} LIVE"
                    )
                ),
            ),
            unsafe_allow_html=True,
        )
        render_operational_kpis(
            sensor_registry,
            intelligence_outputs,
            runtime_graph,
            state_summary,
            route_result,
            palette=palette,
        )
    map_column, operations_column = st.columns([2.2, 1.25], gap="large")
    with operations_column:
        route_result = render_routing_dashboard(
            graph,
            intelligence_outputs,
            precomputed_route=route_result,
        )
        render_exit_indicator_output(route_result, mode, receiver_snapshot)
        render_intelligence_alerts(intelligence_outputs)
    with map_column:
        st.header("Live building digital twin")
        st.caption(
            building.get(
                "coordinate_note",
                "Layout is schematic and not a measured building design.",
            )
        )
        st.plotly_chart(
            create_floor_plan_figure(
                building,
                runtime_graph,
                intelligence_outputs,
                route_result,
                theme=theme,
            ),
            width="stretch",
            key="building_floor_plan",
            theme=None,
            config={"displaylogo": False},
        )
        render_location_inspector(
            runtime_graph,
            intelligence_outputs,
            display_readings,
            route_result,
        )
    activity_events = record_dashboard_activity(
        display_readings,
        state_summary,
        intelligence_outputs,
        route_result,
        mode,
        (
            receiver_snapshot.connection_status
            if receiver_snapshot is not None
            else "SIMULATED"
            if mode == "SIMULATION"
            else "OFFLINE"
        ),
    )
    env_tab, sensor_tab, intelligence_tab, activity_tab = st.tabs(
        [
            "Environmental monitoring",
            "Sensor monitoring & history",
            "Environmental intelligence",
            "Incident & activity timeline",
        ]
    )
    with env_tab:
        render_environmental_monitoring(
            database_path,
            sensor_registry,
            display_readings,
            reading_overrides,
            source,
            theme,
        )
    with sensor_tab:
        render_sensor_dashboard(
            sensor_registry,
            display_readings,
            intelligence_outputs,
            unavailable_sensor_ids,
            rejected_readings,
            database_path,
            source,
            communication_status,
            theme=theme,
        )
    with intelligence_tab:
        render_intelligence_dashboard(intelligence_outputs)
    with activity_tab:
        st.header("Incident & activity timeline")
        st.caption(
            "Separates active session state changes from persisted historical "
            "MQTT database events; no past events are fabricated."
        )
        timeline_rows = list(activity_events)
        if mode in {"HARDWARE", "OFFLINE"}:
            try:
                hw_events = get_sensor_message_events(
                    database_path,
                    source="HARDWARE",
                    limit=30,
                )
            except (OSError, sqlite3.Error):
                hw_events = []
            for ev in hw_events:
                timeline_rows.append(
                    {
                        "Timestamp": str(ev["received_at"]),
                        "Scope": "Historical DB Event",
                        "Severity": "WARNING" if ev["status"] == "REJECTED" else "INFO",
                        "Affected": str(ev["sensor_id"] or "Unknown"),
                        "Description": f"MQTT {ev['status']}: {ev['detail']}",
                        "System response": (
                            "Rejected before storage"
                            if ev["status"] == "REJECTED"
                            else "Recorded in HARDWARE history"
                        ),
                    }
                )
        if timeline_rows:
            st.dataframe(
                _themed_dataframe(pd.DataFrame(timeline_rows[::-1]), theme=theme),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info(
                "No new sensor, hazard, anomaly, blockage, route, or connection "
                "events observed yet."
            )

    st.caption(
        "SmartEvac is a demonstration interface only. Do not use it to direct a "
        "real evacuation."
    )


if __name__ == "__main__":
    main()
