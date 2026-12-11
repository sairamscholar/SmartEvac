"""Atomic dashboard snapshot assembly, replay state, and simulation report export."""

import csv
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import networkx as nx

from core.building import apply_runtime_blockages
from core.data import DataSource
from core.hardware import ExitIndicatorCommand, MqttReceiverSnapshot, SimulatedExitIndicatorAdapter
from core.intelligence import IntelligenceOutput, ModelHealthStatus
from core.routing import HazardAwareRoute, compute_multi_room_routes, find_hazard_aware_route


@dataclass(frozen=True)
class DashboardSnapshot:
    """Versioned, validated point-in-time snapshot consumed by all UI panels."""

    snapshot_id: str
    version: int
    created_at_utc: str
    operating_mode: str
    source: DataSource
    session_id: str | None
    demo_scenario_id: str | None
    demo_scenario_label: str | None
    escalation_stage: int
    escalation_total_stages: int
    validated_readings: dict[str, dict[str, object]]
    intelligence_outputs: tuple[IntelligenceOutput, ...]
    state_summary: dict[str, set[str]]
    anomaly_health: ModelHealthStatus
    hazard_health: ModelHealthStatus
    blocked_exits: tuple[str, ...]
    blocked_passages: tuple[str, ...]
    runtime_graph: nx.Graph
    route_result: HazardAwareRoute | None
    alternative_route: HazardAwareRoute | None
    multi_room_routes: tuple[HazardAwareRoute, ...]
    exit_indicator: ExitIndicatorCommand
    incident_events: tuple[dict[str, str], ...] = ()
    hardware_snapshot: MqttReceiverSnapshot | None = None


def build_dashboard_snapshot(
    *,
    version: int,
    operating_mode: str,
    source: DataSource,
    session_id: str | None,
    demo_scenario_id: str | None,
    demo_scenario_label: str | None,
    escalation_stage: int,
    escalation_total_stages: int,
    validated_readings: Mapping[str, Mapping[str, object]],
    intelligence_outputs: Sequence[IntelligenceOutput],
    state_summary: Mapping[str, set[str]],
    anomaly_health: ModelHealthStatus,
    hazard_health: ModelHealthStatus,
    base_graph: nx.Graph,
    start_location: str,
    blocked_exits: Sequence[str],
    blocked_passages: Sequence[str],
    indicator_adapter: SimulatedExitIndicatorAdapter | None = None,
    hardware_snapshot: MqttReceiverSnapshot | None = None,
    incident_events: Sequence[Mapping[str, str]] = (),
) -> DashboardSnapshot:
    """Assemble and validate one consistent operational snapshot before rendering."""
    runtime_graph = apply_runtime_blockages(
        base_graph,
        blocked_exits=blocked_exits,
        blocked_passages=blocked_passages,
    )
    resolved_start = (
        start_location
        if start_location in runtime_graph
        else ("R01" if "R01" in runtime_graph else sorted(runtime_graph.nodes)[0])
    )
    route_result = find_hazard_aware_route(
        runtime_graph,
        resolved_start,
        intelligence_outputs,
    )
    alternative_route: HazardAwareRoute | None = None
    if route_result.available and route_result.selected_exit is not None:
        try:
            alt_graph = apply_runtime_blockages(
                runtime_graph,
                blocked_exits=[route_result.selected_exit],
            )
            candidate_alt = find_hazard_aware_route(
                alt_graph,
                resolved_start,
                intelligence_outputs,
            )
            if candidate_alt.available:
                alternative_route = candidate_alt
        except ValueError:
            alternative_route = None

    multi_room_routes = tuple(
        compute_multi_room_routes(runtime_graph, intelligence_outputs)
    )

    adapter = indicator_adapter or SimulatedExitIndicatorAdapter()
    if operating_mode == "HARDWARE":
        if hardware_snapshot is not None and hardware_snapshot.connected:
            exit_indicator = adapter.update_route(route_result)
        elif not route_result.available:
            exit_indicator = adapter.update_route(route_result)
        else:
            exit_indicator = adapter.communication_failure(
                "MQTT is unavailable; physical output delivery is not possible."
            )
    elif operating_mode == "OFFLINE" and route_result.available:
        exit_indicator = adapter.communication_failure(
            "OFFLINE mode; physical output delivery is not possible."
        )
    else:
        exit_indicator = adapter.update_route(route_result)

    return DashboardSnapshot(
        snapshot_id=f"SNAP-{version:04d}-{uuid4().hex[:6].upper()}",
        version=version,
        created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        operating_mode=operating_mode,
        source=source,
        session_id=session_id,
        demo_scenario_id=demo_scenario_id,
        demo_scenario_label=demo_scenario_label,
        escalation_stage=escalation_stage,
        escalation_total_stages=escalation_total_stages,
        validated_readings={k: dict(v) for k, v in validated_readings.items()},
        intelligence_outputs=tuple(intelligence_outputs),
        state_summary={k: set(v) for k, v in state_summary.items()},
        anomaly_health=anomaly_health,
        hazard_health=hazard_health,
        blocked_exits=tuple(blocked_exits),
        blocked_passages=tuple(blocked_passages),
        runtime_graph=runtime_graph,
        route_result=route_result,
        alternative_route=alternative_route,
        multi_room_routes=multi_room_routes,
        exit_indicator=exit_indicator,
        incident_events=tuple(dict(ev) for ev in incident_events),
        hardware_snapshot=hardware_snapshot,
    )


def simulation_report_csv(snapshot: DashboardSnapshot) -> str:
    """Serialize a structured simulation snapshot into CSV report text."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Section", "Key / Entity", "Status / Value", "Detail"])
    writer.writerow(["Meta", "Snapshot ID", snapshot.snapshot_id, snapshot.created_at_utc])
    writer.writerow(["Meta", "Session ID", snapshot.session_id or "Global", snapshot.operating_mode])
    writer.writerow(
        [
            "Meta",
            "Scenario",
            snapshot.demo_scenario_label or "None / Manual",
            f"Stage {snapshot.escalation_stage}/{snapshot.escalation_total_stages}",
        ]
    )
    writer.writerow(
        [
            "Model",
            snapshot.anomaly_health.component,
            f"{snapshot.anomaly_health.lifecycle_status} ({snapshot.anomaly_health.model_version})",
            snapshot.anomaly_health.failure_reason or snapshot.anomaly_health.model_name,
        ]
    )
    writer.writerow(
        [
            "Model",
            snapshot.hazard_health.component,
            f"{snapshot.hazard_health.lifecycle_status} ({snapshot.hazard_health.model_version})",
            snapshot.hazard_health.validation_note,
        ]
    )
    route = snapshot.route_result
    if route is not None:
        writer.writerow(
            [
                "Route",
                f"Primary ({route.start_location})",
                route.route_status,
                (
                    f"Exit={route.selected_exit}, Path={' -> '.join(route.route_nodes)}, "
                    f"Cost={route.total_cost:.2f}"
                    if route.available and route.total_cost is not None
                    else route.explanation
                ),
            ]
        )
    else:
        writer.writerow(["Route", "Primary", "UNAVAILABLE", "No route computed"])
    writer.writerow(["Blockages", "Blocked Exits", ", ".join(snapshot.blocked_exits) or "None", ""])
    writer.writerow(["Blockages", "Blocked Passages", ", ".join(snapshot.blocked_passages) or "None", ""])
    for out in snapshot.intelligence_outputs:
        r = snapshot.validated_readings.get(out.sensor_id, {})
        readings_str = (
            f"smoke={r.get('smoke')}, aq={r.get('air_quality')}, temp={r.get('temperature')}, hum={r.get('humidity')}"
            if r and out.data_available
            else "No current reading"
        )
        writer.writerow(
            [
                "Sensor",
                f"{out.sensor_id} ({out.location_id})",
                f"Hazard={out.hazard_level} | Reliability={out.sensor_reliability.status} | Anomaly={out.anomaly_status}",
                f"{readings_str} | {out.hazard_reason}",
            ]
        )
    for mr in snapshot.multi_room_routes:
        writer.writerow(
            [
                "Multi-Room Route",
                mr.start_location,
                mr.route_status,
                (
                    f"Exit={mr.selected_exit}, Cost={mr.total_cost:.2f}, Path={' -> '.join(mr.route_nodes)}"
                    if mr.available and mr.total_cost is not None
                    else mr.explanation
                ),
            ]
        )
    for ev in snapshot.incident_events[-20:]:
        writer.writerow(
            [
                "Incident",
                f"{ev.get('Timestamp', '')} {ev.get('Affected', '')}",
                ev.get("Severity", ""),
                f"{ev.get('Description', '')} -> {ev.get('System response', '')}",
            ]
        )
    writer.writerow(
        [
            "Limitations",
            "Academic Prototype Disclaimer",
            "EXPERIMENTAL ONLY",
            "Synthetic thresholds/models; schematic costs only; not a certified fire safety system.",
        ]
    )
    return buf.getvalue()


def simulation_report_pdf(snapshot: DashboardSnapshot) -> bytes:
    """Generate a compact single- or multi-page valid PDF-1.4 simulation report."""
    lines: list[str] = [
        "SMARTEVAC - ACADEMIC SIMULATION REPORT (NOT CERTIFIED LIFE SAFETY)",
        "=" * 74,
        f"Snapshot ID : {snapshot.snapshot_id}",
        f"Generated   : {snapshot.created_at_utc}",
        f"Mode/Source : {snapshot.operating_mode} / {snapshot.source} (Session: {snapshot.session_id or 'global'})",
        f"Scenario    : {snapshot.demo_scenario_label or 'Manual / Baseline'} (Stage {snapshot.escalation_stage}/{snapshot.escalation_total_stages})",
        "",
        "1. MODEL HEALTH",
        f"- Anomaly: {snapshot.anomaly_health.lifecycle_status} | {snapshot.anomaly_health.model_name} ({snapshot.anomaly_health.model_version})",
        f"  Detail : {snapshot.anomaly_health.failure_reason or 'Healthy primary inference'}",
        f"- Hazard : {snapshot.hazard_health.lifecycle_status} | {snapshot.hazard_health.model_name} ({snapshot.hazard_health.model_version})",
        f"  Note   : {snapshot.hazard_health.validation_note}",
        "",
        "2. EVACUATION ROUTING SUMMARY",
    ]
    route = snapshot.route_result
    if route is not None:
        lines.append(
            f"- Primary Status: {route.route_status} | Origin: {route.start_location} | "
            f"Exit: {route.selected_exit or 'None'}"
        )
        if route.available and route.total_cost is not None:
            lines.append(
                f"- Path: {' -> '.join(route.route_nodes)} (Schematic cost: {route.total_cost:.2f})"
            )
        lines.append(f"- Explanation: {route.explanation}")
        if route.uncertainty_reasons:
            lines.append(f"- Uncertainty: {' | '.join(route.uncertainty_reasons)}")
    lines.append(f"- Blocked Exits: {', '.join(snapshot.blocked_exits) or 'None'}")
    lines.append(f"- Blocked Passages: {', '.join(snapshot.blocked_passages) or 'None'}")
    lines.extend(["", "3. SENSOR TELEMETRY & INTELLIGENCE"])
    for out in snapshot.intelligence_outputs:
        lines.append(
            f"- {out.sensor_id} ({out.location_id}): Hazard={out.hazard_level}, "
            f"Rel={out.sensor_reliability.status}, Anomaly={out.anomaly_status}"
        )
    lines.extend(["", "4. MULTI-ROOM ROUTE OVERVIEW"])
    for mr in snapshot.multi_room_routes:
        desc = (
            f"{mr.selected_exit} (cost {mr.total_cost:.1f})"
            if mr.available and mr.total_cost is not None
            else "No eligible exit"
        )
        lines.append(f"- {mr.start_location}: {mr.route_status} -> {desc}")
    if snapshot.incident_events:
        lines.extend(["", "5. RECENT INCIDENT / ACTIVITY EVENTS"])
        for ev in snapshot.incident_events[-10:]:
            lines.append(
                f"- [{ev.get('Timestamp', '')}] {ev.get('Severity', 'INFO')} "
                f"{ev.get('Affected', '')}: {ev.get('Description', '')}"
            )
    lines.extend(
        [
            "",
            "6. EXPERIMENTAL LIMITATIONS",
            "- Academic proof of concept only; synthetic training data & uncalibrated units.",
            "- Not for directing real-world emergency evacuations.",
        ]
    )
    return _render_ascii_pdf(lines)


def _normalize_pdf_text(text: str) -> str:
    """Replace common Unicode punctuation with clean ASCII equivalents before Latin-1 PDF output."""
    return (
        text.replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2192", "->")
        .replace("\u00b7", "|")
    )


def _render_ascii_pdf(lines: Sequence[str], lines_per_page: int = 48) -> bytes:
    """Encode wrapped ASCII lines into a valid multi-page %PDF-1.4 document."""
    wrapped: list[str] = []
    for raw in lines:
        safe = _normalize_pdf_text(raw).encode("latin-1", "replace").decode("latin-1")
        if len(safe) <= 88:
            wrapped.append(safe)
        else:
            while len(safe) > 88:
                wrapped.append(safe[:88])
                safe = "  " + safe[88:]
            if safe:
                wrapped.append(safe)

    pages: list[list[str]] = [
        wrapped[i : i + lines_per_page]
        for i in range(0, max(1, len(wrapped)), lines_per_page)
    ]

    objects: list[bytes] = []
    # Object 1: Catalog, Object 2: Pages, Object 3: Font (Helvetica / Courier)
    # Using Courier for crisp aligned tabular alignment in diagnostic reports
    page_obj_nums: list[int] = []
    next_obj_num = 4
    page_contents: list[tuple[int, int, bytes]] = []

    for page_lines in pages:
        content_parts = ["BT", "/F1 9 Tf", "12 TL", "42 752 Td"]
        for idx, line in enumerate(page_lines):
            escaped = (
                line.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            if idx == 0:
                content_parts.append(f"({escaped}) Tj")
            else:
                content_parts.append(f"T* ({escaped}) Tj")
        content_parts.append("ET")
        stream_bytes = "\n".join(content_parts).encode("latin-1")
        page_num = next_obj_num
        content_num = next_obj_num + 1
        next_obj_num += 2
        page_obj_nums.append(page_num)
        page_contents.append((page_num, content_num, stream_bytes))

    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_nums)} >>\nendobj\n".encode("latin-1")
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n"
    )
    for page_num, content_num, stream_bytes in page_contents:
        objects.append(
            f"{page_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>\nendobj\n".encode("latin-1")
        )
        objects.append(
            f"{content_num} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_start = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)
