"""Shortest and hazard-aware routing over the configured building graph."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import networkx as nx

from config import (
    ROUTE_DEFAULT_EDGE_DISTANCE,
    ROUTE_DISTANCE_ATTRIBUTE,
    ROUTE_DISTANCE_WEIGHT,
    ROUTE_MEDIUM_HAZARD_PENALTY,
)


@dataclass(frozen=True)
class HazardAwareRoute:
    """Selected safe route and the conditions that affected route selection."""

    start_location: str
    available: bool
    selected_exit: str | None
    route_nodes: tuple[str, ...]
    total_cost: float | None
    explanation: str
    blocked_locations: dict[str, str] = field(default_factory=dict)
    avoided_exits: dict[str, str] = field(default_factory=dict)
    blocked_passages: dict[str, str] = field(default_factory=dict)
    unassessed_locations: dict[str, str] = field(default_factory=dict)


def find_route(
    graph: nx.Graph,
    start: str,
    destination: str,
    blocked_nodes: set[str] | None = None,
) -> list[str]:
    """Find a shortest route, excluding caller-specified blocked locations."""
    blocked = (blocked_nodes or set()).difference({start, destination})
    route_graph = graph.copy()
    route_graph.remove_nodes_from(blocked)
    return nx.shortest_path(route_graph, source=start, target=destination)


def find_hazard_aware_route(
    graph: nx.Graph,
    start: str,
    intelligence_outputs: Iterable[object],
) -> HazardAwareRoute:
    """Find the minimum-cost safe path to any configured, available exit.

    Confirmed HIGH locations and monitored locations with missing or unreliable
    intelligence are blocked. A blocked start is retained only as the route
    origin so occupants can leave it; the route cannot re-enter it. MEDIUM
    locations remain traversable with a configured cost penalty. Anomaly status
    is intentionally ignored by routing.
    """
    empty_route = HazardAwareRoute(
        start_location=start,
        available=False,
        selected_exit=None,
        route_nodes=(),
        total_cost=None,
        explanation="No safe route is available.",
    )
    if start not in graph:
        return _replace_explanation(
            empty_route,
            f"Invalid starting location {start!r}: it is not in the building graph.",
        )

    outputs_by_location: dict[str, list[object]] = {}
    for output in intelligence_outputs:
        location_id = _field(output, "location_id")
        if not isinstance(location_id, str) or location_id not in graph:
            raise ValueError(
                f"Intelligence output refers to unknown location {location_id!r}"
            )
        outputs_by_location.setdefault(location_id, []).append(output)

    node_states: dict[str, tuple[str, str]] = {}
    blocked_locations: dict[str, str] = {}
    unassessed_locations: dict[str, str] = {}
    for node_id, metadata in graph.nodes(data=True):
        state = _location_state(
            node_id,
            metadata,
            outputs_by_location.get(node_id, []),
        )
        node_states[node_id] = state
        if state[0] in {"HIGH", "UNKNOWN"}:
            blocked_locations[node_id] = state[1]
        elif state[0] == "UNASSESSED":
            unassessed_locations[node_id] = state[1]

    exits = sorted(
        node_id
        for node_id, metadata in graph.nodes(data=True)
        if metadata.get("type") == "exit"
    )
    avoided_exits: dict[str, str] = {}
    available_exits: list[str] = []
    for exit_id in exits:
        exit_reason = _exit_unavailable_reason(graph.nodes[exit_id])
        if exit_reason is None and node_states[exit_id][0] in {"HIGH", "UNKNOWN"}:
            exit_reason = node_states[exit_id][1]
        if exit_reason is not None:
            avoided_exits[exit_id] = exit_reason
        else:
            available_exits.append(exit_id)

    if not available_exits:
        return HazardAwareRoute(
            start_location=start,
            available=False,
            selected_exit=None,
            route_nodes=(),
            total_cost=None,
            explanation="No safe route is available: no configured exit is eligible.",
            blocked_locations=blocked_locations,
            avoided_exits=avoided_exits,
            unassessed_locations=unassessed_locations,
        )

    safe_graph = nx.DiGraph()
    safe_graph.add_nodes_from(graph.nodes(data=True))
    for node_id, (state, _) in node_states.items():
        if state in {"HIGH", "UNKNOWN"} and node_id != start:
            safe_graph.remove_node(node_id)

    blocked_passages: dict[str, str] = {}
    for source, target, edge_data in graph.edges(data=True):
        passage_reason = _passage_unavailable_reason(edge_data)
        if passage_reason is not None:
            blocked_passages[_passage_label(source, target)] = passage_reason
            continue
        distance = _edge_distance(graph, source, target, edge_data)
        _add_directed_route_edge(
            safe_graph,
            source,
            target,
            distance,
            node_states,
            start,
        )
        if not graph.is_directed():
            _add_directed_route_edge(
                safe_graph,
                target,
                source,
                distance,
                node_states,
                start,
            )

    best_exit: str | None = None
    best_route: list[str] = []
    best_cost: float | None = None
    for exit_id in available_exits:
        try:
            route = nx.shortest_path(
                safe_graph,
                source=start,
                target=exit_id,
                weight="route_cost",
                method="dijkstra",
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        route_cost = float(nx.path_weight(safe_graph, route, weight="route_cost"))
        if best_cost is None or route_cost < best_cost:
            best_exit = exit_id
            best_route = route
            best_cost = route_cost

    if best_exit is None or best_cost is None:
        return HazardAwareRoute(
            start_location=start,
            available=False,
            selected_exit=None,
            route_nodes=(),
            total_cost=None,
            explanation=(
                "No safe route is available: every eligible exit is disconnected "
                "or blocked by the current route constraints."
            ),
            blocked_locations=blocked_locations,
            avoided_exits=avoided_exits,
            blocked_passages=blocked_passages,
            unassessed_locations=unassessed_locations,
        )

    medium_locations = [
        node_id
        for node_id in best_route[1:]
        if node_states[node_id][0] == "MEDIUM"
    ]
    explanation = (
        f"Selected the lowest-cost safe route to {best_exit} after evaluating "
        f"{len(available_exits)} eligible exit(s). Cost is schematic distance "
        f"* {ROUTE_DISTANCE_WEIGHT:g} plus {ROUTE_MEDIUM_HAZARD_PENALTY:g} "
        "demonstration cost units for each MEDIUM location traversed."
    )
    if medium_locations:
        explanation += " MEDIUM locations on this route: " + ", ".join(
            medium_locations
        ) + "."
    if start in blocked_locations:
        explanation += (
            f" The blocked/unknown start {start} is retained only as the route "
            "origin; it is not re-entered."
        )
    return HazardAwareRoute(
        start_location=start,
        available=True,
        selected_exit=best_exit,
        route_nodes=tuple(best_route),
        total_cost=best_cost,
        explanation=explanation,
        blocked_locations=blocked_locations,
        avoided_exits=avoided_exits,
        blocked_passages=blocked_passages,
        unassessed_locations=unassessed_locations,
    )


def _location_state(
    node_id: str,
    metadata: Mapping[str, object],
    intelligence_outputs: list[object],
) -> tuple[str, str]:
    if not intelligence_outputs:
        if metadata.get("sensor_ids") or metadata.get("sensor_id"):
            return "UNKNOWN", "No current intelligence output is available."
        return (
            "UNASSESSED",
            "No sensor monitoring is configured; environmental conditions are unassessed.",
        )

    states: list[tuple[str, str]] = []
    for output in intelligence_outputs:
        hazard_level = _field(output, "hazard_level")
        hazard_reason = _field(output, "hazard_reason")
        data_available = _field(output, "data_available")
        reliability = _field(output, "sensor_reliability")
        reliability_status = _field(reliability, "status")
        if isinstance(reliability, str):
            reliability_status = reliability
        issues = _field(reliability, "issues")
        issue_text = (
            "; ".join(str(issue) for issue in issues)
            if isinstance(issues, (list, tuple))
            else ""
        )

        if data_available is not True or reliability_status != "RELIABLE":
            details = issue_text or str(hazard_reason or "sensor data is unavailable")
            states.append(
                (
                    "UNKNOWN",
                    f"Unknown/unreliable environmental condition at {node_id}: {details}",
                )
            )
        elif hazard_level == "HIGH":
            states.append(
                (
                    "HIGH",
                    f"Confirmed HIGH hazard at {node_id}: "
                    f"{hazard_reason or 'HIGH hazard classification'}",
                )
            )
        elif hazard_level == "MEDIUM":
            states.append(
                (
                    "MEDIUM",
                    f"MEDIUM hazard at {node_id}: "
                    f"{hazard_reason or 'MEDIUM hazard classification'}",
                )
            )
        elif hazard_level == "LOW":
            states.append(("NORMAL", "LOW hazard with reliable current data."))
        else:
            states.append(
                (
                    "UNKNOWN",
                    f"Unknown hazard state at {node_id}: invalid intelligence output.",
                )
            )

    priority = {
        "UNASSESSED": 0,
        "NORMAL": 1,
        "MEDIUM": 2,
        "UNKNOWN": 3,
        "HIGH": 4,
    }
    return max(states, key=lambda state: priority[state[0]])


def _exit_unavailable_reason(metadata: Mapping[str, object]) -> str | None:
    if metadata.get("available") is False:
        return "Exit is explicitly marked unavailable in the building configuration."
    if metadata.get("safe") is False:
        return "Exit is explicitly marked unsafe in the building configuration."
    status = metadata.get("status")
    if isinstance(status, str) and status.lower() in {
        "unavailable",
        "unsafe",
        "closed",
        "blocked",
    }:
        return f"Exit status is {status!r}."
    return None


def _passage_unavailable_reason(edge_data: Mapping[str, object]) -> str | None:
    if edge_data.get("available") is False:
        return "Passage is explicitly marked unavailable."
    if edge_data.get("safe") is False or edge_data.get("unsafe") is True:
        return "Passage is explicitly marked unsafe."
    status = edge_data.get("status")
    if isinstance(status, str) and status.lower() in {
        "unavailable",
        "unsafe",
        "closed",
        "blocked",
    }:
        return f"Passage status is {status!r}."
    return None


def _edge_distance(
    graph: nx.Graph,
    source: str,
    target: str,
    edge_data: Mapping[str, object],
) -> float:
    configured_distance = edge_data.get(ROUTE_DISTANCE_ATTRIBUTE)
    if configured_distance is not None:
        if (
            isinstance(configured_distance, bool)
            or not isinstance(configured_distance, (int, float))
            or not math.isfinite(configured_distance)
            or configured_distance < 0
        ):
            raise ValueError(
                f"Edge {source!r} -> {target!r} has an invalid "
                f"{ROUTE_DISTANCE_ATTRIBUTE!r} value"
            )
        return float(configured_distance)

    source_coordinates = graph.nodes[source].get("coordinates")
    target_coordinates = graph.nodes[target].get("coordinates")
    if isinstance(source_coordinates, Mapping) and isinstance(
        target_coordinates, Mapping
    ):
        try:
            x1, y1 = source_coordinates["x"], source_coordinates["y"]
            x2, y2 = target_coordinates["x"], target_coordinates["y"]
        except KeyError:
            return ROUTE_DEFAULT_EDGE_DISTANCE
        coordinates = (x1, y1, x2, y2)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in coordinates
        ):
            raise ValueError(
                f"Nodes {source!r} and {target!r} have invalid route coordinates"
            )
        return math.hypot(x2 - x1, y2 - y1)
    return ROUTE_DEFAULT_EDGE_DISTANCE


def _add_directed_route_edge(
    route_graph: nx.DiGraph,
    source: str,
    target: str,
    distance: float,
    node_states: Mapping[str, tuple[str, str]],
    start: str,
) -> None:
    if source not in route_graph or target not in route_graph:
        return
    if target == start and source != start:
        return
    medium_penalty = (
        ROUTE_MEDIUM_HAZARD_PENALTY
        if node_states[target][0] == "MEDIUM" and target != start
        else 0.0
    )
    route_graph.add_edge(
        source,
        target,
        route_cost=distance * ROUTE_DISTANCE_WEIGHT + medium_penalty,
    )


def _field(value: object, name: str) -> object:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _passage_label(source: str, target: str) -> str:
    return f"{source} <-> {target}"


def _replace_explanation(
    route: HazardAwareRoute,
    explanation: str,
) -> HazardAwareRoute:
    return HazardAwareRoute(
        start_location=route.start_location,
        available=route.available,
        selected_exit=route.selected_exit,
        route_nodes=route.route_nodes,
        total_cost=route.total_cost,
        explanation=explanation,
        blocked_locations=route.blocked_locations,
        avoided_exits=route.avoided_exits,
        blocked_passages=route.blocked_passages,
        unassessed_locations=route.unassessed_locations,
    )
