"""Loading and validating the replaceable building graph configuration."""

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import networkx as nx

ROOM_TYPES = {
    "classroom",
    "room",
    "laboratory",
    "faculty_room",
    "staff_room",
    "storage_room",
    "common_area",
}


def load_building_config(config_path: Path) -> dict[str, Any]:
    """Load a building model and check its required structure."""
    try:
        with config_path.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid building JSON: {error}") from error
    if not isinstance(config, dict):
        raise ValueError("Building configuration must be a JSON object")
    if not isinstance(config.get("name"), str) or not config["name"].strip():
        raise ValueError("Building configuration requires a non-empty name")
    if not isinstance(config.get("nodes"), list) or not isinstance(
        config.get("edges"), list
    ):
        raise ValueError("Building configuration requires node and edge lists")
    if not config["nodes"]:
        raise ValueError("Building configuration must contain at least one node")

    node_ids: set[str] = set()
    for node in config["nodes"]:
        if not isinstance(node, dict):
            raise ValueError("Each building node must be an object")
        for field in ("id", "name", "type"):
            if not isinstance(node.get(field), str) or not node[field].strip():
                raise ValueError(f"Each building node requires a non-empty {field}")
        if node["id"] in node_ids:
            raise ValueError(f"Duplicate building node id: {node['id']}")
        node_ids.add(node["id"])
        _validate_coordinate(node.get("coordinates"), f"node {node['id']}")
        sensor_ids = node.get("sensor_ids", [])
        if not isinstance(sensor_ids, list) or any(
            not isinstance(sensor_id, str) or not sensor_id.strip()
            for sensor_id in sensor_ids
        ):
            raise ValueError(f"sensor_ids for node {node['id']} must be a list of strings")

    for edge in config["edges"]:
        if not isinstance(edge, dict):
            raise ValueError("Each building edge must be an object")
        source, target = edge.get("source"), edge.get("target")
        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError("Building edge source and target must be node ID strings")
        if source not in node_ids or target not in node_ids:
            raise ValueError(
                f"Building edge {source!r} -> {target!r} references an unknown node id"
            )
        if source == target:
            raise ValueError(f"Building edge cannot connect node {source!r} to itself")

    floorplan = config.get("floorplan")
    if not isinstance(floorplan, dict):
        raise ValueError("Building configuration requires a floorplan object")
    for boundary_name in ("outer_boundary", "courtyard_boundary"):
        boundary = floorplan.get(boundary_name)
        if boundary_name == "courtyard_boundary" and boundary is None:
            continue
        if not isinstance(boundary, list) or len(boundary) < 4:
            raise ValueError(f"Floorplan {boundary_name} must contain at least four points")
        for index, point in enumerate(boundary):
            _validate_coordinate(point, f"{boundary_name} point {index}")
    room_size = floorplan.get("display_room_size")
    if not isinstance(room_size, dict) or any(
        isinstance(room_size.get(dimension), bool)
        or not isinstance(room_size.get(dimension), (int, float))
        or not math.isfinite(room_size[dimension])
        or room_size[dimension] <= 0
        for dimension in ("width", "height")
    ):
        raise ValueError("Floorplan display_room_size requires positive width and height")
    return config


def build_graph(config: dict[str, Any]) -> nx.Graph:
    """Build an undirected graph from a validated building configuration."""
    graph = nx.Graph()
    graph.add_nodes_from((node["id"], dict(node)) for node in config["nodes"])
    graph.add_edges_from(
        (edge["source"], edge["target"], dict(edge))
        for edge in config["edges"]
    )
    return graph


def format_passage_id(source: str, target: str) -> str:
    """Return the canonical passage label matching routing output keys."""
    return f"{source} <-> {target}"


def get_passages(graph: nx.Graph) -> list[dict[str, str]]:
    """Return passage identifiers and endpoint metadata in graph edge order."""
    passages: list[dict[str, str]] = []
    for source, target in graph.edges:
        passages.append(
            {
                "id": format_passage_id(source, target),
                "source": source,
                "target": target,
            }
        )
    return passages


def apply_runtime_blockages(
    graph: nx.Graph,
    *,
    blocked_exits: Iterable[str] = (),
    blocked_passages: Iterable[str | tuple[str, str]] = (),
) -> nx.Graph:
    """Return a non-mutating copy of graph with runtime exit/passage blockages."""
    runtime_graph = nx.Graph()
    runtime_graph.add_nodes_from(
        (node_id, dict(metadata)) for node_id, metadata in graph.nodes(data=True)
    )
    runtime_graph.add_edges_from(
        (source, target, dict(edge_data))
        for source, target, edge_data in graph.edges(data=True)
    )

    passage_lookup: dict[str, tuple[str, str]] = {}
    for source, target in runtime_graph.edges:
        passage_lookup[format_passage_id(source, target)] = (source, target)
        passage_lookup[format_passage_id(target, source)] = (source, target)

    for exit_id in blocked_exits:
        if exit_id not in runtime_graph:
            raise ValueError(f"Unknown exit location: {exit_id!r}")
        if runtime_graph.nodes[exit_id].get("type") != "exit":
            raise ValueError(f"Location {exit_id!r} is not a configured exit")
        runtime_graph.nodes[exit_id]["available"] = False
        runtime_graph.nodes[exit_id]["status"] = "blocked"

    for passage in blocked_passages:
        if isinstance(passage, str):
            if passage not in passage_lookup:
                raise ValueError(f"Unknown passage: {passage!r}")
            source, target = passage_lookup[passage]
        else:
            source, target = passage
            if not runtime_graph.has_edge(source, target):
                raise ValueError(f"Unknown passage: {source!r} <-> {target!r}")
        runtime_graph[source][target]["available"] = False
        runtime_graph[source][target]["status"] = "blocked"

    return runtime_graph


def find_disconnected_components(graph: nx.Graph) -> list[set[str]]:
    """Return the graph's components when it is disconnected, otherwise an empty list."""
    components = list(nx.connected_components(graph))
    if len(components) <= 1:
        return []
    return [set(component) for component in components]


def get_emergency_exits(graph: nx.Graph) -> list[dict[str, Any]]:
    """Return the metadata for all configured emergency exit nodes."""
    return [
        {"id": node_id, **metadata}
        for node_id, metadata in graph.nodes(data=True)
        if metadata.get("type") == "exit"
    ]


def get_room_locations(graph: nx.Graph) -> list[dict[str, Any]]:
    """Return configured room-like locations, excluding circulation nodes."""
    return [
        {"id": node_id, **metadata}
        for node_id, metadata in graph.nodes(data=True)
        if metadata.get("type") in ROOM_TYPES
    ]


def get_sensor_locations(graph: nx.Graph) -> list[dict[str, Any]]:
    """Return locations that have one or more sensor IDs assigned in the model."""
    return [
        {"id": node_id, **metadata}
        for node_id, metadata in graph.nodes(data=True)
        if metadata.get("sensor_ids") or metadata.get("sensor_id")
    ]


def get_sensor_registry(graph: nx.Graph) -> dict[str, str]:
    """Return configured sensor IDs mapped to their building location IDs."""
    registry: dict[str, str] = {}
    for location in get_sensor_locations(graph):
        sensor_ids = location.get("sensor_ids", [])
        if location.get("sensor_id"):
            sensor_ids = [*sensor_ids, location["sensor_id"]]
        for sensor_id in sensor_ids:
            if sensor_id in registry and registry[sensor_id] != location["id"]:
                raise ValueError(
                    f"Sensor {sensor_id!r} is assigned to multiple building locations"
                )
            registry[sensor_id] = location["id"]
    return registry


def _validate_coordinate(coordinate: Any, context: str) -> None:
    if not isinstance(coordinate, dict):
        raise ValueError(f"Coordinates for {context} must be an object with x and y")
    for axis in ("x", "y"):
        value = coordinate.get(axis)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Coordinate {axis} for {context} must be a number")
        if not math.isfinite(value):
            raise ValueError(f"Coordinate {axis} for {context} must be finite")
