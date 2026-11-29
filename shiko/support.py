"""Structural support grading for derived associations.

Grading is diagnostic: it does not rewrite canonical confidence, evidence
counts or endpoint rows. It asks three bounded questions on a graph snapshot
and records the answer, the graph generation and the test inputs.
"""

from __future__ import annotations

import statistics
from typing import Any

__all__ = [
    "GRADE_RANK",
    "GRADEABLE_RELATIONS",
    "SUPPORT_FACTORS",
    "grade_association",
    "support_factor",
    "support_rank",
]

GRADEABLE_RELATIONS = frozenset({
    "causal", "causes", "caused_by", "contrast", "competes", "competition",
    "contradicts", "inhibits", "prevents", "prevented", "blocked_by",
})
GRADE_RANK = {"F": 0, "C": 1, "B": 2, "A": 3, "inconclusive": -1}
SUPPORT_FACTORS = {"A": 1.0, "B": 0.8, "C": 0.4, "F": 0.15, "inconclusive": 0.5}


def support_rank(grade: str | None) -> int:
    return GRADE_RANK.get(str(grade or ""), -2)


def support_factor(grade: str | None) -> float:
    return SUPPORT_FACTORS.get(str(grade or ""), 1.0)


def grade_association(
    association: dict[str, Any], graph: Any, *, generation: str = "",
    seed: int = 7, max_depth: int = 2,
) -> dict[str, Any]:
    """Return a deterministic structural-support decision for one edge."""
    relation = str(association.get("relation_type") or "")
    source = str(association.get("source_id") or "")
    target = str(association.get("target_id") or "")
    association_id = str(association.get("association_id") or "")
    base = {
        "association_id": association_id,
        "relation_type": relation,
        "source_id": source,
        "target_id": target,
        "generation": generation,
        "seed": int(seed),
        "policy_version": "m5.support.1",
    }
    if relation not in GRADEABLE_RELATIONS:
        return {
            **base, "grade": "not_applicable",
            "tests": {}, "reason": "relation type is not causal or contrastive",
            "graph_nodes": graph.node_count, "graph_edges": graph.edge_count,
        }
    if source not in graph.nodes or target not in graph.nodes or graph.node_count < 4:
        return {
            **base, "grade": "inconclusive",
            "tests": {}, "reason": "graph context is too sparse",
            "graph_nodes": graph.node_count, "graph_edges": graph.edge_count,
        }

    overlap = _neighbour_overlap(graph, source, target, association_id)
    redundancy = _path_redundancy(graph, source, target, association_id, max_depth=max_depth)
    specificity = _activation_specificity(graph, source, target)
    tests = {
        "neighbour_overlap": overlap,
        "path_redundancy": redundancy,
        "activation_specificity": specificity,
    }
    if not overlap["context"]:
        return {
            **base, "grade": "inconclusive", "tests": tests,
            "reason": "endpoints lack enough neighbour context",
            "graph_nodes": graph.node_count, "graph_edges": graph.edge_count,
        }
    passed = sum(1 for item in tests.values() if item["passed"])
    grade = {3: "A", 2: "B", 1: "C", 0: "F"}[passed]
    return {
        **base, "grade": grade, "tests": tests, "passed": passed,
        "support_ratio": passed / 3.0,
        "graph_nodes": graph.node_count, "graph_edges": graph.edge_count,
        "reason": f"{passed}/3 structural support tests passed",
    }


def _neighbour_overlap(
    graph: Any, source: str, target: str, association_id: str,
) -> dict[str, Any]:
    left = {
        edge.other(source) for edge in graph.neighbors(source, limit=500)
        if edge.association_id != association_id and edge.other(source) != target
    }
    right = {
        edge.other(target) for edge in graph.neighbors(target, limit=500)
        if edge.association_id != association_id and edge.other(target) != source
    }
    shared = left & right
    union = left | right
    ratio = len(shared) / len(union) if union else 0.0
    return {
        "passed": bool(shared),
        "context": bool(left and right),
        "source_neighbours": sorted(left),
        "target_neighbours": sorted(right),
        "shared": sorted(shared),
        "jaccard": ratio,
    }


def _path_redundancy(
    graph: Any, source: str, target: str, association_id: str, *, max_depth: int,
) -> dict[str, Any]:
    queue: list[tuple[str, list[dict[str, Any]], set[str]]] = [(source, [], {source})]
    paths: list[list[dict[str, Any]]] = []
    for _ in range(max_depth):
        next_queue: list[tuple[str, list[dict[str, Any]], set[str]]] = []
        for node, path, visited in queue:
            for edge in graph.neighbors(node, limit=500):
                if edge.association_id == association_id:
                    continue
                neighbor = edge.other(node)
                if neighbor in visited:
                    continue
                step = {
                    "association_id": edge.association_id,
                    "relation": edge.relation_type,
                    "from": edge.source_id,
                    "to": edge.target_id,
                    "weight": edge.weight,
                }
                if neighbor == target:
                    paths.append([*path, step])
                    continue
                next_queue.append((neighbor, [*path, step], {*visited, neighbor}))
        queue = next_queue
        if paths:
            break
    paths.sort(key=lambda item: (len(item), item[-1]["association_id"]))
    return {
        "passed": bool(paths),
        "paths": paths[:5],
        "alternative_paths": len(paths),
        "max_depth": max_depth,
    }


def _activation_specificity(graph: Any, source: str, target: str) -> dict[str, Any]:
    reach = _spread(graph, source, depth=2)
    target_value = float(reach.get(target, 0.0))
    target_degree = graph.degree(target)
    peers = [
        node for node in graph.nodes
        if node not in {source, target} and graph.degree(node) == target_degree
    ]
    baseline = statistics.fmean(reach.get(node, 0.0) for node in peers) if peers else 0.0
    margin = target_value - baseline
    return {
        "passed": bool(peers and target_value > 0.0 and margin > 0.05),
        "target_activation": target_value,
        "baseline_activation": baseline,
        "margin": margin,
        "target_degree": target_degree,
        "peer_count": len(peers),
        "peer_nodes": sorted(peers),
    }


def _spread(graph: Any, source: str, *, depth: int = 2) -> dict[str, float]:
    values: dict[str, float] = {source: 1.0}
    frontier = {source}
    for hop in range(1, depth + 1):
        next_frontier: set[str] = set()
        decay = 0.5 ** hop
        for node in frontier:
            for edge in graph.neighbors(node, limit=500):
                neighbor = edge.other(node)
                contribution = max(0.0, abs(edge.effect)) * decay
                if contribution <= 0:
                    continue
                values[neighbor] = min(1.0, values.get(neighbor, 0.0) + contribution)
                next_frontier.add(neighbor)
        frontier = next_frontier
        if not frontier:
            break
    return values
