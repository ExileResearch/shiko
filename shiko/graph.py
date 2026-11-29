"""A derived, rebuildable association graph.

SQLite remains the truth. The graph is a cache used only for bounded expansion;
if it is stale or a seed is missing, the caller rebuilds it from the store. It
never owns a memory, never writes, and can be discarded at any time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

__all__ = ["AssociationEdge", "AssociationGraph", "SYMMETRIC_RELATIONS"]

SYMMETRIC_RELATIONS = frozenset({
    "semantic", "co_activation", "similar", "related", "part_of",
})
INHIBITORY_RELATIONS = frozenset({
    "competes", "competition", "contrast", "contradicts", "inhibits",
    "prevents", "prevented", "blocked_by",
})


@dataclass(frozen=True)
class AssociationEdge:
    association_id: str
    source_id: str
    target_id: str
    relation_type: str
    weight: float
    confidence: float
    inhibition: float
    directed: bool = True
    provenance: dict[str, Any] = field(default_factory=dict)
    support_grade: str | None = None

    @property
    def evidence_ids(self) -> tuple[str, ...]:
        values = self.provenance.get("evidence_ids") if isinstance(self.provenance, dict) else None
        if isinstance(values, str):
            return (values,)
        if isinstance(values, (list, tuple)):
            return tuple(str(value) for value in values if value)
        return ()

    @property
    def inhibitory(self) -> bool:
        return self.relation_type in INHIBITORY_RELATIONS or self.weight < 0

    @property
    def effect(self) -> float:
        """Signed activation carried by this edge, before hop attenuation."""
        payload = abs(float(self.weight or 0.0)) * float(self.confidence or 0.5)
        payload *= max(0.0, 1.0 - min(1.0, float(self.inhibition or 0.0)))
        return -payload if self.inhibitory else payload

    def other(self, node_id: str) -> str:
        return self.target_id if node_id == self.source_id else self.source_id

    def accepts(self, node_id: str) -> bool:
        """Whether this edge may be traversed from ``node_id``."""
        if node_id == self.source_id:
            return True
        if node_id == self.target_id:
            return not self.directed or self.relation_type in SYMMETRIC_RELATIONS
        return False


class AssociationGraph:
    def __init__(self, edges: list[AssociationEdge]) -> None:
        self.edges = tuple(edges)
        self._adjacency: dict[str, list[AssociationEdge]] = {}
        for edge in edges:
            for node in (edge.source_id, edge.target_id):
                if edge.accepts(node):
                    self._adjacency.setdefault(node, []).append(edge)
        for items in self._adjacency.values():
            items.sort(key=lambda edge: (-abs(edge.effect), edge.association_id))

    @classmethod
    def from_store(cls, store: Any, *, now: datetime | None = None) -> "AssociationGraph":
        current = (now or datetime.now(timezone.utc)).isoformat().replace("+00:00", "Z")
        rows = store.read(
            "SELECT association_id, source_id, target_id, relation_type, weight, "
            "confidence, inhibition, directed, provenance_json, support_grade FROM associations "
            "WHERE source_kind='memory' AND target_kind='memory' "
            "AND (validity_to IS NULL OR validity_to > ?)",
            (current,),
        )
        edges: list[AssociationEdge] = []
        for row in rows:
            try:
                provenance = json.loads(row[8] or "{}")
            except (TypeError, ValueError):
                provenance = {}
            if not isinstance(provenance, dict):
                provenance = {}
            edges.append(AssociationEdge(
                association_id=str(row[0]), source_id=str(row[1]), target_id=str(row[2]),
                relation_type=str(row[3]), weight=float(row[4] or 0.0),
                confidence=float(row[5] or 0.5), inhibition=float(row[6] or 0.0),
                directed=bool(row[7]), provenance=provenance,
                support_grade=str(row[9]) if row[9] is not None else None,
            ))
        return cls(edges)

    def has_node(self, node_id: str) -> bool:
        return node_id in self._adjacency

    def degree(self, node_id: str) -> int:
        return len({edge.other(node_id) for edge in self._adjacency.get(node_id, [])})

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(sorted(self._adjacency))

    def neighbors(self, node_id: str, *, limit: int = 8) -> list[AssociationEdge]:
        return [
            edge for edge in self._adjacency.get(node_id, [])[: max(1, int(limit))]
            if edge.accepts(node_id)
        ]

    @property
    def node_count(self) -> int:
        return len(self._adjacency)

    @property
    def edge_count(self) -> int:
        return len(self.edges)
