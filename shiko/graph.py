"""A derived, rebuildable association graph.

SQLite remains the truth. The graph is a cache used only for bounded expansion;
if it is stale or a seed is missing, the caller rebuilds it from the store. It
never owns a memory, never writes, and can be discarded at any time.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = ["AssociationEdge", "AssociationGraph"]


@dataclass(frozen=True)
class AssociationEdge:
    association_id: str
    source_id: str
    target_id: str
    relation_type: str
    weight: float
    confidence: float
    inhibition: float

    def other(self, node_id: str) -> str:
        return self.target_id if node_id == self.source_id else self.source_id


class AssociationGraph:
    def __init__(self, edges: list[AssociationEdge]) -> None:
        self.edges = tuple(edges)
        self._adjacency: dict[str, list[AssociationEdge]] = {}
        for edge in edges:
            self._adjacency.setdefault(edge.source_id, []).append(edge)
            if edge.target_id != edge.source_id:
                self._adjacency.setdefault(edge.target_id, []).append(edge)
        for items in self._adjacency.values():
            items.sort(key=lambda edge: (-abs(edge.weight), edge.association_id))

    @classmethod
    def from_store(cls, store: Any, *, now: datetime | None = None) -> "AssociationGraph":
        current = (now or datetime.now(timezone.utc)).isoformat().replace("+00:00", "Z")
        rows = store.read(
            "SELECT association_id, source_id, target_id, relation_type, weight, "
            "confidence, inhibition FROM associations "
            "WHERE source_kind='memory' AND target_kind='memory' "
            "AND (validity_to IS NULL OR validity_to > ?)",
            (current,),
        )
        return cls([
            AssociationEdge(
                association_id=str(row[0]), source_id=str(row[1]), target_id=str(row[2]),
                relation_type=str(row[3]), weight=float(row[4] or 0.0),
                confidence=float(row[5] or 0.5), inhibition=float(row[6] or 0.0),
            )
            for row in rows
        ])

    def has_node(self, node_id: str) -> bool:
        return node_id in self._adjacency

    def neighbors(self, node_id: str, *, limit: int = 8) -> list[AssociationEdge]:
        return self._adjacency.get(node_id, [])[: max(1, int(limit))]

    @property
    def node_count(self) -> int:
        return len(self._adjacency)

    @property
    def edge_count(self) -> int:
        return len(self.edges)
