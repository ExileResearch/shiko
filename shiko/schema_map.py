"""The property-group map: every group, its tables and the phase that owns it.

`memory-layers-v2.md` describes roughly four hundred properties. They are not
columns on one table; they are groups with different read/write behaviour,
different growth rates and different phases. This map is the contract tests
assert against, so a group cannot be added without an owner and a table cannot
appear without a group.
"""

from __future__ import annotations

from .storage import Store

PROPERTY_GROUPS: tuple[dict, ...] = (
    {
        "group": "identity", "tables": ("canonical_memories",), "phase": "2.1", "status": "present",
        "note": "stable id, kind, subject, status, revision pointer, learned time",
    },
    {
        "group": "classification", "tables": ("classifications",), "phase": "2.1", "status": "present",
        "note": "axis/value rows; one memory can be many things",
    },
    {
        "group": "provenance", "tables": ("evidence_links", "artifacts"), "phase": "2.1", "status": "present",
        "note": "role, span, independence root, artifact hash and size",
    },
    {
        "group": "temporal", "tables": ("memory_temporal",), "phase": "2.1", "status": "present",
        "note": "event time, validity interval, granularity",
    },
    {
        "group": "revisions", "tables": ("memory_revisions",), "phase": "2.1", "status": "present",
        "note": "knowledge evolution with policy and source event",
    },
    {
        "group": "lifecycle", "tables": ("memory_events", "memory_event_rollups"), "phase": "2.5", "status": "present",
        "note": "bounded raw events plus daily rollups",
    },
    {
        "group": "dynamics", "tables": ("memory_dynamics",), "phase": "2.5", "status": "present",
        "note": "activation, strength, reinforcement, decay; evaluated lazily",
    },
    {
        "group": "affect", "tables": ("memory_affect",), "phase": "8.1", "status": "present",
        "note": "VAD with NULL for unknown and 0.0 for a measurement",
    },
    {
        "group": "entities", "tables": ("entity_refs",), "phase": "7.2", "status": "partial",
        "note": "entity references exist; profiles and memberships arrive in 7.2",
    },
    {
        "group": "associations", "tables": ("associations",), "phase": "3.5", "status": "present",
        "note": "typed weighted edges; dynamics arrive in 5.1",
    },
    {
        "group": "vectors", "tables": ("memory_vectors",), "phase": "3.4", "status": "present",
        "note": "dense semantic vectors keyed by model, dimension and version; rebuildable",
    },
    {
        "group": "lexical", "tables": ("memory_fts",), "phase": "3.4", "status": "present",
        "note": "FTS5/BM25 index over canonical revision content",
    },
    {
        "group": "context", "tables": ("memory_context",), "phase": "3.5", "status": "present",
        "note": "encoding circumstances, goals and state; semantics in 8.1",
    },
    {
        "group": "predictions", "tables": ("memory_predictions",), "phase": "3.5", "status": "present",
        "note": "expectations, error, novelty and surprise; semantics in 8.2",
    },
    {
        "group": "intentions", "tables": ("memory_intentions",), "phase": "3.5", "status": "present",
        "note": "prospective triggers and completion evidence; semantics in 8.2",
    },
    {
        "group": "profiles", "tables": ("profiles", "profile_memberships"), "phase": "3.5", "status": "present",
        "note": "entity representations and memberships; derivation in 7.2",
    },
    {
        "group": "access", "tables": ("memory_access",), "phase": "3.5", "status": "present",
        "note": "counters, last-used timestamps, utility and inhibition",
    },
    {
        "group": "sensory", "tables": ("memory_sensory",), "phase": "3.5", "status": "present",
        "note": "modality references; encoders and recall in 8.3",
    },
)


def schema_map(store: Store) -> list[dict]:
    """Return the map with a live check for each present table."""
    present: set[str] = {
        str(row[0])
        for row in store.read(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    result: list[dict] = []
    for group in PROPERTY_GROUPS:
        tables = tuple(group["tables"])
        result.append({
            **group,
            "tables": tables,
            "tables_present": all(table in present for table in tables),
        })
    return result


def missing_present_tables(store: Store) -> list[str]:
    """Tables that a present group claims but the store lacks."""
    return [
        table
        for group in schema_map(store)
        if group["status"] == "present"
        for table in group["tables"]
        if not group["tables_present"]
    ]
