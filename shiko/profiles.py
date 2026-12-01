"""Derived profiles: attributes with evidence, scoped gaps, and a self entity.

A profile is a *view* of canonical records, never a second source of truth. It
is rebuilt from memberships and memory metadata:

    memory.metadata["profile_attributes"] = {"payload_kg": 2.4, ...}

Rules enforced here:

* every attribute carries the memory that stated it and its event ids;
* a changed value moves the old one into `profile_states` instead of vanishing;
* a required-but-absent attribute becomes **one** gap row and **one** linked
  question, and a second rebuild reuses both;
* supplying the missing evidence retires the gap and answers its question, and a
  later rebuild does not reopen it;
* the designated self entity is a profile too; it is not the identity core.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from .properties import get_profile

__all__ = [
    "PROFILE_ATTRIBUTE_KEY",
    "attribute_evidence",
    "detect_gaps",
    "gap_signals",
    "list_gaps",
    "rebuild_profile",
    "self_profile",
    "set_self_entity",
]

PROFILE_ATTRIBUTE_KEY = "profile_attributes"
PROFILE_POLICY = "m7.profile.1"


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _members(store: Any, profile_id: str) -> list[tuple[str, str, str, float]]:
    return [
        (str(row[0]), str(row[1]), str(row[2] or "{}"), float(row[3] or 0.0))
        for row in store.read(
            "SELECT m.memory_id, m.learned_at, m.metadata_json, m.confidence "
            "FROM profile_memberships pm "
            "JOIN canonical_memories m ON m.memory_id = pm.memory_id "
            "WHERE pm.profile_id=? AND m.status='active' "
            "ORDER BY m.learned_at, m.memory_id",
            (profile_id,),
        )
    ]


def _event_ids(store: Any, memory_id: str) -> list[str]:
    return [
        str(row[0]) for row in store.read(
            "SELECT event_id FROM evidence_links WHERE memory_id=? ORDER BY created_at",
            (memory_id,),
        )
    ]


def attribute_evidence(store: Any, profile_id: str) -> list[dict[str, Any]]:
    return [
        {
            "profile_id": row[0], "attribute": row[1],
            "value": json.loads(row[2] or "null"), "confidence": row[3],
            "evidence": json.loads(row[4] or "[]"), "updated_at": row[5],
        }
        for row in store.read(
            "SELECT profile_id, attribute, value_json, confidence, evidence_json, "
            "updated_at FROM profile_attributes WHERE profile_id=? ORDER BY attribute",
            (profile_id,),
        )
    ]


def rebuild_profile(store: Any, owner_id: str, profile_id: str) -> dict[str, Any]:
    """Regenerate attributes, history and gap view from canonical memories."""
    profile = get_profile(store, profile_id)
    if profile is None:
        return {}
    current: dict[str, dict[str, Any]] = {}
    contradictions: list[dict[str, Any]] = []
    last_encountered = ""
    for memory_id, learned_at, metadata_json, confidence in _members(store, profile_id):
        try:
            metadata = json.loads(metadata_json or "{}")
        except (TypeError, ValueError):
            metadata = {}
        values = metadata.get(PROFILE_ATTRIBUTE_KEY) or {}
        if not isinstance(values, Mapping):
            continue
        last_encountered = max(last_encountered, learned_at)
        for name, value in values.items():
            attribute = str(name).strip()
            if not attribute:
                continue
            previous = current.get(attribute)
            if previous is not None and previous["value"] != value:
                with store.transaction() as conn:
                    conn.execute(
                        "INSERT INTO profile_states "
                        "(state_id, profile_id, attribute, value_json, valid_from, valid_to, "
                        "reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            _new_id("pst"), profile_id, attribute,
                            json.dumps(previous["value"]),
                            previous["learned_at"], learned_at,
                            "superseded by later evidence", _now(),
                        ),
                    )
            if previous is not None and previous["learned_at"] == learned_at and previous["value"] != value:
                contradictions.append({
                    "attribute": attribute, "values": [previous["value"], value],
                    "memory_ids": [previous["memory_id"], memory_id],
                })
            current[attribute] = {
                "value": value,
                "confidence": _clamp(confidence),
                "memory_id": memory_id,
                "learned_at": learned_at,
                "evidence": [{"memory_id": memory_id, "event_ids": _event_ids(store, memory_id)}],
            }

    with store.transaction() as conn:
        conn.execute("DELETE FROM profile_attributes WHERE profile_id=?", (profile_id,))
        for attribute, item in current.items():
            conn.execute(
                "INSERT INTO profile_attributes "
                "(profile_id, attribute, value_json, confidence, evidence_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    profile_id, attribute, json.dumps(item["value"]),
                    item["confidence"], json.dumps(item["evidence"]), _now(),
                ),
            )
    history = [
        {
            "attribute": row[0], "value": json.loads(row[1] or "null"),
            "valid_from": row[2], "valid_to": row[3], "reason": row[4],
        }
        for row in store.read(
            "SELECT attribute, value_json, valid_from, valid_to, reason FROM profile_states "
            "WHERE profile_id=? ORDER BY created_at", (profile_id,),
        )
    ]
    gaps = list_gaps(store, profile_id=profile_id, status="open")
    with store.transaction() as conn:
        conn.execute(
            "UPDATE profiles SET attributes_json=?, gaps_json=?, contradictions_json=?, "
            "historical_states_json=?, last_encountered=?, updated_at=? WHERE profile_id=?",
            (
                json.dumps({name: item["value"] for name, item in current.items()}),
                json.dumps([gap["attribute"] for gap in gaps]),
                json.dumps(contradictions),
                json.dumps(history),
                last_encountered or profile.get("last_encountered"),
                _now(), profile_id,
            ),
        )
    rebuilt = get_profile(store, profile_id) or profile
    rebuilt["attribute_evidence"] = attribute_evidence(store, profile_id)
    rebuilt["open_gaps"] = gaps
    return rebuilt


def _gap_row(row: Sequence[Any]) -> dict[str, Any]:
    return {
        "gap_id": row[0], "owner_id": row[1], "profile_id": row[2],
        "attribute": row[3], "reason": row[4],
        "contributing_memory_ids": json.loads(row[5] or "[]"),
        "status": row[6], "question_id": row[7], "created_at": row[8],
        "retired_at": row[9], "resolved_by": json.loads(row[10] or "[]"),
    }


def _gap(store: Any, gap_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT gap_id, owner_id, profile_id, attribute, reason, contributing_json, "
        "status, question_id, created_at, retired_at, resolved_by_json "
        "FROM profile_gaps WHERE gap_id=?", (gap_id,),
    )
    return _gap_row(row) if row else None


def list_gaps(
    store: Any, *, profile_id: str | None = None, status: str | None = "open",
    limit: int = 100,
) -> list[dict[str, Any]]:
    query = (
        "SELECT gap_id, owner_id, profile_id, attribute, reason, contributing_json, "
        "status, question_id, created_at, retired_at, resolved_by_json FROM profile_gaps"
    )
    clauses: list[str] = []
    params: list[Any] = []
    if profile_id:
        clauses.append("profile_id=?")
        params.append(profile_id)
    if status:
        clauses.append("status=?")
        params.append(status)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(int(limit))
    return [_gap_row(row) for row in store.read(query, tuple(params))]


def _open_gap(store: Any, profile_id: str, attribute: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT gap_id FROM profile_gaps WHERE profile_id=? AND attribute=? AND status='open'",
        (profile_id, attribute),
    )
    return _gap(store, str(row[0])) if row else None


def detect_gaps(
    engine: Any, profile_id: str, required: Iterable[str],
) -> list[dict[str, Any]]:
    """Turn required-but-absent attributes into one gap and one linked question."""
    profile = engine.get_profile(profile_id)
    if profile is None:
        return []
    attributes = {item["attribute"]: item for item in attribute_evidence(engine.store, profile_id)}
    contributing = [str(row[0]) for row in engine.store.read(
        "SELECT memory_id FROM profile_memberships WHERE profile_id=? ORDER BY created_at",
        (profile_id,),
    )]
    results: list[dict[str, Any]] = []
    for raw_name in required:
        name = str(raw_name).strip()
        if not name:
            continue
        existing = _open_gap(engine.store, profile_id, name)
        if name in attributes:
            if existing is None:
                continue
            resolved_by = [
                str(item["memory_id"]) for item in attributes[name]["evidence"]
            ]
            with engine.store.transaction() as conn:
                conn.execute(
                    "UPDATE profile_gaps SET status='retired', retired_at=?, "
                    "resolved_by_json=? WHERE gap_id=?",
                    (_now(), json.dumps(resolved_by), existing["gap_id"]),
                )
            if existing["question_id"]:
                engine.update_question_status(
                    str(existing["question_id"]), "answered",
                    resolution_ref=resolved_by[0] if resolved_by else None,
                )
            retired = _gap(engine.store, str(existing["gap_id"])) or existing
            results.append(retired)
            continue
        if existing is not None:
            results.append(existing)
            continue
        reason = (
            f"'{name}' is required for {profile.get('name') or profile_id} "
            f"but no linked memory states it"
        )
        gap_id = _new_id("gap")
        with engine.store.transaction() as conn:
            conn.execute(
                "INSERT INTO profile_gaps "
                "(gap_id, owner_id, profile_id, attribute, reason, contributing_json, "
                "status, created_at) VALUES (?, ?, ?, ?, ?, ?, 'open', ?)",
                (
                    gap_id, str(profile.get("owner_id") or engine.owner_id), profile_id,
                    name, reason, json.dumps(contributing), _now(),
                ),
            )
        anomaly = engine.record_anomaly(
            "missing_profile_attribute", reason,
            trigger_type="profile", trigger_ref=profile_id,
            scope=f"profile:{profile_id}",
            detail={"attribute": name, "gap_id": gap_id},
            severity=0.6, novelty=0.6, premise=contributing,
        )
        triage = engine._triage_anomaly(anomaly)
        question_id = str(triage.get("question_id") or "")
        with engine.store.transaction() as conn:
            conn.execute(
                "UPDATE profile_gaps SET question_id=? WHERE gap_id=?",
                (question_id or None, gap_id),
            )
        results.append(_gap(engine.store, gap_id) or {})
    return results


def gap_signals(engine: Any, profile_id: str) -> list[str]:
    return [item["attribute"] for item in list_gaps(
        engine.store, profile_id=profile_id, status="open",
    )]


def set_self_entity(store: Any, owner_id: str, profile_id: str) -> dict[str, Any] | None:
    # One owner per store, and the profiles table has no owner column: the
    # self flag is therefore store-scoped.
    with store.transaction() as conn:
        conn.execute("UPDATE profiles SET is_self=0")
        conn.execute(
            "UPDATE profiles SET is_self=1 WHERE profile_id=?",
            (profile_id,),
        )
    return get_profile(store, profile_id)


def self_profile(store: Any, owner_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT profile_id FROM profiles WHERE is_self=1 LIMIT 1"
    )
    return get_profile(store, str(row[0])) if row else None
