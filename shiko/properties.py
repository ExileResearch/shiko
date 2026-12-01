"""The full core property groups.

Each group is a sparse table keyed by a canonical memory (or an association id).
A missing row means every property in that group is unknown; a present row keeps
NULL for an unknown field and a real value for a measured zero. Later phases fill
semantics (association dynamics, prospective triggers, profile derivation); the
storage shape exists now so a memory captured today is not missing fields later.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Mapping

from .errors import ShikoError
from .dynamics import effective_activation as _effective_activation
from .storage import Store, new_id


class PropertyError(ShikoError, ValueError):
    code = "property.invalid"


CONTEXT_FIELDS = {
    "encoding_context": "encoding_context",
    "state": "state_json",
    "goals": "goals_json",
    "tasks": "tasks_json",
    "active_memory_ids": "active_memory_ids_json",
    "environment": "environment",
    "sensory_refs": "sensory_refs_json",
    "capabilities": "capabilities_json",
    "context_specificity": "context_specificity",
    "context_generality": "context_generality",
}
PREDICTION_FIELDS = {
    "expected_outcome": "expected_outcome",
    "observed_outcome": "observed_outcome",
    "prediction_error": "prediction_error",
    "prediction_confidence": "prediction_confidence",
    "novelty": "novelty",
    "surprise": "surprise",
    "information_gain": "information_gain",
    "anomaly": "anomaly",
    "knowledge_gap": "knowledge_gap",
    "curiosity": "curiosity",
    "unresolved_questions": "unresolved_questions_json",
    "counterfactual_refs": "counterfactual_refs_json",
}
INTENTION_FIELDS = {
    "memory_id": "memory_id",
    "intention": "intention",
    "triggers": "triggers_json",
    "preconditions": "preconditions_json",
    "target_entities": "target_entities_json",
    "priority": "priority",
    "status": "status",
    "intended_outcome": "intended_outcome",
    "completion_evidence": "completion_evidence_json",
    "execution_history": "execution_history_json",
    "dependencies": "dependencies_json",
    "deadline": "deadline",
}
ASSOCIATION_FIELDS = {
    "source_id": "source_id",
    "source_kind": "source_kind",
    "target_id": "target_id",
    "target_kind": "target_kind",
    "relation_type": "relation_type",
    "directed": "directed",
    "weight": "weight",
    "confidence": "confidence",
    "activation": "activation",
    "reinforcement": "reinforcement",
    "utility": "utility",
    "decay_rate": "decay_rate",
    "plasticity": "plasticity",
    "inhibition": "inhibition",
    "context": "context_json",
    "provenance": "provenance_json",
    "validity_from": "validity_from",
    "validity_to": "validity_to",
    "traversal_count": "traversal_count",
    "retrieval_count": "retrieval_count",
    "injection_count": "injection_count",
    "utilization_count": "utilization_count",
    "successful_use_count": "successful_use_count",
    "failed_recall_count": "failed_recall_count",
    "outcome_count": "outcome_count",
    "unknown_feedback_count": "unknown_feedback_count",
    "last_traversed": "last_traversed",
    "last_reinforced": "last_reinforced",
    "last_retrieved": "last_retrieved",
    "last_injected": "last_injected",
    "last_used": "last_used",
    "last_feedback": "last_feedback",
    "support_grade": "support_grade",
    "support_detail": "support_detail_json",
    "support_graded_at": "support_graded_at",
}
ACCESS_FIELDS = {
    "utility": "utility",
    "recall_difficulty": "recall_difficulty",
    "familiarity": "familiarity",
    "inhibition": "inhibition",
    "plasticity": "plasticity",
    "stability": "stability",
    "retrieval_threshold": "retrieval_threshold",
    "interference": "interference",
    "expiry": "expiry",
    "outcome_count": "outcome_count",
    "unknown_feedback_count": "unknown_feedback_count",
    "last_used": "last_used",
    "last_feedback": "last_feedback",
}


def set_context(store: Store, memory_id: str, **fields: Any) -> dict[str, Any]:
    _require_memory(store, memory_id)
    _upsert(store, "memory_context", "memory_id", memory_id, fields, CONTEXT_FIELDS)
    return get_context(store, memory_id) or {}


def get_context(store: Store, memory_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT memory_id, encoding_context, state_json, goals_json, tasks_json, "
        "active_memory_ids_json, environment, sensory_refs_json, capabilities_json, "
        "context_specificity, context_generality FROM memory_context WHERE memory_id=?",
        (memory_id,),
    )
    if row is None:
        return None
    return {
        "memory_id": row[0], "encoding_context": row[1],
        "state": _load(row[2]), "goals": _load(row[3]), "tasks": _load(row[4]),
        "active_memory_ids": _load(row[5]), "environment": row[6],
        "sensory_refs": _load(row[7]), "capabilities": _load(row[8]),
        "context_specificity": row[9], "context_generality": row[10],
    }


def set_prediction(store: Store, memory_id: str, **fields: Any) -> dict[str, Any]:
    _require_memory(store, memory_id)
    _upsert(store, "memory_predictions", "memory_id", memory_id, fields, PREDICTION_FIELDS)
    return get_prediction(store, memory_id) or {}


def get_prediction(store: Store, memory_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT memory_id, expected_outcome, observed_outcome, prediction_error, "
        "prediction_confidence, novelty, surprise, information_gain, anomaly, "
        "knowledge_gap, curiosity, unresolved_questions_json, counterfactual_refs_json "
        "FROM memory_predictions WHERE memory_id=?",
        (memory_id,),
    )
    if row is None:
        return None
    return {
        "memory_id": row[0], "expected_outcome": row[1], "observed_outcome": row[2],
        "prediction_error": row[3], "prediction_confidence": row[4], "novelty": row[5],
        "surprise": row[6], "information_gain": row[7], "anomaly": row[8],
        "knowledge_gap": row[9], "curiosity": row[10],
        "unresolved_questions": _load(row[11]), "counterfactual_refs": _load(row[12]),
    }


def add_intention(store: Store, intention: str, **fields: Any) -> dict[str, Any]:
    if not str(intention or "").strip():
        raise PropertyError("intention text is required")
    if "memory_id" in fields and fields["memory_id"]:
        _require_memory(store, str(fields["memory_id"]))
    intention_id = new_id("int")
    now = _now()
    values = {"memory_id": fields.pop("memory_id", None), "intention": str(intention).strip()}
    values.update({key: value for key, value in fields.items() if key in INTENTION_FIELDS})
    values.setdefault("status", "pending")
    columns = ["intention_id", *[INTENTION_FIELDS[key] for key in values], "created_at", "updated_at"]
    params: list[Any] = [intention_id]
    params.extend(_encode(key, value) for key, value in values.items())
    params.extend([now, now])
    with store.transaction() as conn:
        conn.execute(
            f"INSERT INTO memory_intentions ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)})",
            tuple(params),
        )
    return get_intention(store, intention_id) or {}


def update_intention(store: Store, intention_id: str, **fields: Any) -> dict[str, Any]:
    updates = {key: value for key, value in fields.items() if key in INTENTION_FIELDS}
    if not updates:
        return get_intention(store, intention_id) or {}
    assignments = ", ".join(f"{INTENTION_FIELDS[key]}=?" for key in updates)
    params = [_encode(key, value) for key, value in updates.items()]
    with store.transaction() as conn:
        conn.execute(
            f"UPDATE memory_intentions SET {assignments}, updated_at=? WHERE intention_id=?",
            (*params, _now(), intention_id),
        )
    return get_intention(store, intention_id) or {}


def get_intention(store: Store, intention_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT intention_id, memory_id, intention, triggers_json, preconditions_json, "
        "target_entities_json, priority, status, intended_outcome, completion_evidence_json, "
        "execution_history_json, dependencies_json, deadline, created_at, updated_at "
        "FROM memory_intentions WHERE intention_id=?",
        (intention_id,),
    )
    return _intention_row(row) if row else None


def intentions(
    store: Store, *, status: str | None = None, memory_id: str | None = None, limit: int = 50,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("status=?")
        params.append(status)
    if memory_id:
        clauses.append("memory_id=?")
        params.append(memory_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    rows = store.read(
        "SELECT intention_id, memory_id, intention, triggers_json, preconditions_json, "
        "target_entities_json, priority, status, intended_outcome, completion_evidence_json, "
        "execution_history_json, dependencies_json, deadline, created_at, updated_at "
        f"FROM memory_intentions {where} ORDER BY priority DESC, created_at LIMIT ?",
        tuple(params),
    )
    return [_intention_row(row) for row in rows]


def add_association(
    store: Store,
    source_id: str,
    target_id: str,
    *,
    relation_type: str = "semantic",
    source_kind: str = "memory",
    target_kind: str = "memory",
    **fields: Any,
) -> dict[str, Any]:
    if not str(source_id or "").strip() or not str(target_id or "").strip():
        raise PropertyError("association endpoints are required")
    if source_kind == "memory":
        _require_memory(store, source_id)
    if target_kind == "memory":
        _require_memory(store, target_id)
    association_id = new_id("assoc")
    now = _now()
    values = {
        "source_id": source_id, "source_kind": source_kind,
        "target_id": target_id, "target_kind": target_kind,
        "relation_type": relation_type,
    }
    values.update({key: value for key, value in fields.items() if key in ASSOCIATION_FIELDS})
    columns = ["association_id", *[ASSOCIATION_FIELDS[key] for key in values], "created_at", "updated_at"]
    params: list[Any] = [association_id]
    params.extend(_encode(key, value) for key, value in values.items())
    params.extend([now, now])
    conflict_updates = [
        f"{ASSOCIATION_FIELDS[key]}=excluded.{ASSOCIATION_FIELDS[key]}"
        for key in fields if key in ASSOCIATION_FIELDS
    ]
    conflict_sql = ", ".join(conflict_updates + ["updated_at=excluded.updated_at"])
    with store.transaction() as conn:
        conn.execute(
            f"INSERT INTO associations ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' for _ in columns)}) "
            f"ON CONFLICT(source_id, target_id, relation_type) DO UPDATE SET {conflict_sql}",
            tuple(params),
        )
        row = conn.execute(
            "SELECT association_id FROM associations WHERE source_id=? AND target_id=? AND relation_type=?",
            (source_id, target_id, relation_type),
        ).fetchone()
    return get_association(store, str(row[0])) or {}


def update_association(store: Store, association_id: str, **fields: Any) -> dict[str, Any]:
    updates = {key: value for key, value in fields.items() if key in ASSOCIATION_FIELDS}
    if not updates:
        return get_association(store, association_id) or {}
    assignments = ", ".join(f"{ASSOCIATION_FIELDS[key]}=?" for key in updates)
    params = [_encode(key, value) for key, value in updates.items()]
    with store.transaction() as conn:
        conn.execute(
            f"UPDATE associations SET {assignments}, updated_at=? WHERE association_id=?",
            (*params, _now(), association_id),
        )
    return get_association(store, association_id) or {}


def get_association(store: Store, association_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT association_id, source_id, source_kind, target_id, target_kind, relation_type, "
        "directed, weight, confidence, activation, reinforcement, utility, decay_rate, "
        "plasticity, inhibition, context_json, provenance_json, validity_from, validity_to, "
        "traversal_count, last_traversed, last_reinforced, retrieval_count, injection_count, "
        "utilization_count, successful_use_count, failed_recall_count, outcome_count, "
        "unknown_feedback_count, last_retrieved, last_injected, last_used, last_feedback, "
        "support_grade, support_detail_json, support_graded_at, "
        "created_at, updated_at "
        "FROM associations WHERE association_id=?",
        (association_id,),
    )
    return _association_row(row) if row else None


def effective_association(
    store: Store, association_id: str, *, at: datetime | None = None,
) -> dict[str, Any] | None:
    """Evaluate an edge's decayed weight and activation without writing."""
    record = get_association(store, association_id)
    if record is None:
        return None
    moment = at or datetime.now(timezone.utc)
    weight_last = _parse_time(record.get("last_reinforced") or record.get("created_at"))
    activation_last = _parse_time(record.get("updated_at") or record.get("created_at"))
    return {
        **record,
        "effective_weight": _effective_activation(
            record.get("weight"), record.get("decay_rate"), weight_last, moment,
        ),
        "effective_activation": _effective_activation(
            record.get("activation"), record.get("decay_rate"), activation_last, moment,
        ),
    }


def associations_for(store: Store, memory_id: str, *, direction: str = "both") -> list[dict[str, Any]]:
    if direction == "out":
        where, params = "source_id=?", (memory_id,)
    elif direction == "in":
        where, params = "target_id=?", (memory_id,)
    else:
        where, params = "(source_id=? OR target_id=?)", (memory_id, memory_id)
    rows = store.read(
        "SELECT association_id, source_id, source_kind, target_id, target_kind, relation_type, "
        "directed, weight, confidence, activation, reinforcement, utility, decay_rate, "
        "plasticity, inhibition, context_json, provenance_json, validity_from, validity_to, "
        "traversal_count, last_traversed, last_reinforced, retrieval_count, injection_count, "
        "utilization_count, successful_use_count, failed_recall_count, outcome_count, "
        "unknown_feedback_count, last_retrieved, last_injected, last_used, last_feedback, "
        "support_grade, support_detail_json, support_graded_at, "
        "created_at, updated_at "
        f"FROM associations WHERE {where} ORDER BY created_at",
        params,
    )
    return [_association_row(row) for row in rows]


def touch_association(
    store: Store, association_id: str, *, traversed: bool = False, reinforced: bool = False,
) -> dict[str, Any]:
    now = _now()
    with store.transaction() as conn:
        conn.execute(
            "UPDATE associations SET "
            "traversal_count=traversal_count + ?, "
            "retrieval_count=retrieval_count + ?, "
            "last_traversed=CASE WHEN ? THEN ? ELSE last_traversed END, "
            "last_retrieved=CASE WHEN ? THEN ? ELSE last_retrieved END, "
            "last_reinforced=CASE WHEN ? THEN ? ELSE last_reinforced END, updated_at=? "
            "WHERE association_id=?",
            (1 if traversed else 0, 1 if traversed else 0,
             1 if traversed else 0, now, 1 if traversed else 0, now,
             1 if reinforced else 0, now, now, association_id),
        )
    return get_association(store, association_id) or {}


def register_profile(
    store: Store,
    name: str,
    entity_type: str,
    *,
    entity_id: str | None = None,
    attributes: Mapping[str, Any] | None = None,
    aliases: list[str] | None = None,
    summary: str | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    if not str(name or "").strip():
        raise PropertyError("profile name is required")
    profile_id = new_id("prof")
    now = _now()
    with store.transaction() as conn:
        conn.execute(
            """
            INSERT INTO profiles
                (profile_id, entity_id, name, entity_type, summary, confidence, attributes_json,
                 aliases_json, contradictions_json, gaps_json, pending_intentions_json,
                 historical_states_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, ?, ?)
            """,
            (
                profile_id, entity_id, str(name).strip(), str(entity_type).strip(), summary,
                confidence, _json(attributes), _json(aliases or []), now, now,
            ),
        )
    return get_profile(store, profile_id) or {}


def link_profile_memory(
    store: Store, profile_id: str, memory_id: str, *, role: str = "supports",
    confidence: float | None = None,
) -> None:
    _require_memory(store, memory_id)
    with store.transaction() as conn:
        if conn.execute("SELECT 1 FROM profiles WHERE profile_id=?", (profile_id,)).fetchone() is None:
            raise PropertyError("unknown profile", detail={"profile_id": profile_id})
        conn.execute(
            "INSERT OR IGNORE INTO profile_memberships "
            "(profile_id, memory_id, role, confidence, created_at) VALUES (?, ?, ?, ?, ?)",
            (profile_id, memory_id, role, confidence, _now()),
        )


def get_profile(store: Store, profile_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT profile_id, entity_id, name, entity_type, summary, confidence, attributes_json, "
        "aliases_json, contradictions_json, gaps_json, pending_intentions_json, "
        "historical_states_json, last_encountered, created_at, updated_at, is_self "
        "FROM profiles WHERE profile_id=?",
        (profile_id,),
    )
    if row is None:
        return None
    memberships = [
        {"memory_id": item[0], "role": item[1], "confidence": item[2]}
        for item in store.read(
            "SELECT memory_id, role, confidence FROM profile_memberships "
            "WHERE profile_id=? ORDER BY created_at", (profile_id,),
        )
    ]
    return {
        "profile_id": row[0], "entity_id": row[1], "name": row[2], "entity_type": row[3],
        "summary": row[4], "confidence": row[5], "attributes": _load(row[6]),
        "aliases": _load(row[7]), "contradictions": _load(row[8]), "gaps": _load(row[9]),
        "pending_intentions": _load(row[10]), "historical_states": _load(row[11]),
        "last_encountered": row[12], "created_at": row[13], "updated_at": row[14],
        "is_self": bool(row[15]),
        "memberships": memberships,
    }


def profiles_for_memory(store: Store, memory_id: str) -> list[str]:
    return [
        row[0] for row in store.read(
            "SELECT profile_id FROM profile_memberships WHERE memory_id=? ORDER BY profile_id",
            (memory_id,),
        )
    ]


def record_access(
    store: Store,
    memory_id: str,
    *,
    recalled: bool = False,
    injected: bool = False,
    used: bool = False,
    successful: bool = False,
    failed: bool = False,
    feedback: str | None = None,
    at: datetime | None = None,
    session_id: str = "",
    turn: int | None = None,
    policy_version: str | None = None,
    **fields: Any,
) -> dict[str, Any]:
    _require_memory(store, memory_id)
    moment = _iso(at or datetime.now(timezone.utc))
    used, successful, failed, feedback = _feedback_flags(
        used=used, successful=successful, failed=failed, feedback=feedback,
    )
    updates = {key: value for key, value in fields.items() if key in ACCESS_FIELDS}
    if (successful or failed) and "utility" not in updates:
        current = get_access(store, memory_id)
        utility = float(current.get("utility") or 0.0) if current else 0.0
        if successful and not failed:
            utility = min(1.0, utility + 0.1 * (1.0 - utility))
        elif failed and not successful:
            utility = max(0.0, utility - 0.1 * max(0.1, utility))
        updates["utility"] = utility
    signals = _access_signals(recalled, injected, used, successful, failed, feedback)
    with store.transaction() as conn:
        conn.execute(
            "INSERT INTO memory_access (memory_id, updated_at) VALUES (?, ?) "
            "ON CONFLICT(memory_id) DO NOTHING",
            (memory_id, moment),
        )
        conn.execute(
            """
            UPDATE memory_access SET
                retrieval_count = retrieval_count + ?,
                injection_count = injection_count + ?,
                utilization_count = utilization_count + ?,
                successful_use_count = successful_use_count + ?,
                failed_recall_count = failed_recall_count + ?,
                outcome_count = outcome_count + ?,
                unknown_feedback_count = unknown_feedback_count + ?,
                last_recalled = CASE WHEN ? THEN ? ELSE last_recalled END,
                last_injected = CASE WHEN ? THEN ? ELSE last_injected END,
                last_activated = CASE WHEN ? THEN ? ELSE last_activated END,
                last_used = CASE WHEN ? THEN ? ELSE last_used END,
                last_feedback = COALESCE(?, last_feedback),
                updated_at = ?
            WHERE memory_id = ?
            """,
            (
                1 if recalled else 0, 1 if injected else 0, 1 if used else 0,
                1 if successful else 0, 1 if failed else 0,
                1 if (successful or failed) else 0,
                1 if feedback == "unknown" else 0,
                1 if recalled else 0, moment, 1 if injected else 0, moment,
                1 if (recalled or injected) else 0, moment,
                1 if used else 0, moment, feedback, moment, memory_id,
            ),
        )
        if updates:
            assignments = ", ".join(f"{ACCESS_FIELDS[key]}=?" for key in updates)
            params = [_encode(key, value) for key, value in updates.items()]
            conn.execute(
                f"UPDATE memory_access SET {assignments}, updated_at=? WHERE memory_id=?",
                (*params, moment, memory_id),
            )
        _append_access_events(
            conn, store.owner_id, moment, session_id=session_id, turn=turn,
            memory_id=memory_id, association_id=None, signals=signals,
            policy_version=policy_version,
        )
    return get_access(store, memory_id) or {}


def record_association_access(
    store: Store,
    association_id: str,
    *,
    retrieved: bool = False,
    injected: bool = False,
    used: bool = False,
    successful: bool = False,
    failed: bool = False,
    feedback: str | None = None,
    at: datetime | None = None,
    session_id: str = "",
    turn: int | None = None,
    policy_version: str | None = None,
) -> dict[str, Any]:
    """Record access to an edge without treating traversal as evidence."""
    if store.read_one("SELECT 1 FROM associations WHERE association_id=?", (association_id,)) is None:
        raise PropertyError("unknown association", detail={"association_id": association_id})
    moment = _iso(at or datetime.now(timezone.utc))
    used, successful, failed, feedback = _feedback_flags(
        used=used, successful=successful, failed=failed, feedback=feedback,
    )
    signals = _access_signals(retrieved, injected, used, successful, failed, feedback)
    utility_update = None
    if successful or failed:
        current_edge = get_association(store, association_id) or {}
        utility = float(current_edge.get("utility") or 0.0)
        if successful and not failed:
            utility = min(1.0, utility + 0.1 * (1.0 - utility))
        elif failed and not successful:
            utility = max(0.0, utility - 0.1 * max(0.1, utility))
        utility_update = utility
    with store.transaction() as conn:
        conn.execute(
            """
            UPDATE associations SET
                retrieval_count = retrieval_count + ?,
                injection_count = injection_count + ?,
                utilization_count = utilization_count + ?,
                successful_use_count = successful_use_count + ?,
                failed_recall_count = failed_recall_count + ?,
                outcome_count = outcome_count + ?,
                unknown_feedback_count = unknown_feedback_count + ?,
                last_retrieved = CASE WHEN ? THEN ? ELSE last_retrieved END,
                last_injected = CASE WHEN ? THEN ? ELSE last_injected END,
                last_used = CASE WHEN ? THEN ? ELSE last_used END,
                last_feedback = COALESCE(?, last_feedback),
                utility = COALESCE(?, utility),
                updated_at = ?
            WHERE association_id = ?
            """,
            (
                1 if retrieved else 0, 1 if injected else 0, 1 if used else 0,
                1 if successful else 0, 1 if failed else 0,
                1 if (successful or failed) else 0,
                1 if feedback == "unknown" else 0,
                1 if retrieved else 0, moment, 1 if injected else 0, moment,
                1 if used else 0, moment, feedback, utility_update, moment, association_id,
            ),
        )
        _append_access_events(
            conn, store.owner_id, moment, session_id=session_id, turn=turn,
            memory_id=None, association_id=association_id, signals=signals,
            policy_version=policy_version,
        )
    return get_association(store, association_id) or {}


def access_events(
    store: Store, *, memory_id: str | None = None, association_id: str | None = None,
    session_id: str | None = None, limit: int = 200,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if memory_id is not None:
        clauses.append("memory_id=?")
        params.append(memory_id)
    if association_id is not None:
        clauses.append("association_id=?")
        params.append(association_id)
    if session_id is not None:
        clauses.append("session_id=?")
        params.append(session_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    rows = store.read(
        "SELECT event_id, session_id, turn, memory_id, association_id, signal, "
        "policy_version, created_at FROM access_events "
        f"{where} ORDER BY created_at, event_id LIMIT ?",
        tuple(params),
    )
    return [
        {"event_id": row[0], "session_id": row[1], "turn": row[2],
         "memory_id": row[3], "association_id": row[4], "signal": row[5],
         "policy_version": row[6], "created_at": row[7]}
        for row in rows
    ]


def _access_signals(
    recalled: bool, injected: bool, used: bool, successful: bool, failed: bool,
    feedback: str | None,
) -> list[str]:
    signals: list[str] = []
    if recalled:
        signals.append("retrieved")
    if injected:
        signals.append("injected")
    if used:
        signals.append("used")
    if successful:
        signals.append("successful")
    if failed:
        signals.append("failed")
    if feedback == "unknown":
        signals.append("unknown_feedback")
    return signals


def _append_access_events(
    conn: Any, owner_id: str, moment: str, *, session_id: str, turn: int | None,
    memory_id: str | None, association_id: str | None, signals: list[str],
    policy_version: str | None,
) -> None:
    for signal in signals:
        conn.execute(
            "INSERT INTO access_events "
            "(event_id, owner_id, session_id, turn, memory_id, association_id, signal, "
            "policy_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (new_id("aev"), owner_id, str(session_id or ""), turn, memory_id,
             association_id, signal, policy_version, moment),
        )


def _feedback_flags(
    *, used: bool, successful: bool, failed: bool, feedback: str | None,
) -> tuple[bool, bool, bool, str | None]:
    normalized = str(feedback or "").strip().lower() or None
    if normalized in {"success", "successful"}:
        used, successful, failed, normalized = True, True, False, "success"
    elif normalized in {"failure", "failed"}:
        used, successful, failed, normalized = True, False, True, "failure"
    elif normalized in {"mixed", "both"}:
        used, successful, failed, normalized = True, True, True, "mixed"
    elif normalized in {"unknown", "not-known", "not_known"}:
        normalized = "unknown"
    elif normalized in {"used", "use"}:
        used, normalized = True, "unknown"
    elif normalized not in {None, "none", ""}:
        raise PropertyError("unknown feedback signal", detail={"feedback": feedback})
    if normalized is None:
        if successful and failed:
            normalized = "mixed"
        elif successful:
            normalized = "success"
        elif failed:
            normalized = "failure"
        elif used:
            normalized = "unknown"
    return bool(used), bool(successful), bool(failed), normalized


def get_access(store: Store, memory_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT memory_id, utility, recall_difficulty, familiarity, inhibition, plasticity, "
        "stability, retrieval_threshold, interference, retrieval_count, injection_count, "
        "utilization_count, successful_use_count, failed_recall_count, last_recalled, "
        "last_activated, last_reinforced, last_evaluated, last_consolidated, last_injected, "
        "expiry, outcome_count, unknown_feedback_count, last_used, last_feedback "
        "FROM memory_access WHERE memory_id=?",
        (memory_id,),
    )
    if row is None:
        return None
    keys = (
        "memory_id", "utility", "recall_difficulty", "familiarity", "inhibition",
        "plasticity", "stability", "retrieval_threshold", "interference",
        "retrieval_count", "injection_count", "utilization_count", "successful_use_count",
        "failed_recall_count", "last_recalled", "last_activated", "last_reinforced",
        "last_evaluated", "last_consolidated", "last_injected", "expiry",
        "outcome_count", "unknown_feedback_count", "last_used", "last_feedback",
    )
    return dict(zip(keys, row))


def add_sensory(
    store: Store, memory_id: str, modality: str, *, ref_id: str = "",
    artifact_id: str | None = None, description: str | None = None,
) -> dict[str, Any]:
    _require_memory(store, memory_id)
    with store.transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO memory_sensory "
            "(memory_id, modality, ref_id, artifact_id, description, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (memory_id, modality, ref_id, artifact_id, description, _now()),
        )
    return {"memory_id": memory_id, "modality": modality, "ref_id": ref_id,
            "artifact_id": artifact_id, "description": description}


def sensory_for(store: Store, memory_id: str) -> list[dict[str, Any]]:
    return [
        {"modality": row[0], "ref_id": row[1], "artifact_id": row[2], "description": row[3]}
        for row in store.read(
            "SELECT modality, ref_id, artifact_id, description FROM memory_sensory "
            "WHERE memory_id=? ORDER BY modality, ref_id",
            (memory_id,),
        )
    ]


def _upsert(
    store: Store, table: str, key_column: str, key: str,
    fields: Mapping[str, Any], mapping: Mapping[str, str],
) -> None:
    updates = {key_name: value for key_name, value in fields.items() if key_name in mapping}
    if not updates:
        return
    columns = [mapping[name] for name in updates]
    params = [_encode(name, value) for name, value in updates.items()]
    with store.transaction() as conn:
        conn.execute(
            f"INSERT INTO {table} ({key_column}, {', '.join(columns)}, updated_at) "
            f"VALUES ({', '.join('?' for _ in range(len(columns) + 2))}) "
            f"ON CONFLICT({key_column}) DO UPDATE SET "
            + ", ".join(f"{column}=excluded.{column}" for column in columns)
            + ", updated_at=excluded.updated_at",
            (key, *params, _now()),
        )


def _require_memory(store: Store, memory_id: str) -> None:
    if store.read_one("SELECT 1 FROM canonical_memories WHERE memory_id=?", (memory_id,)) is None:
        raise PropertyError("unknown memory", detail={"memory_id": memory_id})


def _encode(field_name: str, value: Any) -> Any:
    if field_name.endswith("_json") or field_name in {
        "state", "goals", "tasks", "active_memory_ids", "sensory_refs", "capabilities",
        "unresolved_questions", "counterfactual_refs", "triggers", "preconditions",
        "target_entities", "completion_evidence", "execution_history", "dependencies",
        "context", "provenance",
        "support_detail",
    }:
        return _json(value)
    if isinstance(value, bool):
        return 1 if value else 0
    return value


def _json(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True)


def _load(value: Any) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def _intention_row(row: tuple) -> dict[str, Any]:
    return {
        "intention_id": row[0], "memory_id": row[1], "intention": row[2],
        "triggers": _load(row[3]), "preconditions": _load(row[4]),
        "target_entities": _load(row[5]), "priority": row[6], "status": row[7],
        "intended_outcome": row[8], "completion_evidence": _load(row[9]),
        "execution_history": _load(row[10]), "dependencies": _load(row[11]),
        "deadline": row[12], "created_at": row[13], "updated_at": row[14],
    }


def _association_row(row: tuple) -> dict[str, Any]:
    return {
        "association_id": row[0], "source_id": row[1], "source_kind": row[2],
        "target_id": row[3], "target_kind": row[4], "relation_type": row[5],
        "directed": bool(row[6]), "weight": row[7], "confidence": row[8],
        "activation": row[9], "reinforcement": row[10], "utility": row[11],
        "decay_rate": row[12], "plasticity": row[13], "inhibition": row[14],
        "context": _load(row[15]), "provenance": _load(row[16]),
        "validity_from": row[17], "validity_to": row[18],
        "traversal_count": int(row[19]), "last_traversed": row[20],
        "last_reinforced": row[21], "retrieval_count": int(row[22]),
        "injection_count": int(row[23]), "utilization_count": int(row[24]),
        "successful_use_count": int(row[25]), "failed_recall_count": int(row[26]),
        "outcome_count": int(row[27]), "unknown_feedback_count": int(row[28]),
        "last_retrieved": row[29], "last_injected": row[30], "last_used": row[31],
        "last_feedback": row[32], "support_grade": row[33],
        "support_detail": _load(row[34]), "support_graded_at": row[35],
        "created_at": row[36], "updated_at": row[37],
    }


def _now() -> str:
    return _iso(datetime.now(timezone.utc))


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        raise PropertyError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
