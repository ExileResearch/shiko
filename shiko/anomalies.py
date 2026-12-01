"""The epistemic agenda: anomalies, questions and a bounded triage decision.

An **anomaly** is a detected mismatch — a contradiction, a near-duplicate, a
low-support edge, a prediction error, a missing profile attribute, a repeated
failed recall, an unresolved reference, a sensory outlier or a stated
uncertainty. It is not a factual claim and never changes a memory.

A **question** is a scoped, actionable promotion of one or more anomalies. It
carries the scope, cost cap, allowed tool classes, priority and uncertainty that
a harness would need, but this module executes no tools. Shiko owns the ledger;
a harness owns the decision to investigate.

Deduplication is by fingerprint: the same mismatch detected twice increments an
occurrence counter and returns the existing row. A question dedicated to that
fingerprint is reused and its links are merged, so a repeated conflict cannot
inflate the queue.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

__all__ = [
    "ANOMALY_KINDS",
    "ANOMALY_STATUSES",
    "QUESTION_KINDS",
    "QUESTION_STATUSES",
    "AnomalyDraft",
    "TriageDecision",
    "decide_triage",
    "fingerprint_anomaly",
    "fingerprint_question",
    "get_anomaly",
    "get_question",
    "link_question",
    "list_anomalies",
    "list_questions",
    "promote_question",
    "question_links",
    "record_anomaly",
    "set_anomaly_status",
    "set_question_status",
]

ANOMALY_KINDS = frozenset({
    "contradiction", "near_duplicate", "low_support_edge", "prediction_error",
    "missing_profile_attribute", "repeated_failed_recall", "unresolved_reference",
    "sensory_outlier", "stated_uncertainty",
})
ANOMALY_STATUSES = frozenset({"new", "triaged", "ignored", "merged", "promoted"})
QUESTION_KINDS = frozenset({
    "clarification", "verification", "preference", "missing_attribute",
    "conflict_resolution", "investigation",
})
QUESTION_STATUSES = frozenset({
    "open", "investigating", "blocked", "answered", "dismissed", "stale",
})
TRIAGE_OUTCOMES = frozenset({"ignore", "keep", "ask", "investigate"})
TRIAGE_POLICY = "m6.triage.1"
ANOMALY_POLICY = "m6.anomaly.1"


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class AnomalyDraft:
    """One detected mismatch, before deduplication."""

    kind: str
    summary: str
    trigger_type: str = ""
    trigger_ref: str = ""
    scope: str = ""
    session_id: str = ""
    detail: Mapping[str, Any] = field(default_factory=dict)
    severity: float = 0.5
    novelty: float = 0.5
    premise: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ANOMALY_KINDS:
            raise ValueError(f"unknown anomaly kind {self.kind!r}")
        object.__setattr__(self, "detail", dict(self.detail))
        object.__setattr__(self, "premise", tuple(str(item) for item in self.premise))
        object.__setattr__(self, "severity", max(0.0, min(1.0, float(self.severity))))
        object.__setattr__(self, "novelty", max(0.0, min(1.0, float(self.novelty))))


@dataclass(frozen=True)
class TriageDecision:
    outcome: str
    reason: str
    confidence: float
    policy_version: str = TRIAGE_POLICY
    abstained: bool = False
    model_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome, "reason": self.reason,
            "confidence": round(float(self.confidence), 4),
            "policy_version": self.policy_version,
            "abstained": self.abstained, "model_id": self.model_id,
        }


def fingerprint_anomaly(draft: AnomalyDraft) -> str:
    """Stable identity for one mismatch.

    The trigger and kind define the mismatch; the detail is hashed so two
    different measurements on the same trigger are not silently merged.
    """
    return _sha(_canonical({
        "kind": draft.kind, "trigger_type": draft.trigger_type,
        "trigger_ref": draft.trigger_ref, "scope": draft.scope,
        "detail": dict(draft.detail),
    }))


def fingerprint_question(anomaly: Mapping[str, Any]) -> str:
    # One question per anomaly, and an anomaly's fingerprint already includes
    # its kind, trigger, scope and detail (so two missing attributes on the
    # same profile do not collapse into one question).
    if anomaly.get("fingerprint"):
        return _sha(_canonical({"anomaly_fingerprint": anomaly["fingerprint"]}))
    return _sha(_canonical({
        "anomaly": anomaly.get("kind"), "trigger": anomaly.get("trigger_ref"),
        "scope": anomaly.get("scope"),
    }))


def record_anomaly(
    store: Any, owner_id: str, draft: AnomalyDraft, *,
    policy_version: str = ANOMALY_POLICY,
) -> dict[str, Any]:
    """Insert or merge one anomaly; returns the row plus ``merged``."""
    fingerprint = fingerprint_anomaly(draft)
    now = _now()
    existing = store.read_one(
        "SELECT anomaly_id FROM anomalies WHERE owner_id=? AND fingerprint=?",
        (owner_id, fingerprint),
    )
    with store.transaction() as conn:
        if existing is None:
            conn.execute(
                "INSERT INTO anomalies "
                "(anomaly_id, owner_id, kind, trigger_type, trigger_ref, session_id, scope, "
                "summary, detail_json, severity, novelty, fingerprint, status, premise_json, "
                "occurrences, policy_version, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', ?, 1, ?, ?, ?)",
                (
                    _new_id("anom"), owner_id, draft.kind, draft.trigger_type,
                    draft.trigger_ref, draft.session_id, draft.scope, draft.summary,
                    _canonical(draft.detail), draft.severity, draft.novelty,
                    fingerprint, _canonical(list(draft.premise)), policy_version,
                    now, now,
                ),
            )
        else:
            conn.execute(
                "UPDATE anomalies SET occurrences=occurrences + 1, updated_at=?, "
                "novelty=MIN(1.0, novelty + 0.1), severity=MAX(severity, ?) "
                "WHERE anomaly_id=?",
                (now, draft.severity, existing[0]),
            )
    row = store.read_one(
        "SELECT anomaly_id FROM anomalies WHERE owner_id=? AND fingerprint=?",
        (owner_id, fingerprint),
    )
    record = get_anomaly(store, row[0]) or {}
    record["merged"] = existing is not None
    return record


def get_anomaly(store: Any, anomaly_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT anomaly_id, owner_id, kind, trigger_type, trigger_ref, session_id, scope, "
        "summary, detail_json, severity, novelty, fingerprint, status, premise_json, "
        "occurrences, policy_version, created_at, updated_at "
        "FROM anomalies WHERE anomaly_id=?",
        (anomaly_id,),
    )
    if row is None:
        return None
    return {
        "anomaly_id": row[0], "owner_id": row[1], "kind": row[2],
        "trigger_type": row[3], "trigger_ref": row[4], "session_id": row[5],
        "scope": row[6], "summary": row[7], "detail": json.loads(row[8] or "{}"),
        "severity": row[9], "novelty": row[10], "fingerprint": row[11],
        "status": row[12], "premise": json.loads(row[13] or "[]"),
        "occurrences": int(row[14]), "policy_version": row[15],
        "created_at": row[16], "updated_at": row[17],
    }


def list_anomalies(
    store: Any, *, status: str | None = None, limit: int = 50,
) -> list[dict[str, Any]]:
    if status:
        rows = store.read(
            "SELECT anomaly_id FROM anomalies WHERE status=? "
            "ORDER BY updated_at DESC LIMIT ?", (status, int(limit)),
        )
    else:
        rows = store.read(
            "SELECT anomaly_id FROM anomalies ORDER BY updated_at DESC LIMIT ?",
            (int(limit),),
        )
    return [item for item in (get_anomaly(store, row[0]) for row in rows) if item]


def set_anomaly_status(
    store: Any, anomaly_id: str, status: str, *,
    policy_version: str = ANOMALY_POLICY,
) -> dict[str, Any] | None:
    if status not in ANOMALY_STATUSES:
        raise ValueError(f"unknown anomaly status {status!r}")
    with store.transaction() as conn:
        conn.execute(
            "UPDATE anomalies SET status=?, updated_at=?, policy_version=? "
            "WHERE anomaly_id=?",
            (status, _now(), policy_version, anomaly_id),
        )
    return get_anomaly(store, anomaly_id)


def promote_question(
    store: Any,
    anomaly: Mapping[str, Any],
    *,
    text: str,
    kind: str = "conflict_resolution",
    scope: str = "",
    priority: float = 0.5,
    uncertainty: float = 0.5,
    expected_gain: float = 0.5,
    cost_cap: Mapping[str, Any] | None = None,
    allowed_tools: Sequence[str] = (),
    links: Sequence[tuple[str, str]] = (),
    policy_version: str = ANOMALY_POLICY,
) -> dict[str, Any]:
    """Create or reuse a question for one anomaly, and merge its links."""
    if kind not in QUESTION_KINDS:
        raise ValueError(f"unknown question kind {kind!r}")
    dedupe = fingerprint_question(anomaly)
    now = _now()
    existing = store.read_one(
        "SELECT question_id FROM questions WHERE owner_id=? AND dedupe_key=?",
        (anomaly.get("owner_id"), dedupe),
    )
    with store.transaction() as conn:
        if existing is None:
            question_id = _new_id("q")
            conn.execute(
                "INSERT INTO questions "
                "(question_id, owner_id, kind, scope, text, priority, uncertainty, "
                "expected_gain, cost_cap_json, allowed_tools_json, status, attempts, "
                "dedupe_key, ancestry_json, premise_json, policy_version, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', 0, ?, ?, ?, ?, ?, ?)",
                (
                    question_id, anomaly.get("owner_id"), kind, scope or anomaly.get("scope", ""),
                    text, float(priority), float(uncertainty), float(expected_gain),
                    _canonical(dict(cost_cap or {})), _canonical(list(allowed_tools)),
                    dedupe, _canonical([anomaly.get("anomaly_id")]),
                    _canonical(list(anomaly.get("premise") or [])), policy_version,
                    now, now,
                ),
            )
        else:
            question_id = str(existing[0])
            conn.execute(
                "INSERT OR IGNORE INTO questions (question_id, owner_id, kind, scope, text, "
                "dedupe_key, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (question_id, anomaly.get("owner_id"), kind, scope, text, dedupe, now, now),
            )
    for target_type, target_id in links:
        link_question(store, question_id, target_type, str(target_id),
                      owner_id=str(anomaly.get("owner_id") or ""))
    question = get_question(store, question_id) or {}
    question["created"] = existing is None
    return question


def get_question(store: Any, question_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT question_id, owner_id, kind, scope, text, priority, uncertainty, "
        "expected_gain, cost_cap_json, allowed_tools_json, status, attempts, due_at, "
        "expires_at, resolution_ref, dedupe_key, ancestry_json, premise_json, "
        "policy_version, created_at, updated_at FROM questions WHERE question_id=?",
        (question_id,),
    )
    if row is None:
        return None
    return {
        "question_id": row[0], "owner_id": row[1], "kind": row[2], "scope": row[3],
        "text": row[4], "priority": row[5], "uncertainty": row[6],
        "expected_gain": row[7], "cost_cap": json.loads(row[8] or "{}"),
        "allowed_tools": json.loads(row[9] or "[]"), "status": row[10],
        "attempts": int(row[11]), "due_at": row[12], "expires_at": row[13],
        "resolution_ref": row[14], "dedupe_key": row[15],
        "ancestry": json.loads(row[16] or "[]"), "premise": json.loads(row[17] or "[]"),
        "policy_version": row[18], "created_at": row[19], "updated_at": row[20],
        "links": question_links(store, row[0]),
    }


def list_questions(
    store: Any, *, status: str | None = None, scope: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    query = "SELECT question_id FROM questions"
    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("status=?")
        params.append(status)
    if scope:
        clauses.append("scope=?")
        params.append(scope)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY priority DESC, created_at DESC LIMIT ?"
    params.append(int(limit))
    rows = store.read(query, tuple(params))
    return [item for item in (get_question(store, row[0]) for row in rows) if item]


def set_question_status(
    store: Any, question_id: str, status: str, *,
    resolution_ref: str | None = None, policy_version: str = ANOMALY_POLICY,
) -> dict[str, Any] | None:
    if status not in QUESTION_STATUSES:
        raise ValueError(f"unknown question status {status!r}")
    with store.transaction() as conn:
        conn.execute(
            "UPDATE questions SET status=?, resolution_ref=COALESCE(?, resolution_ref), "
            "updated_at=?, policy_version=? WHERE question_id=?",
            (status, resolution_ref, _now(), policy_version, question_id),
        )
    return get_question(store, question_id)


def link_question(
    store: Any, question_id: str, target_type: str, target_id: str, *,
    role: str = "premise", owner_id: str = "",
) -> None:
    with store.transaction() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO question_links "
            "(link_id, owner_id, question_id, target_type, target_id, role, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (_new_id("ql"), owner_id, question_id, target_type, target_id, role, _now()),
        )


def question_links(store: Any, question_id: str) -> list[dict[str, Any]]:
    rows = store.read(
        "SELECT target_type, target_id, role FROM question_links "
        "WHERE question_id=? ORDER BY created_at", (question_id,),
    )
    return [
        {"target_type": row[0], "target_id": row[1], "role": row[2]}
        for row in rows
    ]


# --------------------------------------------------------------------------
# bounded triage
# --------------------------------------------------------------------------


def decide_triage(anomaly: Mapping[str, Any]) -> TriageDecision:
    """The deterministic policy that always exists.

    It is deliberately conservative: only a genuine contradiction, a missing
    profile attribute or a well-supported unresolved reference becomes a
    question. Noise is ignored; an ambiguous signal is kept, not promoted.
    """
    kind = str(anomaly.get("kind") or "")
    severity = float(anomaly.get("severity") or 0.0)
    if kind == "near_duplicate":
        return TriageDecision("ignore", "near-duplicates are advisory, not actionable", 0.9)
    if kind == "sensory_outlier":
        if severity < 0.4:
            return TriageDecision(
                "ignore", "a low-severity sensory outlier is noise", 0.8,
            )
        return TriageDecision("keep", "a severe outlier is kept for later review", 0.6)
    if kind == "contradiction":
        return TriageDecision(
            "ask", "two live records conflict and the user can settle it", 0.85,
        )
    if kind == "missing_profile_attribute":
        return TriageDecision(
            "ask", "a profile attribute required for this scope is absent", 0.8,
        )
    if kind == "unresolved_reference":
        if severity >= 0.6:
            return TriageDecision(
                "ask", "an unresolved reference blocks an otherwise usable answer", 0.75,
            )
        return TriageDecision("keep", "the reference is not yet load-bearing", 0.55)
    if kind == "repeated_failed_recall":
        return TriageDecision(
            "keep", "a repeated miss is worth retaining, not interrupting for", 0.65,
        )
    if kind == "low_support_edge":
        return TriageDecision(
            "keep", "weak support is diagnostic; it does not justify a question", 0.7,
        )
    if kind == "prediction_error":
        return TriageDecision(
            "keep", "a prediction error is retained for consolidation", 0.6,
        )
    if kind == "stated_uncertainty":
        return TriageDecision(
            "keep", "the user already stated the uncertainty; do not ask again", 0.75,
        )
    return TriageDecision("keep", "no deterministic rule promotes this signal", 0.5)
