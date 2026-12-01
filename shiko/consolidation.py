"""Consolidation: quorum candidates, derived records and replay bookkeeping.

Consolidation turns related episodes into derived knowledge. It is deliberately
separate from recall: recall is bounded and non-mutating; consolidation is a
write-time operation that may run slowly and be replayed.

Rules enforced here:

* A **candidate** accumulates distinct episodes sharing a deterministic
  signature. A signature seen once waits in the pool until a quorum arrives or
  its TTL expires; it never mints a lesson by itself.
* A **record** is one derived procedure or lesson, unique per signature. It
  carries its parent memories and events, its exceptions, and the compression
  and generalization numbers that justify it.
* Replay (LTP), unvisited decay (LTD) and dormant GC move **separate counters**.
  None of them deletes source evidence, and a replayed summary never becomes a
  new observation: the derived memory inherits its parents' evidence roots.
* Invalidation is additive. When a parent is revised or superseded the derived
  record is marked invalidated; the parent's old revision and every source event
  remain addressable.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Sequence

__all__ = [
    "CANDIDATE_STATUSES",
    "RECORD_STATUSES",
    "candidates",
    "decay_record",
    "expire_candidates",
    "get_candidate",
    "get_record",
    "invalidate_record",
    "records",
    "records_for_parent",
    "replay_record",
    "retire_record",
    "save_record",
    "signature_of",
    "upsert_candidate",
]

CANDIDATE_STATUSES = frozenset({"waiting", "induced", "expired"})
RECORD_STATUSES = frozenset({"active", "invalidated", "retired"})
CONSOLIDATION_POLICY = "m7.consolidation.1"
SIGNATURE_KEYS = ("tool", "error", "domain")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def signature_of(episode: Mapping[str, Any]) -> tuple[str, str]:
    """Deterministic signature from tags, tool, error and domain.

    The signature is the grouping key for consolidation. Two episodes with the
    same signature are considered the same *kind of event*, not the same event.
    """
    tags = sorted({str(tag).strip().lower() for tag in (episode.get("tags") or ()) if str(tag).strip()})
    metadata = dict(episode.get("metadata") or {})
    parts = [f"tag:{tag}" for tag in tags]
    for key in SIGNATURE_KEYS:
        value = str(metadata.get(key) or "").strip().lower()
        if value:
            parts.append(f"{key}:{value}")
    if not parts:
        title = " ".join(str(episode.get("title") or "").lower().split())
        parts = [f"title:{title[:80]}"]
    return _sha(_canonical(parts)), " | ".join(parts)


def episode_outcomes(episode: Mapping[str, Any]) -> dict[str, Any]:
    steps = list(episode.get("steps") or ())
    success = sum(1 for step in steps if step.get("outcome") == "success")
    failure = sum(1 for step in steps if step.get("outcome") == "failure")
    status = str(episode.get("status") or "")
    if status == "failed":
        failure = max(1, failure)
    elif status == "completed" and not success and not failure:
        success = 1
    actions = [
        str(step.get("content") or "").strip()
        for step in steps
        if step.get("role") == "action" and str(step.get("content") or "").strip()
    ]
    return {"success": success, "failure": failure, "actions": actions}


def upsert_candidate(
    store: Any, owner_id: str, episode: Mapping[str, Any], *,
    ttl_hours: float = 24.0, now: datetime | None = None,
) -> dict[str, Any]:
    """Add an episode to its signature's candidate, or create the candidate."""
    signature, label = signature_of(episode)
    outcomes = episode_outcomes(episode)
    # The candidate kind is stable per signature: an exception that later
    # arrives must join the same candidate, not open a second one.
    kind = "lesson"
    moment = now or datetime.now(timezone.utc)
    stamp = _iso(moment)
    expires = _iso(moment + timedelta(hours=max(0.0, float(ttl_hours))))
    existing = store.read_one(
        "SELECT candidate_id, episode_ids_json, distinct_episodes, success_count, failure_count "
        "FROM consolidation_candidates WHERE owner_id=? AND signature=? AND kind=?",
        (owner_id, signature, kind),
    )
    with store.transaction() as conn:
        if existing is None:
            conn.execute(
                "INSERT INTO consolidation_candidates "
                "(candidate_id, owner_id, signature, label, kind, episode_ids_json, "
                "distinct_episodes, success_count, failure_count, status, first_seen, "
                "last_seen, expires_at, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, 'waiting', ?, ?, ?, ?, ?)",
                (
                    _new_id("cand"), owner_id, signature, label, kind,
                    _canonical([episode.get("episode_id")]),
                    outcomes["success"], outcomes["failure"],
                    stamp, stamp, expires, stamp, stamp,
                ),
            )
        else:
            episode_ids = json.loads(existing[1] or "[]")
            episode_id = str(episode.get("episode_id") or "")
            if episode_id and episode_id not in episode_ids:
                episode_ids.append(episode_id)
                conn.execute(
                    "UPDATE consolidation_candidates SET episode_ids_json=?, "
                    "distinct_episodes=?, success_count=success_count + ?, "
                    "failure_count=failure_count + ?, last_seen=?, expires_at=?, "
                    "status='waiting', updated_at=? WHERE candidate_id=?",
                    (
                        _canonical(episode_ids), len(episode_ids),
                        outcomes["success"], outcomes["failure"],
                        stamp, expires, stamp, existing[0],
                    ),
                )
            else:
                conn.execute(
                    "UPDATE consolidation_candidates SET last_seen=?, updated_at=? "
                    "WHERE candidate_id=?",
                    (stamp, stamp, existing[0]),
                )
    row = store.read_one(
        "SELECT candidate_id FROM consolidation_candidates "
        "WHERE owner_id=? AND signature=? AND kind=?",
        (owner_id, signature, kind),
    )
    return get_candidate(store, row[0]) or {}


def get_candidate(store: Any, candidate_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT candidate_id, owner_id, signature, label, kind, episode_ids_json, "
        "distinct_episodes, success_count, failure_count, status, first_seen, last_seen, "
        "expires_at, created_at, updated_at FROM consolidation_candidates "
        "WHERE candidate_id=?",
        (candidate_id,),
    )
    if row is None:
        return None
    return {
        "candidate_id": row[0], "owner_id": row[1], "signature": row[2],
        "label": row[3], "kind": row[4],
        "episode_ids": json.loads(row[5] or "[]"),
        "distinct_episodes": int(row[6]), "success_count": int(row[7]),
        "failure_count": int(row[8]), "status": row[9],
        "first_seen": row[10], "last_seen": row[11], "expires_at": row[12],
        "created_at": row[13], "updated_at": row[14],
    }


def candidates(
    store: Any, owner_id: str, *, status: str | None = None, limit: int = 100,
) -> list[dict[str, Any]]:
    if status:
        rows = store.read(
            "SELECT candidate_id FROM consolidation_candidates "
            "WHERE owner_id=? AND status=? ORDER BY last_seen DESC LIMIT ?",
            (owner_id, status, int(limit)),
        )
    else:
        rows = store.read(
            "SELECT candidate_id FROM consolidation_candidates "
            "WHERE owner_id=? ORDER BY last_seen DESC LIMIT ?",
            (owner_id, int(limit)),
        )
    return [item for item in (get_candidate(store, row[0]) for row in rows) if item]


def expire_candidates(
    store: Any, owner_id: str, *, now: datetime | None = None,
) -> int:
    stamp = _iso(now or datetime.now(timezone.utc))
    with store.transaction() as conn:
        result = conn.execute(
            "UPDATE consolidation_candidates SET status='expired', updated_at=? "
            "WHERE owner_id=? AND status='waiting' AND expires_at IS NOT NULL "
            "AND expires_at < ?",
            (stamp, owner_id, stamp),
        )
    return int(result.rowcount or 0)


def save_record(
    store: Any,
    owner_id: str,
    *,
    signature: str,
    label: str,
    kind: str,
    memory_id: str,
    parent_memory_ids: Sequence[str],
    parent_event_ids: Sequence[str],
    source_episode_ids: Sequence[str],
    exceptions: Sequence[Mapping[str, Any]],
    generalization_confidence: float,
    compression: float,
    policy_version: str = CONSOLIDATION_POLICY,
) -> dict[str, Any]:
    """Create the record for a signature, or update it in place after re-derivation."""
    existing = store.read_one(
        "SELECT record_id, status FROM consolidation_records "
        "WHERE owner_id=? AND signature=? AND kind=?",
        (owner_id, signature, kind),
    )
    stamp = _now()
    with store.transaction() as conn:
        if existing is None:
            record_id = _new_id("cons")
            conn.execute(
                "INSERT INTO consolidation_records "
                "(record_id, owner_id, signature, label, kind, memory_id, status, strength, "
                "replay_count, ltd_count, gc_count, generalization_confidence, compression, "
                "exceptions_json, parent_memory_ids_json, parent_event_ids_json, "
                "source_episode_ids_json, policy_version, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'active', 0.5, 0, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record_id, owner_id, signature, label, kind, memory_id,
                    _clamp(generalization_confidence), _clamp(compression),
                    _canonical(list(exceptions)), _canonical(list(parent_memory_ids)),
                    _canonical(list(parent_event_ids)), _canonical(list(source_episode_ids)),
                    policy_version, stamp, stamp,
                ),
            )
        else:
            record_id = str(existing[0])
            conn.execute(
                "UPDATE consolidation_records SET label=?, memory_id=?, "
                "generalization_confidence=?, compression=?, exceptions_json=?, "
                "parent_memory_ids_json=?, parent_event_ids_json=?, "
                "source_episode_ids_json=?, policy_version=?, updated_at=? "
                "WHERE record_id=?",
                (
                    label, memory_id, _clamp(generalization_confidence), _clamp(compression),
                    _canonical(list(exceptions)), _canonical(list(parent_memory_ids)),
                    _canonical(list(parent_event_ids)), _canonical(list(source_episode_ids)),
                    policy_version, stamp, record_id,
                ),
            )
    record = get_record(store, record_id) or {}
    record["created"] = existing is None
    return record


def get_record(store: Any, record_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT record_id, owner_id, signature, label, kind, memory_id, status, strength, "
        "replay_count, ltd_count, gc_count, generalization_confidence, compression, "
        "exceptions_json, parent_memory_ids_json, parent_event_ids_json, "
        "source_episode_ids_json, policy_version, created_at, updated_at, retired_at, "
        "invalidated_reason FROM consolidation_records WHERE record_id=?",
        (record_id,),
    )
    if row is None:
        return None
    return {
        "record_id": row[0], "owner_id": row[1], "signature": row[2], "label": row[3],
        "kind": row[4], "memory_id": row[5], "status": row[6], "strength": row[7],
        "replay_count": int(row[8]), "ltd_count": int(row[9]), "gc_count": int(row[10]),
        "generalization_confidence": row[11], "compression": row[12],
        "exceptions": json.loads(row[13] or "[]"),
        "parent_memory_ids": json.loads(row[14] or "[]"),
        "parent_event_ids": json.loads(row[15] or "[]"),
        "source_episode_ids": json.loads(row[16] or "[]"),
        "policy_version": row[17], "created_at": row[18], "updated_at": row[19],
        "retired_at": row[20], "invalidated_reason": row[21],
    }


def records(
    store: Any, owner_id: str, *, status: str | None = None, limit: int = 100,
) -> list[dict[str, Any]]:
    if status:
        rows = store.read(
            "SELECT record_id FROM consolidation_records "
            "WHERE owner_id=? AND status=? ORDER BY updated_at DESC LIMIT ?",
            (owner_id, status, int(limit)),
        )
    else:
        rows = store.read(
            "SELECT record_id FROM consolidation_records WHERE owner_id=? "
            "ORDER BY updated_at DESC LIMIT ?", (owner_id, int(limit)),
        )
    return [item for item in (get_record(store, row[0]) for row in rows) if item]


def replay_record(store: Any, record_id: str) -> dict[str, Any] | None:
    """LTP: strengthen a replayed derived record. Evidence is untouched."""
    with store.transaction() as conn:
        conn.execute(
            "UPDATE consolidation_records SET strength=MIN(1.0, strength + 0.1), "
            "replay_count=replay_count + 1, updated_at=? WHERE record_id=?",
            (_now(), record_id),
        )
    return get_record(store, record_id)


def decay_record(store: Any, record_id: str) -> dict[str, Any] | None:
    """LTD: weaken an unvisited derived record. Evidence is untouched."""
    with store.transaction() as conn:
        conn.execute(
            "UPDATE consolidation_records SET strength=MAX(0.0, strength - 0.1), "
            "ltd_count=ltd_count + 1, updated_at=? WHERE record_id=?",
            (_now(), record_id),
        )
    return get_record(store, record_id)


def retire_record(store: Any, record_id: str, *, reason: str = "dormant") -> dict[str, Any] | None:
    """GC: retire a dormant derived record; source evidence is never deleted."""
    stamp = _now()
    with store.transaction() as conn:
        conn.execute(
            "UPDATE consolidation_records SET status='retired', gc_count=gc_count + 1, "
            "retired_at=?, updated_at=? WHERE record_id=?",
            (stamp, stamp, record_id),
        )
    return get_record(store, record_id)


def invalidate_record(
    store: Any, record_id: str, *, reason: str = "parent revised",
) -> dict[str, Any] | None:
    """Mark a derived record invalidated without deleting it or its parents."""
    with store.transaction() as conn:
        conn.execute(
            "UPDATE consolidation_records SET status='invalidated', "
            "invalidated_reason=?, updated_at=? WHERE record_id=?",
            (reason, _now(), record_id),
        )
    return get_record(store, record_id)


def records_for_parent(store: Any, memory_id: str) -> list[dict[str, Any]]:
    """Derived records whose parent set includes this memory."""
    needle = f'%"{memory_id}"%'
    rows = store.read(
        "SELECT record_id FROM consolidation_records "
        "WHERE parent_memory_ids_json LIKE ? AND status='active'",
        (needle,),
    )
    return [item for item in (get_record(store, row[0]) for row in rows) if item]
