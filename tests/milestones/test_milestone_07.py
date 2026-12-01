"""Milestone 7 — consolidation, profiles and autonomous maintenance.

Phase 7.1 proves that related episodes become a scoped derived procedure only
after a quorum of distinct episodes, that a counterexample narrows it, that the
derived memory inherits its parents' evidence without adding an observation, and
that replay, unvisited decay and dormant GC move separate counters without
deleting source evidence.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from shiko import (
    Actor,
    ActorKind,
    Engine,
    EngineConfig,
    EvidenceInput,
    MemoryDraft,
    build_envelope,
    open_engine,
)
from shiko.consolidation import expire_candidates
from shiko.storage import SCHEMA_VERSION

AT = datetime(2026, 11, 22, 10, 0, tzinfo=timezone.utc)


def _engine(root: Path) -> Engine:
    return open_engine(
        root / "alpha", "alpha",
        config=EngineConfig(embedder="hash", pipeline_debounce_ms=0),
    )


def _episode(
    engine: Engine,
    key: str,
    *,
    status: str = "failed",
    outcome: str = "failure",
    tags: tuple[str, ...] = ("rate-limit", "http"),
    metadata: dict | None = None,
    action: str = "POST /ingest",
    title: str | None = None,
) -> tuple[str, str, str]:
    """Seed one episode with a linked memory and an action/outcome pair."""
    event_id = f"m7-{key}"
    text = f"{key}: {action} returned {outcome}."
    engine.capture(build_envelope(
        text, event_id=event_id, actor=Actor("alpha", ActorKind.OWNER),
        session_id="m7", source_kind="tool.result", observed_at=AT,
    ))
    memory = engine.create_memory(MemoryDraft(
        kind="episodic", content=text,
        evidence=(EvidenceInput(event_id),), event_time=AT, confidence=0.8,
    ))
    episode = engine.start_episode(
        title or f"{key} episode", tags=tuple(tags),
        metadata=metadata or {"tool": "ingest", "error": "429", "domain": "api"},
        at=AT,
    )
    engine.link_episode_memory(episode["episode_id"], memory["memory_id"])
    engine.add_episode_step(
        episode["episode_id"], "action", action,
        event_id=event_id, correlation_id=f"c-{key}",
    )
    engine.add_episode_step(
        episode["episode_id"], "outcome", f"result: {outcome}",
        outcome=outcome, correlation_id=f"c-{key}",
    )
    engine.close_episode(episode["episode_id"], status=status, at=AT + timedelta(minutes=5))
    return episode["episode_id"], memory["memory_id"], event_id


def test_consolidation_and_reconsolidation(tmp_path):
    engine = _engine(tmp_path)
    assert engine.schema_version == SCHEMA_VERSION

    # ------------------------------------------------- quorum of distinct episodes
    rate_limit = [
        _episode(engine, f"r{index}", action=f"POST /ingest attempt {index}")
        for index in range(1, 4)
    ]
    unrelated = _episode(
        engine, "u1", tags=("timeout", "db"),
        metadata={"tool": "db", "error": "timeout", "domain": "storage"},
        action="VACUUM db",
    )
    report = engine.consolidate(quorum=3)
    assert len(report["induced"]) == 1, report
    record = report["induced"][0]["record"]
    assert record["created"] is True
    assert record["kind"] == "lesson"
    assert len(record["source_episode_ids"]) == 3
    assert len(record["parent_memory_ids"]) == 3
    assert len(record["parent_event_ids"]) == 3
    assert record["exceptions"] == []
    assert record["generalization_confidence"] >= 0.9
    assert engine.get_episode(rate_limit[0][0]) is not None

    derived = engine.get_memory(record["memory_id"]) or {}
    derived_text = (derived.get("revisions") or [{}])[-1].get("content", "")
    assert "rate-limit" in derived_text
    assert "POST /ingest" in derived_text
    assert "3 distinct failing episodes" in derived_text
    assert derived.get("metadata", {}).get("derived") is True

    waiting = engine.consolidation_candidates(status="waiting")
    assert [item["distinct_episodes"] for item in waiting] == [1]
    assert len(engine.consolidation_records()) == 1

    # ------------------------------------------------------------ idempotent rerun
    again = engine.consolidate(quorum=3)
    assert again["induced"] == [] and again["updated"] == []
    unchanged = engine.get_consolidation_record(record["record_id"]) or {}
    assert unchanged["status"] == "active"
    assert len(unchanged["parent_memory_ids"]) == 3
    assert len(engine.consolidation_records()) == 1

    # --------------------------------------------------- counterexample narrows it
    before_confidence = record["generalization_confidence"]
    _episode(
        engine, "ok1", status="completed", outcome="success",
        title="rate-limit with backoff",
    )
    narrowed = engine.consolidate(quorum=3)
    assert len(narrowed["updated"]) == 1
    updated_record = narrowed["updated"][0]["record"]
    assert updated_record["record_id"] == record["record_id"]
    assert len(updated_record["exceptions"]) == 1
    assert updated_record["exceptions"][0]["title"] == "rate-limit with backoff"
    assert updated_record["generalization_confidence"] < before_confidence
    assert len(updated_record["parent_memory_ids"]) == 4
    narrowed_memory = engine.get_memory(updated_record["memory_id"]) or {}
    narrowed_text = (narrowed_memory.get("revisions") or [{}])[-1].get("content", "")
    assert "Exception:" in narrowed_text
    assert len((narrowed_memory.get("revisions") or [])) == 2
    # A derived memory is never an observation: it inherits roots, not counts.
    assert engine.memory_independence_count(updated_record["memory_id"]) == 4
    assert engine.memory_independence_count(rate_limit[0][1]) == 1

    # ------------------------------------------------- quorum gate and TTL expiry
    lone = engine.consolidation_candidates(status="waiting")[0]
    assert lone["distinct_episodes"] == 1
    expired = expire_candidates(
        engine.store, "alpha",
        now=datetime.now(timezone.utc) + timedelta(days=2),
    )
    assert expired >= 1
    assert engine.consolidation_candidates(status="expired")
    assert len(engine.consolidation_records()) == 1

    # ------------------------------------------------------ LTP / LTD / GC counters
    record_id = updated_record["record_id"]
    observations_before = engine.memory_independence_count(updated_record["memory_id"])
    replayed = engine.replay_consolidation(record_id) or {}
    assert replayed["replay_count"] == 1
    assert replayed["strength"] > updated_record["strength"]
    assert engine.memory_independence_count(updated_record["memory_id"]) == observations_before

    decayed = replayed
    for _ in range(3):
        decayed = engine.decay_consolidation(record_id) or {}
    assert decayed["ltd_count"] == 3
    assert decayed["strength"] < replayed["strength"]
    assert decayed["replay_count"] == 1

    retired = engine.gc_consolidation(max_strength=float(decayed["strength"]))
    assert len(retired) == 1
    assert retired[0]["status"] == "retired"
    assert retired[0]["gc_count"] == 1
    assert engine.get_episode(rate_limit[0][0]) is not None
    assert engine.get_memory(rate_limit[0][1]) is not None

    # ------------------------------------------- parent revision invalidates lesson
    db_episodes = [
        _episode(
            engine, f"d{index}", tags=("timeout", "db"),
            metadata={"tool": "db", "error": "timeout", "domain": "storage"},
            action=f"VACUUM db attempt {index}",
        )
        for index in range(1, 4)
    ]
    db_report = engine.consolidate(quorum=3)
    assert len(db_report["induced"]) == 1
    db_record = db_report["induced"][0]["record"]
    parent_memory = db_episodes[0][1]

    replacement_event = "m7-replacement"
    engine.capture(build_envelope(
        "The database timeout was a lock, not a vacuum problem.",
        event_id=replacement_event, actor=Actor("alpha", ActorKind.OWNER),
        session_id="m7", source_kind="user.message", observed_at=AT,
    ))
    replacement = engine.create_memory(MemoryDraft(
        kind="semantic", content="The database timeout was a lock.",
        evidence=(EvidenceInput(replacement_event),), event_time=AT, confidence=0.8,
    ))
    engine.supersede_memory(parent_memory, replacement["memory_id"])
    invalidated = engine.get_consolidation_record(db_record["record_id"]) or {}
    assert invalidated["status"] == "invalidated", invalidated
    assert parent_memory in str(invalidated["invalidated_reason"])
    assert (engine.get_memory(parent_memory) or {}).get("status") == "superseded"
    assert len((engine.get_memory(parent_memory) or {}).get("revisions") or []) == 1
    # Source evidence still exists after invalidation.
    assert engine.get_event(db_episodes[0][2]) is not None

    # ------------------------------------------------------------- survives reopen
    record_count = len(engine.consolidation_records())
    candidate_count = len(engine.consolidation_candidates())
    engine.close()
    reopened = _engine(tmp_path)
    assert len(reopened.consolidation_records()) == record_count
    assert len(reopened.consolidation_candidates()) == candidate_count
    persisted = reopened.get_consolidation_record(db_record["record_id"]) or {}
    assert persisted["status"] == "invalidated"
    reopened.close()
