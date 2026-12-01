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
    CURIOSITY_POLICY,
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


# --------------------------------------------------------------------------
# Phase 7.2 — profiles, metamemory and curiosity
# --------------------------------------------------------------------------


def _profile_memory(
    engine: Engine, key: str, attributes: dict, *, text: str | None = None,
) -> str:
    event_id = f"m7p-{key}"
    content = text or f"{key} states {attributes}."
    engine.capture(build_envelope(
        content, event_id=event_id, actor=Actor("alpha", ActorKind.OWNER),
        session_id="m7p", source_kind="user.message", observed_at=AT,
    ))
    memory = engine.create_memory(MemoryDraft(
        kind="semantic", content=content,
        evidence=(EvidenceInput(event_id),), event_time=AT, confidence=0.8,
        metadata={"profile_attributes": attributes},
    ))
    return memory["memory_id"]


def test_curiosity_score_bounds():
    """7.2b — the curiosity formula is bounded and monotone in its inputs."""
    from shiko.metamemory import curiosity_score

    assert curiosity_score(
        expected_gain=1.0, uncertainty=1.0, novelty=1.0, cost=0.0,
    ) == 1.0
    low = curiosity_score(expected_gain=0.2, uncertainty=0.3, novelty=0.2, cost=0.1)
    high = curiosity_score(expected_gain=0.9, uncertainty=0.9, novelty=0.9, cost=0.1)
    assert high > low
    cheap = curiosity_score(expected_gain=0.8, uncertainty=0.8, novelty=0.8, cost=0.0)
    costly = curiosity_score(expected_gain=0.8, uncertainty=0.8, novelty=0.8, cost=2.0)
    assert cheap > costly
    assert 0.0 <= low <= 1.0 and 0.0 <= high <= 1.0


def test_profiles_metamemory_and_curiosity(tmp_path):
    """Phase 7.2 — rebuilt attributes, scoped gaps, one question, stable resolution."""
    engine = _engine(tmp_path)
    assert engine.schema_version == SCHEMA_VERSION

    arm = engine.register_profile("arm", "project")
    arm_id = arm["profile_id"]
    arm_memories = [
        _profile_memory(engine, "arm1", {"motor_model": "NEMA17"},
                        text="The arm uses NEMA17 motors."),
        _profile_memory(engine, "arm2", {"camera_model": "M2000"},
                        text="The wrist camera is an M2000."),
        _profile_memory(engine, "arm3", {"gearbox": "20:1"},
                        text="The shoulder gearbox is 20:1."),
    ]
    for memory_id in arm_memories:
        engine.link_profile_memory(arm_id, memory_id)

    # ------------------------------------------------ rebuild from canonical state
    rebuilt = engine.rebuild_profile(arm_id)
    attributes = {item["attribute"]: item["value"] for item in rebuilt["attribute_evidence"]}
    assert attributes == {"motor_model": "NEMA17", "camera_model": "M2000", "gearbox": "20:1"}
    assert rebuilt["attributes"]["motor_model"] == "NEMA17"
    for item in rebuilt["attribute_evidence"]:
        assert item["evidence"], item
        assert item["evidence"][0]["memory_id"] in arm_memories
        assert item["evidence"][0]["event_ids"]
    assert rebuilt["open_gaps"] == []

    # ------------------------------------------------------- one gap, one question
    gaps = engine.detect_profile_gaps(arm_id, required=("motor_model", "payload_kg"))
    assert len(gaps) == 1, gaps
    payload_gap = gaps[0]
    assert payload_gap["attribute"] == "payload_kg"
    assert payload_gap["status"] == "open"
    assert payload_gap["question_id"]
    assert len(payload_gap["contributing_memory_ids"]) == 3
    assert engine.profile_gap_signals(arm_id) == ["payload_kg"]

    question = engine.get_question(payload_gap["question_id"]) or {}
    assert question["status"] == "open"
    assert question["scope"] == f"profile:{arm_id}"
    assert "payload_kg" in question["text"]
    assert any(
        link["target_type"] == "profile" and link["target_id"] == arm_id
        for link in question["links"]
    )

    # ------------------------------------------- rebuild is idempotent, no duplicates
    engine.rebuild_profile(arm_id, required=("payload_kg",))
    again = engine.detect_profile_gaps(arm_id, required=("payload_kg",))
    assert again[0]["gap_id"] == payload_gap["gap_id"]
    assert again[0]["question_id"] == payload_gap["question_id"]
    arm_questions = engine.questions(status="open", scope=f"profile:{arm_id}")
    assert len(arm_questions) == 1

    # ------------------------------------------------ metamemory and curiosity
    engine.refresh_curiosity()
    curious = engine.curiosity(limit=10)
    arm_curiosity = next(
        item for item in curious if item["question_id"] == payload_gap["question_id"]
    )
    assert arm_curiosity["knowledge_gap"] == "payload_kg"
    assert 0.0 < arm_curiosity["score"] <= 1.0
    assert arm_curiosity["expected_gain"] > 0.3
    assert arm_curiosity["novelty"] > 0.5, arm_curiosity
    assert engine.get_question(payload_gap["question_id"])["priority"] == arm_curiosity["score"]
    prediction = engine.get_prediction(arm_memories[0]) or {}
    assert prediction["knowledge_gap"] == "payload_kg"
    assert prediction["curiosity"] == arm_curiosity["score"]
    assert payload_gap["question_id"] in prediction["unresolved_questions"]
    snapshot = engine.metamemory()
    assert snapshot["gaps"]["open"] == 1
    assert snapshot["questions"]["open"] >= 1
    assert "procedural" in snapshot["coverage"]["missing_kinds"]
    assert snapshot["predictions"]["knowledge_gaps"] >= 1
    assert snapshot["policy_version"] == CURIOSITY_POLICY

    # ------------------------------------------------ unrelated project stays scoped
    drone = engine.register_profile("drone", "project")
    drone_id = drone["profile_id"]
    drone_memory = _profile_memory(engine, "drone1", {"motor_model": "2207"},
                                   text="The drone uses 2207 motors.")
    engine.link_profile_memory(drone_id, drone_memory)
    engine.rebuild_profile(drone_id)
    drone_gaps = engine.detect_profile_gaps(drone_id, required=("payload_kg",))
    assert len(drone_gaps) == 1
    assert drone_gaps[0]["question_id"] != payload_gap["question_id"]
    drone_question = engine.get_question(drone_gaps[0]["question_id"]) or {}
    assert drone_question["scope"] == f"profile:{drone_id}"
    assert len(engine.questions(status="open", scope=f"profile:{arm_id}")) == 1

    # ------------------------------------- supplying evidence retires gap and question
    payload_memory = _profile_memory(
        engine, "arm-payload", {"payload_kg": 2.4},
        text="The arm payload is 2.4 kg.",
    )
    engine.link_profile_memory(arm_id, payload_memory)
    engine.rebuild_profile(arm_id)
    resolved = engine.detect_profile_gaps(arm_id, required=("payload_kg",))
    assert resolved[0]["status"] == "retired"
    assert resolved[0]["resolved_by"] == [payload_memory]
    answered = engine.get_question(payload_gap["question_id"]) or {}
    assert answered["status"] == "answered"
    assert answered["resolution_ref"] == payload_memory
    assert engine.profile_gap_signals(arm_id) == []
    # The gap's prior state is still addressable.
    assert engine.profile_gaps(profile_id=arm_id, status="retired")

    # ----------------------------------- rebuild reproduces and does not reopen it
    rebuilt_again = engine.rebuild_profile(arm_id, required=("payload_kg",))
    attributes_again = {
        item["attribute"]: item["value"] for item in rebuilt_again["attribute_evidence"]
    }
    assert attributes_again["payload_kg"] == 2.4
    assert engine.get_question(payload_gap["question_id"])["status"] == "answered"
    assert engine.profile_gaps(profile_id=arm_id, status="open") == []
    engine.refresh_curiosity()
    cleared = engine.get_prediction(arm_memories[0]) or {}
    assert cleared["knowledge_gap"] is None
    assert float(cleared["curiosity"] or 0.0) == 0.0
    snapshot_after = engine.metamemory()
    # The arm gap is retired; the unrelated drone gap is still open and alone.
    assert snapshot_after["gaps"]["open"] == 1
    assert snapshot_after["gaps"]["by_attribute"].get("payload_kg") == 1

    # ------------------------------------------ a changed value leaves a history
    payload_v2 = _profile_memory(
        engine, "arm-payload-2", {"payload_kg": 3.0},
        text="The payload grew to 3.0 kg.",
    )
    engine.link_profile_memory(arm_id, payload_v2)
    rebuilt_v2 = engine.rebuild_profile(arm_id)
    values = {item["attribute"]: item["value"] for item in rebuilt_v2["attribute_evidence"]}
    assert values["payload_kg"] == 3.0
    history = rebuilt_v2["historical_states"]
    assert any(
        item["attribute"] == "payload_kg" and item["value"] == 2.4 and item["valid_to"]
        for item in history
    ), history
    assert rebuilt_v2["gaps"] == [] if "gaps" in rebuilt_v2 else True

    # --------------------------------------------------------------- self entity
    self_entity = engine.set_self_entity(arm_id) or {}
    assert self_entity["profile_id"] == arm_id
    assert self_entity["is_self"] is True
    assert (engine.self_entity() or {})["profile_id"] == arm_id

    # ------------------------------------------------------------- survives reopen
    engine.close()
    reopened = _engine(tmp_path)
    persisted = reopened.get_profile(arm_id) or {}
    assert persisted["attributes"]["payload_kg"] == 3.0
    assert (reopened.self_entity() or {})["profile_id"] == arm_id
    persisted_question = reopened.get_question(payload_gap["question_id"]) or {}
    assert persisted_question["status"] == "answered"
    assert persisted_question["resolution_ref"] == payload_memory
    reopened.close()
