"""Milestone 5 — adaptive recall and autonomous revision.

Phase 5.1 tests the lazy dynamics, association records, bounded reinforcement
and the separation between exposure, use and evidence confidence.
"""

from __future__ import annotations

import math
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
from shiko.results import Status


def _engine(root: Path) -> Engine:
    return open_engine(
        root / "alpha", "alpha",
        config=EngineConfig(embedder="hash", pipeline_debounce_ms=0),
    )


def _event(engine: Engine, text: str, *, event_id: str, at: datetime) -> str:
    envelope = build_envelope(
        text, event_id=event_id, actor=Actor("alpha", ActorKind.OWNER),
        session_id="m5", source_kind="user.message", observed_at=at,
    )
    captured = engine.capture(envelope)
    assert captured.ok
    return event_id


def _memory(
    engine: Engine, content: str, event_id: str, *, at: datetime,
    confidence: float | None = None,
) -> dict:
    return engine.create_memory(MemoryDraft(
        kind="semantic", content=content,
        evidence=(EvidenceInput(event_id),),
        event_time=at, confidence=confidence,
    ))


def test_lazy_dynamics_and_association_learning(tmp_path):
    """Phase 5.1 — decay is lazy, reinforcement is bounded, and access is not evidence."""
    engine = _engine(tmp_path)
    base = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    at30 = base + timedelta(days=30)

    _event(engine, "The wrist camera is heavy.", event_id="dyn-1", at=base)
    observed = _memory(engine, "The wrist camera is heavy.", "dyn-1", at=base, confidence=0.9)
    inferred = engine.derive_memory(
        [observed["memory_id"]],
        content="The wrist camera may be heavy.",
        kind="reflection",
        method="summary",
        policy_version="m5.test",
    )

    # Linking evidence does not transfer the observed claim's confidence.
    assert observed["confidence"] == 0.9
    assert inferred["confidence"] is None
    assert inferred["confidence"] != observed["confidence"]

    engine.set_dynamics(
        observed["memory_id"],
        activation=0.9,
        storage_strength=0.8,
        retrieval_strength=0.7,
        decay_rate=0.1,
        at=base,
    )
    raw_before = engine.get_dynamics(observed["memory_id"])
    events_before = len(engine.memory_events(memory_id=observed["memory_id"]))
    assert raw_before is not None

    decayed = engine.effective_dynamics(observed["memory_id"], at=at30)
    assert decayed is not None
    assert decayed["effective_activation"] == pytest_approx(0.9 * math.exp(-3.0))
    assert decayed["effective_storage_strength"] == pytest_approx(0.8 * math.exp(-3.0))
    assert decayed["effective_retrieval_strength"] == pytest_approx(0.7 * math.exp(-3.0))

    # Evaluating time alone must not write a dynamics row or a lifecycle event.
    raw_after = engine.get_dynamics(observed["memory_id"])
    assert raw_after == raw_before
    assert len(engine.memory_events(memory_id=observed["memory_id"])) == events_before

    # Reinforcement is bounded; it changes accessibility, never factual confidence.
    reinforced = engine.reinforce_memory(
        observed["memory_id"], amount=5.0, at=at30, session_id="m5",
    )
    assert reinforced is not None
    assert reinforced["activation"] == 1.0
    assert engine.get_memory(observed["memory_id"])["confidence"] == 0.9
    assert engine.get_session_activation(observed["memory_id"], session_id="m5")["activation"] == 1.0

    # Exposure, injection, known use and outcome are separate counters.
    evidence_before = len(engine.get_memory(observed["memory_id"])["evidence"])
    access = engine.record_memory_access(
        observed["memory_id"], recalled=True, injected=True, used=True,
        successful=True, at=at30,
    )
    assert access["retrieval_count"] == 1
    assert access["injection_count"] == 1
    assert access["utilization_count"] == 1
    assert access["successful_use_count"] == 1
    assert access["outcome_count"] == 1
    assert access["unknown_feedback_count"] == 0
    assert access["last_feedback"] == "success"
    assert access["last_used"] and access["last_injected"] and access["last_recalled"]
    assert len(engine.get_memory(observed["memory_id"])["evidence"]) == evidence_before

    # Unknown feedback is explicit and does not become evidence.
    unknown = engine.record_outcome(inferred["memory_id"], signal="used", at=at30)
    assert unknown.status is Status.OK and unknown.recorded is True
    assert unknown.feedback == "unknown"
    inferred_access = engine.get_memory_access(inferred["memory_id"])
    assert inferred_access["utilization_count"] == 1
    assert inferred_access["unknown_feedback_count"] == 1
    assert inferred_access["outcome_count"] == 0
    assert inferred_access["last_feedback"] == "unknown"

    failed = engine.record_outcome(observed["memory_id"], signal="failure", at=at30)
    assert failed.status is Status.OK
    assert engine.get_memory_access(observed["memory_id"])["failed_recall_count"] == 1
    assert engine.get_memory_access(observed["memory_id"])["outcome_count"] == 2
    assert engine.get_memory(observed["memory_id"])["confidence"] == 0.9

    # A signed inhibitor survives a reopen and has a lazy effective value.
    association = engine.add_association(
        observed["memory_id"], inferred["memory_id"],
        relation_type="contrast", weight=-0.8, confidence=0.7,
        activation=0.5, decay_rate=0.2, last_reinforced="2026-01-01T12:00:00Z",
    )
    assert association["weight"] == -0.8
    effective_edge = engine.effective_association(association["association_id"], at=at30)
    assert effective_edge is not None
    assert effective_edge["effective_weight"] == pytest_approx(-0.8 * math.exp(-6.0))
    assert effective_edge["weight"] == -0.8

    engine.close()
    engine = _engine(tmp_path)
    reopened = engine.associations_for(observed["memory_id"], direction="out")
    reopened_edge = next(item for item in reopened if item["association_id"] == association["association_id"])
    assert reopened_edge["weight"] == -0.8
    assert engine.get_memory(observed["memory_id"])["confidence"] == 0.9

    # Hebbian co-activation adds a bounded edge and never promotes confidence.
    coactive = engine.coactivate(
        [observed["memory_id"], inferred["memory_id"]], at=at30, amount=0.05,
    )
    assert coactive
    assert all(-1.0 <= float(item["weight"] or 0.0) <= 1.0 for item in coactive)
    assert engine.get_memory(observed["memory_id"])["confidence"] == 0.9
    assert engine.get_memory(inferred["memory_id"])["confidence"] is None

    engine.clear_session_dynamics("m5")
    assert engine.get_session_activation(observed["memory_id"], session_id="m5") is None
    engine.close()


def pytest_approx(value: float):
    """Small local tolerance helper so the reference calculation is explicit."""
    import pytest

    return pytest.approx(value, rel=1e-9, abs=1e-12)
