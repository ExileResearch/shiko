"""Milestone 4 — automatic recall.

Phase 4.1 is implemented here: direct, lexical, semantic and temporal candidate
retrieval with owner/visibility assertions, filters and pathway labels. Later
phases add fusion, the prompt band, the live adapter and prefetch.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from shiko import (
    Actor,
    ActorKind,
    ClassificationInput,
    Engine,
    EngineConfig,
    EvidenceInput,
    MemoryDraft,
    Visibility,
    build_envelope,
    open_engine,
)
from shiko.embeddings import HashEmbedding
from shiko.results import Status


def _engine(root: Path) -> Engine:
    return open_engine(
        root / "alpha", "alpha",
        config=EngineConfig(embedder="hash", pipeline_debounce_ms=0),
    )


def _event(engine: Engine, text: str, *, event_id: str, at: datetime, visibility=Visibility.PRIVATE):
    envelope = build_envelope(
        text, event_id=event_id, actor=Actor("alpha", ActorKind.OWNER),
        session_id="m4", source_kind="user.message", observed_at=at, visibility=visibility,
    )
    captured = engine.capture(envelope)
    assert captured.ok
    return event_id


def _memory(
    engine: Engine, content: str, event_id: str, *, at: datetime, kind: str = "semantic",
    subject: str | None = None, confidence: float | None = None,
    verification: str | None = None, status: str = "active",
    classifications: tuple[ClassificationInput, ...] = (),
):
    return engine.create_memory(MemoryDraft(
        kind=kind, content=content, evidence=(EvidenceInput(event_id),),
        subject_kind="device" if subject else None, subject_id=subject,
        event_time=at, confidence=confidence, verification_status=verification,
        status=status, classifications=classifications,
    ))


def test_candidate_retrieval(tmp_path):
    """Phase 4.1 — direct, lexical, semantic and temporal candidates are labelled."""
    engine = _engine(tmp_path)
    part_at = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    bracket_at = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)
    old_at = datetime(2026, 11, 12, 12, 0, tzinfo=timezone.utc)
    scale_at = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
    shared_at = datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)

    _event(engine, "The NEMA17-42 mount bracket arrived.", event_id="e-part", at=part_at)
    _event(engine, "The camera bracket is heavy.", event_id="e-bracket", at=bracket_at)
    _event(engine, "The camera bracket was light.", event_id="e-old", at=old_at)
    _event(engine, "Kitchen scale calibration.", event_id="e-scale", at=scale_at)
    _event(
        engine, "The camera bracket ships with the shared kit.", event_id="e-shared",
        at=shared_at, visibility=Visibility.DEPLOYMENT,
    )

    part = _memory(
        engine, "NEMA17-42 mount bracket", "e-part", at=part_at,
        subject="nema17-42", confidence=0.95, verification="supported",
        classifications=(ClassificationInput("epistemic", "fact", method="test"),),
    )
    bracket = _memory(
        engine, "The camera bracket is heavy.", "e-bracket", at=bracket_at,
        subject="camera", confidence=0.8, verification="unverified",
        classifications=(ClassificationInput("epistemic", "observation", method="test"),),
    )
    old = _memory(
        engine, "The camera bracket was light.", "e-old", at=old_at,
        subject="camera", confidence=0.8, status="superseded",
    )
    scale = _memory(engine, "Kitchen scale calibration.", "e-scale", at=scale_at)
    shared = _memory(engine, "The camera bracket ships with the shared kit.", "e-shared", at=shared_at)
    engine.close()

    engine = _engine(tmp_path)

    direct = engine.retrieve_candidates(part["memory_id"])
    assert [item["memory_id"] for item in direct] == [part["memory_id"]]
    assert "direct" in direct[0]["paths"]

    lexical = engine.retrieve_candidates("NEMA17-42")
    assert part["memory_id"] in {item["memory_id"] for item in lexical}
    assert any("lexical" in item["paths"] for item in lexical if item["memory_id"] == part["memory_id"])

    camera = engine.retrieve_candidates("camera bracket")
    ids = {item["memory_id"] for item in camera}
    assert bracket["memory_id"] in ids
    assert shared["memory_id"] in ids
    assert old["memory_id"] not in ids  # superseded is not current recall
    assert scale["memory_id"] not in ids

    # Semantic path is present even when the query shares no exact phrase.
    assert any("semantic" in item["paths"] for item in camera)

    windowed = engine.retrieve_candidates(
        "camera", limit=10,
        filters={
            "time_start": datetime(2026, 11, 5, tzinfo=timezone.utc),
            "time_end": datetime(2026, 11, 11, tzinfo=timezone.utc),
        },
    )
    windowed_ids = {item["memory_id"] for item in windowed}
    assert windowed_ids == {bracket["memory_id"]}
    assert "temporal" in windowed[0]["paths"]

    assert engine.retrieve_candidates("camera", filters={"kind": "episodic"}) == []
    assert {item["memory_id"] for item in engine.retrieve_candidates(
        "camera", filters={"entity_id": "camera"},
    )} == {bracket["memory_id"]}
    assert engine.retrieve_candidates("bracket", filters={"min_confidence": 0.9})[0]["memory_id"] == part["memory_id"]
    assert {item["memory_id"] for item in engine.retrieve_candidates(
        "bracket", filters={"verification_status": "supported"},
    )} == {part["memory_id"]}
    assert engine.retrieve_candidates(
        "camera", filters={"visibility": Visibility.DEPLOYMENT.value},
    )[0]["memory_id"] == shared["memory_id"]

    recalled = engine.recall("camera bracket", limit=3, budget_tokens=80)
    assert recalled.status is Status.OK
    assert bracket["memory_id"] in recalled.memory_ids
    assert "[" in recalled.context and "]" in recalled.context
    assert old["memory_id"] not in recalled.memory_ids
    assert recalled.matched_count >= len(recalled.memory_ids)
    assert recalled.tokens_estimated > 0
    assert "lexical" in recalled.recall_path

    tight = engine.recall("camera bracket", limit=3, budget_tokens=5)
    assert tight.status is Status.DEGRADED
    assert tight.context == ""
    assert tight.minimum_budget is not None and tight.minimum_budget > 5
    assert tight.excluded_by_budget >= 1 and tight.truncated is True
    assert tight.diagnostics[0].code == "recall.budget_too_small"

    # A new model version is a separate index. Before the rebuild, the semantic
    # path has no vectors for that version; lexical retrieval must still work.
    ids_before = {item["memory_id"] for item in engine.memories()}
    engine.set_embedder(HashEmbedding(dim=128, version="hash.v2"))
    unbuilt = engine.retrieve_candidates("camera bracket")
    assert bracket["memory_id"] in {item["memory_id"] for item in unbuilt}
    assert "semantic" not in next(
        item["paths"] for item in unbuilt if item["memory_id"] == bracket["memory_id"]
    )
    rebuilt = engine.rebuild_vectors()
    assert rebuilt["status"] == "ok"
    versions = {item["version"] for item in engine.vector_stats()["vectors"]}
    assert {"hash.v1", "hash.v2"} <= versions
    assert {item["memory_id"] for item in engine.memories()} == ids_before

    empty = engine.recall("zzzqx unrelated token")
    assert empty.status is Status.EMPTY
    assert empty.memory_ids == ()
    engine.close()
