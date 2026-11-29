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
    Affect,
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


def _recalled_section(context: str) -> str:
    if "<shiko-recalled>" not in context:
        return ""
    return context.split("<shiko-recalled>", 1)[1].split("</shiko-recalled>", 1)[0]


def test_correction_contradiction_and_promotion(tmp_path):
    """Phase 5.2 — direct corrections, dated supersession and surviving disagreement."""
    engine = _engine(tmp_path)
    at = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    later = at + timedelta(days=2)

    _event(engine, "The camera weighs 82 g.", event_id="m52-1", at=at)
    original = _memory(
        engine, "The camera weighs 82 g.", "m52-1", at=at, confidence=0.9,
    )
    engine.set_memory_type(original["memory_id"], "fact")
    assert engine.get_event("m52-1")["provenance_class"] == "stated"
    assert engine.get_memory(original["memory_id"])["classifications"][0]["value"] == "fact"

    # A retelling with the same independence root is not a second observation.
    retelling = build_envelope(
        "The camera weighs 82 g.", event_id="m52-retell",
        actor=Actor("alpha", ActorKind.OWNER), session_id="m5",
        source_kind="user.message", observed_at=at,
        metadata={"independence_root": "m52-1"},
    )
    assert engine.capture(retelling).ok
    engine.attach_evidence(original["memory_id"], "m52-retell")
    assert engine.memory_independence_count(original["memory_id"]) == 1

    # Direct testimony changes current recall without a second source.
    corrected = engine.correct_memory(
        original["memory_id"], "The camera weighs 95 g.",
        actor=Actor("robin", ActorKind.USER), session_id="m5", at=later,
        memory_type="fact",
    )
    assert corrected["current_revision"] == 2
    assert corrected["revisions"][0]["content"] == "The camera weighs 82 g."
    assert corrected["revisions"][0]["status"] == "superseded"
    assert corrected["revisions"][0]["valid_to"] == "2026-02-03T12:00:00Z"
    assert corrected["revisions"][1]["status"] == "active"
    assert corrected["revisions"][1]["supersedes_revision"] == 1
    assert engine.memory_independence_count(original["memory_id"]) == 1
    assert engine.revision_at(original["memory_id"], at)["content"] == "The camera weighs 82 g."
    assert engine.revision_at(original["memory_id"], later)["content"] == "The camera weighs 95 g."
    known = engine.revision_known_at(
        original["memory_id"], datetime.now(timezone.utc) + timedelta(days=1),
    )
    assert known is not None and known["content"] == "The camera weighs 95 g."

    recalled = _recalled_section(engine.recall(
        "camera weighs", session_id="m5", budget_tokens=800,
    ).context)
    assert "The camera weighs 95 g." in recalled
    assert "The camera weighs 82 g." not in recalled
    assert "The camera weighs 82 g." in engine.get_memory(original["memory_id"])["revisions"][0]["content"]

    # Conflicting observers remain active and are marked as disputed, not merged.
    _event(engine, "The camera weighs 95 g.", event_id="m52-alt-1", at=at)
    _event(engine, "The camera weighs 96 g.", event_id="m52-alt-2", at=at)
    alt1 = _memory(engine, "The camera weighs 95 g.", "m52-alt-1", at=at)
    alt2 = _memory(engine, "The camera weighs 96 g.", "m52-alt-2", at=at)
    engine.mark_conflict(alt1["memory_id"], alt2["memory_id"], at=later, reason="two observers")
    assert engine.get_memory(alt1["memory_id"])["status"] == "active"
    assert engine.get_memory(alt2["memory_id"])["status"] == "active"
    assert engine.get_memory(alt1["memory_id"])["verification_status"] == "disputed"
    candidates = engine.conflict_candidates(alt1["memory_id"])
    assert any(item["memory_id"] == alt2["memory_id"] for item in candidates)

    # A near duplicate is advisory only; it is not silently merged.
    _event(engine, "The camera weighs approximately 96 grams.", event_id="m52-near", at=at)
    near = _memory(engine, "The camera weighs approximately 96 grams.", "m52-near", at=at)
    near_candidates = engine.conflict_candidates(alt2["memory_id"])
    assert any(item["memory_id"] == near["memory_id"] for item in near_candidates)
    assert engine.get_memory(alt2["memory_id"])["status"] == "active"
    assert engine.get_memory(near["memory_id"])["status"] == "active"

    # A dated hardware swap supersedes the old record but keeps it addressable.
    _event(engine, "The camera is the M2000.", event_id="m52-old", at=at)
    _event(engine, "The camera is the M3000.", event_id="m52-new", at=later)
    old = _memory(engine, "The camera is the M2000.", "m52-old", at=at)
    new = _memory(engine, "The camera is the M3000.", "m52-new", at=later)
    swapped = engine.supersede_memory(old["memory_id"], new["memory_id"], at=later)
    assert swapped["old"]["status"] == "superseded"
    assert swapped["new"]["status"] == "active"
    assert engine.get_memory(old["memory_id"])["status"] == "superseded"
    assert engine.get_memory(old["memory_id"])["revisions"][0]["superseded_by"] == new["memory_id"]
    assert engine.retrieve_candidates("M2000") == []
    assert engine.get_memory(old["memory_id"])["revisions"][-1]["content"] == "The camera is the M2000."

    # Provenance is explicit and can be corrected without changing the event text.
    inferred_event = build_envelope(
        "The service log implies a loose mount.", event_id="m52-inferred",
        actor=Actor("tool", ActorKind.TOOL), session_id="m5",
        source_kind="tool.read", observed_at=at,
        metadata={"provenance_class": "inferred"},
    )
    assert engine.capture(inferred_event).ok
    assert engine.get_event("m52-inferred")["provenance_class"] == "inferred"
    tagged = engine.set_provenance_class("m52-inferred", "observed")
    assert tagged["provenance_class"] == "observed"

    engine.close()


def pytest_approx(value: float):
    """Small local tolerance helper so the reference calculation is explicit."""
    import pytest

    return pytest.approx(value, rel=1e-9, abs=1e-12)


def test_graph_traversal_and_competition(tmp_path):
    """Phase 5.3 — bounded signed traversal, hub caps and visible competition."""
    engine = _engine(tmp_path)
    at = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    contents = {
        "hub": "workshop hub",
        "alpha": "camera build alpha",
        "beta": "camera build beta",
        "competitor": "camera build competitor",
        "rare": "rare diagnosis zephyr",
        "cause": "causal source quasar",
        "effect": "causal effect pulsar",
    }
    memories: dict[str, dict] = {}
    for key, content in contents.items():
        event_id = f"g53-{key}"
        _event(engine, content, event_id=event_id, at=at)
        memories[key] = _memory(engine, content, event_id, at=at, confidence=0.8)

    def assoc(source: str, target: str, relation: str, weight: float, **kwargs):
        return engine.add_association(
            memories[source]["memory_id"], memories[target]["memory_id"],
            relation_type=relation, weight=weight, confidence=0.8, **kwargs,
        )

    # A cycle is finite because edge/hop/seed caps terminate expansion.
    assoc("alpha", "beta", "semantic", 0.8)
    assoc("beta", "alpha", "semantic", 0.8)
    # Positive association reaches a memory that lexical retrieval did not.
    assoc("alpha", "rare", "causal", 0.7, provenance={"evidence_ids": ["g53-alpha"]})
    # A negative edge lowers an already-retrieved competitor, not an unrelated one.
    assoc("alpha", "competitor", "competes", 0.9)
    # Direction matters for a causal edge.
    assoc("cause", "effect", "causes", 0.8)
    # A popular hub has many edges but only a bounded slice is expanded.
    for index in range(20):
        event_id = f"g53-decoy-{index}"
        _event(engine, f"decoy note {index}", event_id=event_id, at=at)
        decoy = _memory(engine, f"decoy note {index}", event_id, at=at)
        engine.add_association(
            memories["hub"]["memory_id"], decoy["memory_id"],
            relation_type="semantic", weight=0.9,
        )

    trace: dict = {}
    camera = engine.retrieve_candidates(
        "camera build", limit=20, filters={"association_hops": 2}, trace=trace,
    )
    camera_by_id = {item["memory_id"]: item for item in camera}
    alpha = camera_by_id[memories["alpha"]["memory_id"]]
    beta = camera_by_id[memories["beta"]["memory_id"]]
    competitor = camera_by_id[memories["competitor"]["memory_id"]]
    rare = camera_by_id.get(memories["rare"]["memory_id"])
    assert rare is not None and "association" in rare["paths"]
    assert any(
        path["relation"] == "causal" and path["effect"] > 0 and path["evidence_ids"]
        for path in rare["association_paths"]
    )
    assert any(
        path["relation"] == "competes" and path["effect"] < 0
        for path in competitor["association_paths"]
    )
    assert beta["signals"]["association"] > 0
    assert competitor["signals"]["association"] < 0
    assert rare["signals"]["association"] > 0

    ablated = {
        item["memory_id"]: item for item in engine.retrieve_candidates(
            "camera build", limit=20,
            filters={"association_hops": 2, "weights": {"association": 0}},
        )
    }
    assert ablated[memories["alpha"]["memory_id"]]["signals"]["association"] == alpha["signals"]["association"]
    assert ablated[memories["competitor"]["memory_id"]]["signals"]["association"] == competitor["signals"]["association"]
    assert ablated[memories["competitor"]["memory_id"]]["final_score"] > competitor["final_score"]

    directed = engine.retrieve_candidates(
        "pulsar", limit=10, filters={"association_hops": 2},
    )
    assert memories["effect"]["memory_id"] in {item["memory_id"] for item in directed}
    reverse = engine.retrieve_candidates(
        "pulsar", limit=10,
        filters={"association_hops": 2, "association_min_weight": 0.01},
    )
    assert memories["cause"]["memory_id"] not in {item["memory_id"] for item in reverse}

    hub_trace: dict = {}
    hub_hits = engine.retrieve_candidates(
        "workshop hub", limit=30,
        filters={
            "association_hops": 1, "association_hub_cap": 3,
            "association_hub_fanout": 2,
        },
        trace=hub_trace,
    )
    hub_associations = [
        item for item in hub_hits if "association" in item["paths"]
    ]
    assert len(hub_associations) <= 2
    assert hub_trace["association_stats"]["hub_suppressed"] >= 1
    assert hub_trace["association_stats"]["expanded"] <= 2

    # The direct, non-associated candidate remains retrievable after the
    # negative edge is considered.
    direct = engine.retrieve_candidates(memories["competitor"]["memory_id"])
    assert [item["memory_id"] for item in direct] == [memories["competitor"]["memory_id"]]
    engine.close()


def test_recall_dependent_modulation_and_utility(tmp_path):
    """Phase 5.4 — injected/used/outcome signals and utility vs frequency."""
    engine = _engine(tmp_path)
    at = datetime(2026, 4, 1, 12, 0, tzinfo=timezone.utc)

    _event(engine, "camera alpha is heavy", event_id="m54-a", at=at)
    _event(engine, "camera beta is heavy", event_id="m54-b", at=at)
    used = engine.create_memory(MemoryDraft(
        kind="semantic", content="camera alpha is heavy",
        evidence=(EvidenceInput("m54-a"),), event_time=at, confidence=0.9,
        affect=Affect(valence=-0.4, arousal=0.7, confidence=0.8, source="attributed"),
    ))
    unused = _memory(engine, "camera beta is heavy", "m54-b", at=at, confidence=0.9)
    engine.set_context(
        used["memory_id"], encoding_context="bench", goals=["measure the camera"],
    )

    # A retrieval/injection records counters and an audit event, not evidence.
    before_confidence = engine.get_memory(used["memory_id"])["confidence"]
    evidence_before = len(engine.get_memory(used["memory_id"])["evidence"])
    recalled = engine.recall("camera alpha", session_id="m5", turn=7, budget_tokens=500)
    assert used["memory_id"] in recalled.memory_ids
    assert recalled.recall_signal["memories"]
    signal_item = recalled.recall_signal["memories"][0]
    assert signal_item["memory_id"] == used["memory_id"]
    assert signal_item["source"] == "recalled_material"
    assert signal_item["affect"]["valence"] == -0.4
    assert signal_item["encoding_context"] == "bench"
    access = engine.get_memory_access(used["memory_id"])
    assert access["retrieval_count"] >= 1 and access["injection_count"] >= 1
    assert access["utilization_count"] == 0
    assert access["utility"] is None
    assert len(engine.get_memory(used["memory_id"])["evidence"]) == evidence_before
    assert engine.get_memory(used["memory_id"])["confidence"] == before_confidence
    event_signals = {item["signal"] for item in engine.access_events(memory_id=used["memory_id"])}
    assert {"retrieved", "injected"} <= event_signals
    assert all(item["turn"] == 7 for item in engine.access_events(memory_id=used["memory_id"]))
    assert all(
        item["policy_version"] == "m5.utility.1"
        for item in engine.access_events(memory_id=used["memory_id"])
    )

    # Use and successful outcome raise utility; the unused memory does not.
    engine.record_memory_access(used["memory_id"], used=True, at=at, session_id="m5", turn=8)
    engine.record_memory_access(unused["memory_id"], used=False, at=at, session_id="m5", turn=8)
    engine.record_outcome(
        used["memory_id"], signal="success", session_id="m5", turn=9,
        policy_version="m5.utility.1",
    )
    used_access = engine.get_memory_access(used["memory_id"])
    unused_access = engine.get_memory_access(unused["memory_id"])
    assert used_access["utility"] > 0
    assert unused_access["utility"] is None
    assert used_access["successful_use_count"] == 1
    assert unused_access["successful_use_count"] == 0

    comparison = engine.compare_reinforcement([used["memory_id"], unused["memory_id"]])
    assert comparison[0]["utility_weighted"] > 0
    assert comparison[0]["divergence"] != comparison[1]["divergence"]

    # An unobserved use is explicit unknown feedback, not a fabricated success.
    unknown = engine.record_outcome(unused["memory_id"], signal="used", session_id="m5")
    assert unknown.feedback == "unknown"
    assert engine.get_memory_access(unused["memory_id"])["unknown_feedback_count"] == 1

    # Failed recall increments the failure counter and creates an audit event.
    before_failed = engine.get_memory_access(unused["memory_id"])["failed_recall_count"]
    failed = engine.record_recall_failure(unused["memory_id"], session_id="m5", turn=10)
    assert failed["failed_recall_count"] == before_failed + 1
    assert "failed" in {
        item["signal"] for item in engine.access_events(memory_id=unused["memory_id"])
    }

    # Edge access is recorded separately and survives reopen.
    edge = engine.add_association(
        used["memory_id"], unused["memory_id"],
        relation_type="semantic", weight=0.6, confidence=0.8,
    )
    engine.record_association_access(
        edge["association_id"], retrieved=True, injected=True,
        used=True, successful=True, session_id="m5", turn=11,
    )
    edge_events = engine.access_events(association_id=edge["association_id"])
    assert {"retrieved", "injected", "used", "successful"} <= {item["signal"] for item in edge_events}
    edge_access = engine.get_association(edge["association_id"])
    assert edge_access["retrieval_count"] == 1 and edge_access["successful_use_count"] == 1

    engine.close()
    engine = _engine(tmp_path)
    reopened = engine.get_memory_access(used["memory_id"])
    assert reopened["successful_use_count"] == used_access["successful_use_count"]
    assert reopened["utility"] == used_access["utility"]
    assert reopened["last_used"] is not None
    assert engine.get_association(edge["association_id"])["successful_use_count"] == 1
    assert engine.access_events(memory_id=used["memory_id"])
    engine.close()


def test_structural_support_and_refutation(tmp_path):
    """Phase 5.5 — structural grades separate extraction confidence from support."""
    engine = _engine(tmp_path)
    at = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
    names = {
        "well_source": "well source alpha",
        "well_target": "well target beta",
        "shared": "shared context gamma",
        "middle": "middle path delta",
        "spurious_source": "spurious source epsilon",
        "spurious_target": "gizmo target zeta",
        "spurious_peer": "spurious peer eta",
        "spurious_other": "spurious other theta",
        "spurious_neutral": "neutral note omega",
        "ambiguous_source": "ambiguous source iota",
        "ambiguous_target": "ambiguous target kappa",
        "direct": "direct statement lambda",
    }
    memories: dict[str, dict] = {}
    for key, content in names.items():
        event_id = f"g55-{key}"
        _event(engine, content, event_id=event_id, at=at)
        memories[key] = _memory(engine, content, event_id, at=at, confidence=0.9)

    def edge(source: str, target: str, relation: str, weight: float, confidence: float = 0.9):
        return engine.add_association(
            memories[source]["memory_id"], memories[target]["memory_id"],
            relation_type=relation, weight=weight, confidence=confidence,
        )

    well = edge("well_source", "well_target", "causal", 0.8)
    edge("well_source", "shared", "semantic", 0.5)
    edge("well_target", "shared", "semantic", 0.5)
    edge("well_source", "middle", "semantic", 0.5)
    edge("middle", "well_target", "semantic", 0.5)

    spurious = edge("spurious_source", "spurious_target", "causal", 0.05)
    edge("spurious_source", "spurious_peer", "semantic", 0.9)
    edge("spurious_target", "spurious_neutral", "semantic", 0.1)
    ambiguous = edge("ambiguous_source", "ambiguous_target", "causal", 0.5)

    well_before = engine.get_memory(memories["well_target"]["memory_id"])
    grades = {item["association_id"]: item for item in engine.grade_associations()}
    assert grades[well["association_id"]]["support_grade"] in {"A", "B"}
    assert grades[spurious["association_id"]]["support_grade"] == "F"
    assert grades[ambiguous["association_id"]]["support_grade"] == "inconclusive"
    assert grades[well["association_id"]]["support_detail"]["tests"]["neighbour_overlap"]["shared"]
    assert grades[well["association_id"]]["support_detail"]["tests"]["path_redundancy"]["alternative_paths"] >= 1
    assert grades[well["association_id"]]["support_detail"]["generation"]

    well_after = engine.get_memory(memories["well_target"]["memory_id"])
    assert well_after["confidence"] == well_before["confidence"]
    assert len(well_after["evidence"]) == len(well_before["evidence"])
    assert "support_grade" not in {item.code for item in engine.diagnostics.recent()}
    assert any(
        item.code == "support.grade_disagreement"
        for item in engine.diagnostics.recent()
    )

    # Rebuilding the graph and regrading is deterministic and preserves the grade.
    first = engine.get_association(well["association_id"])["support_grade"]
    second = {item["association_id"]: item for item in engine.grade_associations(seed=7)}
    assert second[well["association_id"]]["support_grade"] == first
    assert second[spurious["association_id"]]["support_grade"] == "F"

    default_hits = engine.retrieve_candidates("spurious source", limit=20)
    filtered = engine.retrieve_candidates(
        "spurious source", limit=20, filters={"min_support_grade": "B"},
    )
    default_ids = {item["memory_id"] for item in default_hits}
    filtered_ids = {item["memory_id"] for item in filtered}
    assert memories["spurious_target"]["memory_id"] in default_ids
    assert memories["spurious_target"]["memory_id"] not in filtered_ids
    direct = engine.retrieve_candidates(
        memories["direct"]["memory_id"], filters={"min_support_grade": "B"},
    )
    assert memories["direct"]["memory_id"] in {item["memory_id"] for item in direct}

    # A low grade never changes endpoint confidence or evidence.
    assert engine.get_memory(memories["spurious_target"]["memory_id"])["confidence"] == 0.9
    assert engine.get_memory(memories["spurious_target"]["memory_id"])["evidence"]
    engine.close()
