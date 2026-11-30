"""Milestone 6 — decision models and generative arbitration.

Phase 6.1 proves that deterministic, Jev-Style and generative backends satisfy one
contract, that routing is per operation, that raw judgments are validated before
they can influence policy, and that an accepted decision plus policy replays to
the same memory mutation.

Live blocks are conditional:

* the generative block needs a configured completion backend
  (``SHIKO_ENV_FILE``/``SHIKO_LLM_*``);
* the Jev block needs a local server at ``SHIKO_JEV_URL`` (default
  ``http://127.0.0.1:8765``).

Both print an explicit ``BLOCKED`` line when unavailable. Set
``SHIKO_REQUIRE_JEV=1`` or ``SHIKO_REQUIRE_MODEL=1`` to turn a missing live
dependency into a failure when collecting evidence.

Observed on the 0.8B Jev release: the ``noul`` head is confident on a single
claim and collapses toward "false" when the state contains two conflicting
claims, and its answer depends on phrasing. The test records the raw scores
rather than choosing the question wording that makes the model look right.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shiko import (
    Actor,
    ActorKind,
    DecisionQuestion,
    DeterministicBackend,
    Engine,
    EngineConfig,
    EvidenceInput,
    GenerativeDecisionBackend,
    JevDecisionBackend,
    MemoryDraft,
    RecordedDecisionBackend,
    RoutePolicy,
    build_envelope,
    open_engine,
)
from shiko.backends import backend_from_env
from shiko.results import Status
from tests.support import REPO_ROOT

ARM_STIMULUS = (
    "I've been thinking about building that robotic arm again, but I don't "
    "think the NEMA17 motors will be strong enough."
)
OLD_CLAIM = "The NEMA17 motors are strong enough for the robotic arm."
NEW_CLAIM = "The NEMA17 motors may not be strong enough for the robotic arm."

ARTIFACTS = REPO_ROOT / "notes" / "plans" / "evidence" / "artifacts" / "milestone-6"

STAGE_A = (
    DecisionQuestion(
        "references_prior", "noul",
        "The stimulus refers to prior experience or an earlier project decision.",
        true_hint="It names an earlier build, part or conversation.",
        false_hint="It is a new topic with no earlier reference.",
    ),
    DecisionQuestion(
        "intent", "choice", "What is the primary intent of the stimulus?",
        options=("project_discussion", "command", "question", "small_talk"),
    ),
    DecisionQuestion(
        "useful_context", "noul",
        "Historical context would be useful before answering the stimulus.",
    ),
    DecisionQuestion(
        "significance", "score", "How significant is this information?",
        levels=("trivial", "minor", "notable", "important", "critical"),
    ),
    DecisionQuestion(
        "next_step", "choice", "What should happen next?",
        options=("retrieve_memory", "answer_directly", "ask_clarification", "delegate"),
    ),
    DecisionQuestion(
        "generative_needed", "noul",
        "A generative answer is required immediately, before any retrieval.",
    ),
)

STAGE_C = (
    DecisionQuestion(
        "contradiction", "noul",
        "The stimulus contradicts a stored project decision.",
        true_hint="The stored decision says the motors are adequate; the stimulus doubts it.",
        false_hint="The stimulus is compatible with the stored decision.",
    ),
    DecisionQuestion(
        "supersedes", "noul",
        "The stimulus represents a newer project state that should replace the old decision.",
    ),
    DecisionQuestion(
        "change_of_direction", "noul",
        "The stimulus represents a change in project direction rather than a detail.",
    ),
    DecisionQuestion(
        "ask_about_load", "noul",
        "The next response should ask for the motor load or torque requirement.",
    ),
)


def _engine(root: Path) -> Engine:
    return open_engine(
        root / "alpha", "alpha",
        config=EngineConfig(embedder="hash", pipeline_debounce_ms=0),
    )


def _arm_fixture(engine: Engine, tag: str) -> tuple[str, str, str]:
    """Seed one arm decision pair; return (event, old memory, new memory)."""
    at = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)
    old_event = f"m6-arm-{tag}-old"
    engine.capture(build_envelope(
        "We picked the NEMA17 motors for the robotic arm. They should be strong "
        "enough for the wrist.",
        event_id=old_event, actor=Actor("alpha", ActorKind.OWNER), session_id="m6",
        source_kind="user.message", observed_at=at,
    ))
    old = engine.create_memory(MemoryDraft(
        kind="semantic", content=OLD_CLAIM,
        evidence=(EvidenceInput(old_event),), event_time=at, confidence=0.8,
    ))
    engine.set_memory_type(old["memory_id"], "decision")
    new_event = f"m6-arm-{tag}-new"
    engine.capture(build_envelope(
        ARM_STIMULUS, event_id=new_event, actor=Actor("alpha", ActorKind.OWNER),
        session_id="m6", source_kind="user.message", observed_at=at,
    ))
    new = engine.create_memory(MemoryDraft(
        kind="semantic", content=NEW_CLAIM,
        evidence=(EvidenceInput(new_event),), event_time=at, confidence=0.7,
    ))
    engine.set_memory_type(new["memory_id"], "hypothesis")
    return old_event, old["memory_id"], new["memory_id"]


def _jev_health(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/healthz", timeout=2) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return None


def _save_artifact(name: str, payload: dict) -> Path:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return path


def _ask(
    engine: Engine, operation: str, old_memory: str, new_memory: str,
) -> dict:
    """Stage A (no context) → recall → Stage C (with context) → policy."""
    stage_a = engine.decide("recall.triage", ARM_STIMULUS, STAGE_A, session_id="m6")
    assert stage_a.status in {Status.OK, Status.DEGRADED}, stage_a.to_dict()
    assert stage_a.calls == 1
    assert stage_a.context_ids == ()

    recall = engine.recall(
        ARM_STIMULUS, limit=5, budget_tokens=800, session_id="m6", record_injection=False,
    )
    assert old_memory in recall.memory_ids, (old_memory, recall.memory_ids)

    stage_c = engine.decide(
        "memory.revise", ARM_STIMULUS, STAGE_C, context=recall, session_id="m6",
    )
    assert stage_c.status in {Status.OK, Status.DEGRADED}, stage_c.to_dict()
    assert stage_c.context_ids and old_memory in stage_c.context_ids
    assert isinstance(stage_c.answers["contradiction"]["value"], bool)
    assert 0.0 <= stage_c.answers["contradiction"]["confidence"] <= 1.0

    application = engine.apply_decision(
        stage_c.decision_id, memory_id=old_memory, replacement_memory_id=new_memory,
    )
    return {
        "stage_a": stage_a, "stage_c": stage_c, "application": application,
        "recall_ids": list(recall.memory_ids),
    }


def test_backend_contracts_and_composition(tmp_path):
    """Phase 6.1 — three backends, one contract, replayable policy application."""
    engine = _engine(tmp_path)
    _, rules_old, rules_new = _arm_fixture(engine, "rules")
    assert engine.schema_version == 15

    # ---------------------------------------------------------------- A. rules
    rules = {
        "references_prior": lambda request: (True, 0.88, "names an earlier arm build"),
        "intent": lambda request: ("project_discussion", 0.81, "first-person design talk"),
        "useful_context": lambda request: (True, 0.90, "prior decision constrains the answer"),
        "significance": lambda request: (3, 0.70, "hardware constraint"),
        "next_step": lambda request: ("retrieve_memory", 0.86, "the old decision matters"),
        "generative_needed": lambda request: (False, 0.72, "retrieval settles it"),
    }
    deterministic = DeterministicBackend(rules=rules)
    engine.configure_decisions(
        backends={"rules": deterministic},
        routes={"recall.triage": RoutePolicy(
            backend="rules", fallback="deterministic", min_confidence=0.6,
        )},
    )
    stage_a = engine.decide("recall.triage", ARM_STIMULUS, STAGE_A, session_id="m6", source="test")
    assert stage_a.status is Status.OK, stage_a.to_dict()
    assert stage_a.backend == "rules"
    assert stage_a.answers["references_prior"]["value"] is True
    assert stage_a.answers["intent"]["value"] in STAGE_A[1].options
    assert 0 <= stage_a.answers["significance"]["value"] < len(STAGE_A[3].levels)
    assert not stage_a.abstained
    # A deterministic rule is a point judgment; it must not invent a distribution.
    assert stage_a.answers["references_prior"]["probabilities"] == {}

    # An unanswered question degrades visibly instead of guessing.
    extra = STAGE_A + (DecisionQuestion("unknown_axis", "noul", "An axis with no rule exists."),)
    degraded = engine.decide("recall.triage", ARM_STIMULUS, extra, session_id="m6")
    assert degraded.status is Status.DEGRADED
    assert "unknown_axis" in degraded.abstained
    assert any(item.code == "decision.invalid_answers" for item in degraded.diagnostics)

    # A confidence floor abstains rather than promoting a weak judgment.
    strict = engine.decide(
        "recall.triage", ARM_STIMULUS, STAGE_A,
        route=RoutePolicy(backend="rules", fallback="deterministic", min_confidence=0.95),
    )
    assert "significance" in strict.abstained
    assert strict.answers["significance"]["abstained"] is True

    # Suggested writes are validated against the evidence that was supplied.
    write_check = RecordedDecisionBackend(responses=[{
        "answers": {"retain": {"value": True, "confidence": 0.9, "reason": "concrete constraint"}},
        "suggested_writes": [
            {"action": "supersede", "memory_id": "mem_not_supplied", "reason": "invented"},
            {"action": "delete", "memory_id": rules_old, "reason": "not an allowed action"},
            {"action": "retain", "memory_id": rules_old, "reason": "ok"},
        ],
    }])
    engine.configure_decisions(
        backends={"proc": write_check},
        routes={"memory.retain": RoutePolicy(backend="proc", fallback="")},
    )
    writes = engine.decide(
        "memory.retain", ARM_STIMULUS,
        (DecisionQuestion("retain", "noul", "Worth retaining?"),),
        context=({"id": rules_old, "text": OLD_CLAIM},),
    )
    assert writes.status is Status.DEGRADED
    assert len(writes.suggested_writes) == 1
    assert writes.suggested_writes[0]["action"] == "retain"
    assert sum(1 for item in writes.diagnostics if item.code == "decision.invalid_write") == 2

    # A non-memory operation cannot suggest writes; the field is ignored visibly.
    non_write = RecordedDecisionBackend(responses=[{
        "answers": {"intent": {"value": "question", "confidence": 0.8}},
        "suggested_writes": [{"action": "retrieve", "reason": "not a write"}],
    }])
    engine.configure_decisions(
        backends={"proc": non_write},
        routes={"recall.triage": RoutePolicy(backend="proc", fallback="")},
    )
    ignored = engine.decide(
        "recall.triage", ARM_STIMULUS,
        (DecisionQuestion("intent", "choice", "Intent?", options=("question", "command")),),
    )
    assert ignored.status is Status.OK
    assert ignored.suggested_writes == ()
    assert any(item.code == "decision.write_ignored" for item in ignored.diagnostics)

    # ------------------------------------------------- B. availability + fallback
    engine.configure_decisions(routes={
        "memory.retain": RoutePolicy(backend="jev", fallback="rules", timeout=0.5),
    })
    fallback = engine.decide(
        "memory.retain", ARM_STIMULUS, (DecisionQuestion("retain", "noul", "Worth retaining?"),),
        session_id="m6",
    )
    assert fallback.status in {Status.OK, Status.DEGRADED}
    assert fallback.fallback_from == "jev"
    assert fallback.backend == "rules"
    assert any(item.code == "decision.fallback" for item in fallback.diagnostics)

    engine.configure_decisions(routes={
        "memory.retain": RoutePolicy(backend="missing", fallback=""),
    })
    failed = engine.decide(
        "memory.retain", ARM_STIMULUS, (DecisionQuestion("retain", "noul", "Worth retaining?"),),
    )
    assert failed.status is Status.FAILED
    assert failed.decision_id
    assert any(item.code == "decision.failed" for item in failed.diagnostics)

    # ---------------------------------------------------------- C. generative
    completion = backend_from_env()
    live: dict[str, Any] = {"generative": "blocked", "jev": "blocked"}
    if completion is None:
        line = "BLOCKED: generative backend — no completion backend configured"
        print(line)
        live["generative"] = "no backend configured"
        if os.environ.get("SHIKO_REQUIRE_MODEL") == "1":
            raise AssertionError(line)
    else:
        _, gen_old, gen_new = _arm_fixture(engine, "gen")
        generative = GenerativeDecisionBackend(backend=completion)
        engine.configure_decisions(
            backends={"generative": generative},
            routes={
                "recall.triage": RoutePolicy(
                    backend="generative", fallback="rules", timeout=120.0, min_confidence=0.5,
                ),
                "memory.revise": RoutePolicy(
                    backend="generative", fallback="rules", timeout=120.0, min_confidence=0.5,
                ),
            },
        )
        started = time.perf_counter()
        run = _ask(engine, "generative", gen_old, gen_new)
        elapsed = time.perf_counter() - started
        stage_a, stage_c, application = run["stage_a"], run["stage_c"], run["application"]

        assert stage_a.model_id, "a live decision must record its model identity"
        assert stage_a.answers["intent"]["value"] in STAGE_A[1].options
        assert stage_a.answers["next_step"]["value"] in STAGE_A[4].options
        assert 0 <= stage_a.answers["significance"]["value"] <= 4
        assert isinstance(stage_c.answers["contradiction"]["value"], bool)
        assert stage_c.decision_id != stage_a.decision_id
        assert stage_c.input_hash != stage_a.input_hash

        record = engine.decision_records(operation="recall.triage", limit=1)[0]
        assert record["decision_id"] == stage_c.decision_id or record["decision_id"] == stage_a.decision_id
        assert record["model_id"] == stage_a.model_id
        assert record["policy_version"] == stage_a.policy_version
        assert record["input_provenance"]["stimulus_sha256"]

        if application.action == "supersede":
            assert application.status is Status.OK, application.to_dict()
            assert (engine.get_memory(gen_old) or {}).get("status") == "superseded"
            again = engine.apply_decision(
                stage_c.decision_id, memory_id=gen_old, replacement_memory_id=gen_new,
            )
            assert again.replayed is True and again.digest == application.digest
        else:
            assert application.action in {"keep", "keep_both", "abstain"}, application.to_dict()

        live["generative"] = {
            "model": stage_a.model_id, "elapsed_s": round(elapsed, 2),
            "stage_a": stage_a.answers, "stage_c": stage_c.answers,
            "contradiction": stage_c.answers["contradiction"],
            "application": application.to_dict(),
        }

        # A model reply that is prose, not JSON, is a visible backend failure.
        bad = RecordedDecisionBackend(responses=["I think the motors are fine."])
        engine.configure_decisions(
            backends={"bad": bad},
            routes={"recall.triage": RoutePolicy(backend="bad", fallback="rules")},
        )
        malformed = engine.decide("recall.triage", ARM_STIMULUS, STAGE_A)
        assert malformed.status is Status.DEGRADED
        assert malformed.fallback_from == "bad"
        assert any(item.code == "decision.fallback" for item in malformed.diagnostics)

    # ------------------------------------------------------------------ D. Jev
    jev_url = os.environ.get("SHIKO_JEV_URL", "http://127.0.0.1:8765")
    health = _jev_health(jev_url)
    if health is None:
        line = f"BLOCKED: jev backend — no server at {jev_url}"
        print(line)
        live["jev"] = "no server"
        if os.environ.get("SHIKO_REQUIRE_JEV") == "1":
            raise AssertionError(line)
    else:
        _, jev_old, jev_new = _arm_fixture(engine, "jev")
        jev = JevDecisionBackend(url=jev_url)
        engine.configure_decisions(
            backends={"jev": jev},
            routes={
                "recall.triage": RoutePolicy(backend="jev", fallback="rules", timeout=60.0),
                "memory.revise": RoutePolicy(backend="jev", fallback="rules", timeout=60.0),
            },
        )
        started = time.perf_counter()
        run = _ask(engine, "jev", jev_old, jev_new)
        elapsed = time.perf_counter() - started
        stage_a, stage_c, application = run["stage_a"], run["stage_c"], run["application"]

        assert stage_a.backend == "jev"
        assert stage_a.model_id.startswith("jev-style"), stage_a.model_id
        assert stage_a.calls == 1
        for answer in stage_a.answers.values():
            assert 0.0 <= answer["confidence"] <= 1.0
            assert answer["kind"] in {"noul", "choice", "score"}
            for probability in answer["probabilities"].values():
                assert 0.0 <= probability <= 1.0
        assert isinstance(stage_a.answers["references_prior"]["value"], bool)
        assert stage_a.answers["intent"]["value"] in STAGE_A[1].options
        assert 0 <= stage_a.answers["significance"]["value"] <= 4
        # A noul answer carries its own distribution, not a defaulted confidence.
        assert set(stage_a.answers["references_prior"]["probabilities"]) == {"true", "false"}
        assert "confidence_defaulted" not in stage_a.answers["references_prior"]["detail"]

        assert isinstance(stage_c.answers["contradiction"]["value"], bool)
        if application.action == "supersede":
            assert application.status is Status.OK, application.to_dict()
            assert (engine.get_memory(jev_old) or {}).get("status") == "superseded"
        else:
            assert application.action in {"keep", "keep_both", "abstain"}, application.to_dict()

        live["jev"] = {
            "model": stage_a.model_id, "health": health, "elapsed_s": round(elapsed, 2),
            "stage_a": stage_a.answers, "stage_c": stage_c.answers,
            "contradiction": stage_c.answers["contradiction"],
            "application": application.to_dict(),
        }

    # ------------------------------------- E. contradiction, replay, mutation
    _, rec_old, rec_new = _arm_fixture(engine, "rec")
    recorded = RecordedDecisionBackend(responses=[
        {"answers": {
            "contradiction": {"value": True, "confidence": 0.93, "reason": "old decision doubts"},
            "supersedes": {"value": True, "confidence": 0.88, "reason": "newer project state"},
        }},
        {"answers": {
            "contradiction": {"value": False, "confidence": 0.61, "reason": "compatible reading"},
            "supersedes": {"value": False, "confidence": 0.70, "reason": "not a replacement"},
        }},
    ])
    engine.configure_decisions(
        backends={"recorded": recorded},
        routes={"memory.revise": RoutePolicy(backend="recorded", fallback="rules")},
    )
    first = engine.decide("memory.revise", ARM_STIMULUS, STAGE_C[:2], session_id="m6")
    second = engine.decide("memory.revise", ARM_STIMULUS, STAGE_C[:2], session_id="m6")
    assert first.answers["contradiction"]["value"] is True
    assert second.answers["contradiction"]["value"] is False
    # Disagreement is preserved, never averaged into a third answer.
    assert first.answers["contradiction"]["value"] != second.answers["contradiction"]["value"]

    applied = engine.apply_decision(
        first.decision_id, memory_id=rec_old, replacement_memory_id=rec_new,
    )
    assert applied.action == "supersede", applied.to_dict()
    assert applied.memory_id == rec_old
    assert applied.digest and applied.transition["policy_version"] == "m6.revision.1"

    old_row = engine.get_memory(rec_old) or {}
    assert old_row["status"] == "superseded"
    assert str(old_row["current_revision"]) == "1"
    assert any(
        "NEMA17 motors are strong enough" in str(item.get("content"))
        for item in old_row.get("revisions", [])
    )
    assert engine.get_memory(rec_new)["status"] == "active"

    # The same decision and policy replay to the same mutation, without a new write.
    replay = engine.replay_decision(first.decision_id)
    assert replay.status is Status.OK
    assert replay.calls == 0
    assert replay.answers["contradiction"]["value"] is True
    assert replay.replay_of == first.decision_id
    assert replay.model_id == first.model_id

    revision_before = len(engine.get_memory(rec_old)["revisions"])
    again = engine.apply_decision(
        first.decision_id, memory_id=rec_old, replacement_memory_id=rec_new,
    )
    assert again.status is Status.OK
    assert again.replayed is True
    assert again.digest == applied.digest
    assert len(engine.get_memory(rec_old)["revisions"]) == revision_before

    # A different policy outcome for an already-applied decision is refused.
    conflicting = engine.apply_decision(
        first.decision_id, memory_id=rec_old, replacement_memory_id=rec_new,
        actor_kind="tool", provenance_class="observed", threshold=0.95,
    )
    assert conflicting.status is Status.FAILED
    assert any(item.code == "decision.already_applied" for item in conflicting.diagnostics)

    # The no-contradiction judgment asks for no mutation and says so.
    kept = engine.apply_decision(
        second.decision_id, memory_id=rec_old, replacement_memory_id=rec_new,
    )
    assert kept.action == "keep", kept.to_dict()
    assert kept.mutation == {}

    # An operation with no policy binding is unsupported, not silently accepted.
    unbound = engine.decide(
        "recall.rerank", ARM_STIMULUS, STAGE_C[:1], route=RoutePolicy(backend="rules"),
    )
    unbound_apply = engine.apply_decision(unbound.decision_id)
    assert unbound_apply.status is Status.UNSUPPORTED
    assert any(item.code == "decision.no_policy_binding" for item in unbound_apply.diagnostics)

    # --------------------------------------------------------- F. audit surface
    records = engine.decision_records(limit=100)
    assert len(records) >= 8
    for record in records:
        assert record["owner_id"] == "alpha"
        assert record["route"]["backend"]
        assert record["input_hash"]
        assert record["created_at"]
    history = engine.decisions_status()
    assert set(history["backends"]) >= {"deterministic", "jev", "generative"}
    assert history["records_table"] == "decision_records"

    artifact = _save_artifact("decision-contract.json", {
        "live": live,
        "records": [
            {key: record[key] for key in (
                "decision_id", "operation", "backend", "model_id", "status",
                "calls", "latency_ms", "fallback_from", "applied_action",
                "applied_digest", "input_hash", "policy_version",
            )}
            for record in records
        ],
        "recorded_revision": {
            "memory_id": rec_old, "status": engine.get_memory(rec_old)["status"],
            "current_revision": engine.get_memory(rec_old)["current_revision"],
        },
    })
    print(f"decision records: {len(records)} | artifact: {artifact}")
    if isinstance(live.get("jev"), dict) and isinstance(live.get("generative"), dict):
        print(
            "contradiction judgment | generative={} jev={}".format(
                live["generative"]["contradiction"]["value"],
                live["jev"]["contradiction"]["value"],
            )
        )
    engine.close()
