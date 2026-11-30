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
from typing import Any, Mapping

from shiko import (
    Actor,
    ActorKind,
    ComposedBackend,
    DecisionError,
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
from shiko.storage import SCHEMA_VERSION
from shiko.calibration import (
    apply_profile,
    evaluate,
    fit_calibration,
    fit_profile,
    metrics as reliability_metrics,
    split_cases,
    summarize_with_floors,
)
from shiko.results import Status
from tests.fixtures.m6_cases import (
    CASES,
    CLASSIFY,
    REINFORCE,
    RETAIN,
    REVISE,
)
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
    assert engine.schema_version == SCHEMA_VERSION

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


# --------------------------------------------------------------------------
# Phase 6.2 — calibration and fallback
# --------------------------------------------------------------------------

OPERATIONS = ("memory.retain", "memory.classify", "memory.reinforce", "memory.revise")
FIXED_FLOORS = {operation: 0.8 for operation in OPERATIONS}


def _strategy_rules():
    """A transparent deterministic baseline, written independently of the corpus."""

    def retain(request):
        text = request.stimulus.strip().lower()
        if text in {"thanks", "thank you", "ok", "cool", "sounds good"}:
            return False, 0.92, "acknowledgement"
        if text in {"hmm", "maybe", "ok then", "not sure yet"}:
            return True, 0.30, "too little content to judge"
        if len(text.split()) <= 1:
            return True, 0.30, "too little content to judge"
        return True, 0.86, "states a part, decision, measurement or constraint"

    def classify(request):
        text = request.stimulus.lower()
        if "decided" in text or "will be" in text:
            return "semantic", 0.88, "decision statement"
        if "tested" in text or "on 2026" in text or "last week" in text:
            return "episodic", 0.88, "dated observation"
        if "to flash" in text or " tap " in text or "clamp" in text:
            return "procedural", 0.86, "procedure"
        if "i'll" in text or "by friday" in text:
            return "commitment", 0.86, "promise"
        if "i prefer" in text or "i like" in text:
            return "profile", 0.86, "preference"
        if "constraint" in text or "suggests" in text:
            return "reflection", 0.82, "inference"
        return "semantic", 0.30, "no clear kind"

    def reinforce(request):
        text = request.stimulus.lower()
        if text.strip() in {"same as before.", "not sure yet.", "as before."}:
            return True, 0.30, "referential, no content of its own"
        if any(word in text for word in ("now designing", "arrived", "on order", "now being")):
            return False, 0.84, "new topic"
        if any(word in text for word in (
            "again", "still", "confirmed", "same as before", "same stall",
        )):
            return True, 0.88, "repeats a known observation"
        if len(text.split()) <= 4:
            return True, 0.30, "referential, no content of its own"
        return True, 0.35, "unclear"

    def contradiction(request):
        text = request.stimulus.lower()
        if any(word in text for word in ("maybe", "not sure", "could be")):
            return True, 0.30, "ambiguous"
        if any(word in text for word in (
            "after all", "i was wrong", "not be strong enough", "forget the nema17",
        )):
            return True, 0.90, "direct correction"
        if any(word in text for word in ("nothing has changed", "still plan", "unchanged")):
            return False, 0.88, "compatible"
        if any(word in text for word in ("bench scale", "datasheet", "torque meter")):
            return True, 0.86, "measurement conflicts"
        return True, 0.35, "unclear"

    def supersedes(request):
        text = request.stimulus.lower()
        if any(word in text for word in ("maybe", "not sure", "could be")):
            return True, 0.30, "ambiguous"
        if any(word in text for word in (
            "after all", "i was wrong", "forget the nema17", "needs a geared",
        )):
            return True, 0.86, "newer testimony"
        if any(word in text for word in ("nothing has changed", "still plan", "unchanged")):
            return False, 0.85, "no change"
        if any(word in text for word in ("bench scale", "datasheet", "torque meter")):
            return False, 0.80, "a measurement does not replace the decision"
        return False, 0.35, "unclear"

    return {
        "retain": retain, "memory_type": classify, "reinforce": reinforce,
        "contradiction": contradiction, "supersedes": supersedes,
    }


def _strategy_record(
    name: str, profile: Any, calibration: Any, held: Any, fixed: Any,
    *, elapsed: float | None = None,
) -> dict[str, Any]:
    record = {
        "profile": profile.to_dict(),
        "floors": dict(profile.floors),
        "notes": list(profile.notes),
        "calibration": calibration.to_dict(),
        "held_out": held.to_dict(),
        "held_out_fixed": {op: item.to_dict() for op, item in fixed.items()},
        "reliability": {
            operation: reliability_metrics(calibration.outcomes, operation)
            for operation in calibration.operations
        },
        "correct": sum(item.correct for item in held.operations.values()),
        "cases": sum(item.cases for item in held.operations.values()),
        "false_promotion": sum(item.false_promotion for item in held.operations.values()),
        "false_abstention": sum(item.false_abstention for item in held.operations.values()),
        "calls": sum(item.calls for item in held.outcomes),
        "fixed_correct": sum(item["correct"] for item in (
            {op: metrics.to_dict() for op, metrics in fixed.items()}
        ).values()),
    }
    if elapsed is not None:
        record["elapsed_s"] = round(elapsed, 2)
    return record


def test_calibration_and_fallback(tmp_path):
    """Phase 6.2 — calibrated thresholds, per-operation error, quota, retry."""
    engine = _engine(tmp_path)
    calibration_cases, held_out = split_cases(CASES, calibration=2 / 3)
    assert len(calibration_cases) == 32 and len(held_out) == 16
    assert {case.operation for case in calibration_cases} == set(OPERATIONS)

    baseline = DeterministicBackend(rules=_strategy_rules())
    engine.configure_decisions(backends={"rules": baseline})
    baseline_route = RoutePolicy(backend="rules", fallback="", timeout=5.0)

    # Fit maps and cross-validated floors on the calibration split only.
    profile, calibration = fit_profile(
        engine, calibration_cases, strategy="deterministic", route=baseline_route,
    )
    assert set(profile.floors) == set(OPERATIONS), profile.floors
    assert set(profile.maps) == set(OPERATIONS), profile.maps
    assert not profile.notes, profile.notes
    for operation, cal_map in profile.maps.items():
        assert 0.0 < cal_map.alpha < 1.0
        assert cal_map.cases >= 8
        assert all(0.0 <= y <= 1.0 for _, y in cal_map.points)
        scores = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        calibrated = [cal_map.calibrate(score) for score in scores]
        assert calibrated == sorted(calibrated), operation
        assert all(0.0 <= value <= 1.0 for value in calibrated)

    # Too little data is refused, not turned into a rate.
    guarded, reason = fit_calibration(
        calibration.outcomes[:3], "memory.retain", min_cases=8,
    )
    assert guarded is None and "insufficient_calibration" in reason

    held = apply_profile(
        evaluate(
            engine, held_out, strategy="deterministic", route=baseline_route,
            split="held-out",
        ),
        profile,
    )
    fixed = summarize_with_floors(held.outcomes, FIXED_FLOORS)
    strategies: dict[str, Any] = {
        "deterministic": _strategy_record(
            "deterministic", profile, calibration, held, fixed,
        )
    }
    for operation, item in held.operations.items():
        assert item.cases > 0, operation
        assert 0.0 <= item.coverage <= 1.0
        assert item.correct + item.incorrect == item.cases
    assert strategies["deterministic"]["correct"] >= 12, held.to_dict()
    print(
        f"deterministic held-out {strategies['deterministic']['correct']}"
        f"/{strategies['deterministic']['cases']} "
        f"floors={profile.floors}"
    )

    # ------------------------------------------------ live strategies, same rule
    jev_url = os.environ.get("SHIKO_JEV_URL", "http://127.0.0.1:8765")
    health = _jev_health(jev_url)
    completion = backend_from_env()
    backends: dict[str, Any] = {}
    if health is not None:
        backends["jev"] = JevDecisionBackend(url=jev_url)
    if completion is not None:
        backends["generative"] = GenerativeDecisionBackend(backend=completion)
    if "jev" in backends and "generative" in backends:
        backends["composed"] = ComposedBackend(
            primary=backends["jev"], escalator=backends["generative"],
            escalate_below=0.7,
        )
    if not backends:
        print("BLOCKED: no live strategy available; deterministic report only")
        if os.environ.get("SHIKO_REQUIRE_MODEL") == "1" or os.environ.get("SHIKO_REQUIRE_JEV") == "1":
            raise AssertionError("a live strategy was required but none is configured")

    for name, backend in backends.items():
        engine.configure_decisions(backends={name: backend})
        route = RoutePolicy(backend=name, fallback="", timeout=120.0)
        started = time.perf_counter()
        prof, calib = fit_profile(
            engine, calibration_cases, strategy=name, route=route,
        )
        result = apply_profile(
            evaluate(engine, held_out, strategy=name, route=route, split="held-out"),
            prof,
        )
        elapsed = time.perf_counter() - started
        assert set(result.operations) == set(OPERATIONS), (name, result.operations)
        for operation, item in result.operations.items():
            assert item.cases > 0, (name, operation)
            assert item.correct + item.incorrect == item.cases
            assert 0.0 <= item.coverage <= 1.0
        strategies[name] = _strategy_record(
            name, prof, calib, result,
            summarize_with_floors(result.outcomes, FIXED_FLOORS),
            elapsed=elapsed,
        )
        print(
            f"{name:12s} held-out calibrated "
            f"{strategies[name]['correct']}/{strategies[name]['cases']} "
            f"@raw0.8 {strategies[name]['fixed_correct']}/{strategies[name]['cases']} "
            f"floors={prof.floors} {elapsed:.1f}s"
        )

    # A weak strategy is measured and stays available, not deleted.
    for name in backends:
        assert name in engine.decisions_status()["backends"]
        assert strategies[name]["cases"] == len(held_out)

    # -------------------------------------------------- quota exhaustion + recovery
    quota_backend = RecordedDecisionBackend(responses=[
        {"answers": {"retain": {"value": True, "confidence": 0.9}}}
        for _ in range(8)
    ])
    engine.configure_decisions(
        backends={"quota": quota_backend},
        routes={"memory.retain": RoutePolicy(backend="quota", fallback="rules", quota=2)},
    )
    quota_results = []
    for index in range(3):
        result = engine.decide("memory.retain", f"the bracket uses M3 screws, pass {index}", (RETAIN,))
        quota_results.append({
            "index": index, "backend": result.backend, "status": result.status.value,
            "fallback_from": result.fallback_from, "calls": result.calls,
            "diagnostics": [item.code for item in result.diagnostics],
        })
    assert quota_results[0]["backend"] == "quota"
    assert quota_results[1]["backend"] == "quota"
    assert quota_results[2]["backend"] == "rules"
    assert quota_results[2]["fallback_from"] == "quota"
    assert "decision.quota_exhausted" in quota_results[2]["diagnostics"]
    assert quota_results[2]["status"] == "degraded"
    removed = engine.decisions.reset_quota()
    assert removed >= 1
    recovered = engine.decide("memory.retain", "the bracket uses M3 screws, after reset", (RETAIN,))
    assert recovered.backend == "quota", recovered.to_dict()

    # ------------------------------------------------------------- retry then success
    retry_backend = RecordedDecisionBackend(responses=[
        DecisionError("simulated 503", code="backend.http"),
        {"answers": {"retain": {"value": True, "confidence": 0.9}}},
    ])
    engine.configure_decisions(
        backends={"retry": retry_backend},
        routes={"memory.retain": RoutePolicy(backend="retry", fallback="", retries=1, max_calls=2)},
    )
    retried = engine.decide("memory.retain", "the base plate is 6 mm aluminium", (RETAIN,))
    assert retried.status is Status.OK
    assert retried.calls == 2
    assert any(item.code == "decision.retry" for item in retried.diagnostics)

    # Exhausted retries fall back visibly, and a quota of zero is unlimited.
    exhausted = RecordedDecisionBackend(responses=[DecisionError("still down", code="backend.http")])
    engine.configure_decisions(
        backends={"down": exhausted},
        routes={"memory.retain": RoutePolicy(backend="down", fallback="rules", retries=2, max_calls=3)},
    )
    failed = engine.decide("memory.retain", "the base plate is 8 mm steel", (RETAIN,))
    assert failed.backend == "rules"
    assert failed.fallback_from == "down"
    assert any(item.code == "decision.fallback" for item in failed.diagnostics)

    # --------------------------------------- ambiguous case settles unresolved
    engine.configure_decisions(
        backends={"rules": baseline},
        routes={"memory.retain": RoutePolicy(backend="rules", fallback="", min_confidence=0.8)},
    )
    ambiguous = next(
        case for case in CASES
        if case.operation == "memory.retain" and case.expected == "abstain"
    )
    unresolved = engine.decide(
        ambiguous.operation, ambiguous.stimulus, ambiguous.questions, session_id="m6",
    )
    assert unresolved.answers["retain"]["abstained"] is True
    application = engine.apply_decision(unresolved.decision_id)
    assert application.action == "abstain", application.to_dict()
    assert application.status is Status.OK
    assert any(item.code == "decision.unresolved" for item in application.diagnostics)
    ordinary = engine.decide("memory.retain", "the wrist uses an M2000 camera", (RETAIN,))
    assert ordinary.status is Status.OK

    # --------------------------------------------------------------- artifact
    artifact = _save_artifact("calibration.json", {
        "cases": len(CASES), "calibration_cases": len(calibration_cases),
        "held_out_cases": len(held_out), "operations": list(OPERATIONS),
        "floors": {name: record["floors"] for name, record in strategies.items()},
        "strategies": strategies,
        "quota": quota_results, "retry_calls": retried.calls,
        "unresolved": application.to_dict(),
    })
    print(f"calibration artifact: {artifact}")
    engine.close()


# --------------------------------------------------------------------------
# Phase 6.3 — decision models inside recall
# --------------------------------------------------------------------------

RERANK_WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
RERANK_K = 3
FALSE_RECALL_BOUND = 0.25


class _GradeOracle:
    """A perfect reranker: an upper bound, not a model."""

    name = "oracle"
    model_id = "grade-oracle"
    model_version = "1"
    calls = 0

    def __init__(self, grades: Mapping[str, int]) -> None:
        self._grades = dict(grades)

    def decide(self, request: Any, *, timeout: float = 0.0) -> Any:
        from shiko.decisions import BackendReply

        self.calls += 1
        answers: dict[str, Any] = {}
        for question in request.questions:
            memory_id = question.name[len("cand_"):]
            grade = int(self._grades.get(memory_id, 0))
            probability = 0.95 if grade >= 2 else (0.75 if grade == 1 else 0.08)
            answers[question.name] = {"noul": probability}
        return BackendReply(
            answers=answers, model_id=self.model_id, model_version="1", backend="oracle",
        )


class _FailingBackend:
    name = "down"
    model_id = ""
    model_version = ""
    calls = 0

    def decide(self, request: Any, *, timeout: float = 0.0) -> Any:
        self.calls += 1
        raise DecisionError("simulated rerank outage", code="decision.unreachable")


def _seed_recall_corpus(engine: Engine) -> dict[str, str]:
    from datetime import datetime, timezone

    from tests.fixtures.m6_recall import MEMORIES

    at = datetime(2026, 11, 21, 9, 0, tzinfo=timezone.utc)
    ids: dict[str, str] = {}
    for key, text in MEMORIES.items():
        event_id = f"m6-recall-{key}"
        engine.capture(build_envelope(
            text, event_id=event_id, actor=Actor("alpha", ActorKind.OWNER),
            session_id="m6r", source_kind="user.message", observed_at=at,
        ))
        memory = engine.create_memory(MemoryDraft(
            kind="semantic", content=text,
            evidence=(EvidenceInput(event_id),), event_time=at, confidence=0.8,
        ))
        ids[key] = memory["memory_id"]
    return ids


def _recall_run(
    engine: Engine, cue: str, *, rerank: str = "", weight: float = 0.0,
    candidates: int = 8, session_id: str = "", record_injection: bool = False,
    timeout: float = 8.0,
) -> Any:
    return engine.recall(
        cue, limit=5, budget_tokens=800, session_id=session_id,
        filters={
            "rerank": rerank, "rerank_weight": weight,
            "rerank_candidates": candidates, "rerank_timeout": timeout,
        },
        record_injection=record_injection,
    )


def test_decision_models_inside_recall(tmp_path):
    """Phase 6.3 — bounded reranking, RRF fallback, budget, audited injection."""
    from shiko.decisions import BackendReply  # noqa: F401  (documents the contract)
    from shiko.ranking import choose_weight, ndcg, sweep_weight
    from tests.fixtures.m6_recall import CALIBRATION_CUES, HELD_OUT_CUES

    engine = _engine(tmp_path)
    ids = _seed_recall_corpus(engine)
    assert engine.schema_version == SCHEMA_VERSION

    def grades_for(cue: Mapping[str, Any]) -> dict[str, int]:
        return {ids[key]: int(grade) for key, grade in cue["grades"].items()}

    # ------------------------------------------------------- nDCG sanity
    assert ndcg(["a", "b"], {"a": 2, "b": 0}, 2) == 1.0
    assert ndcg(["b", "a"], {"a": 2, "b": 0}, 2) < 1.0
    assert ndcg([], {"a": 2}, 5) == 0.0

    # -------------------------------------------- calibration sweep (oracle)
    calibration_runs = []
    for item in CALIBRATION_CUES:
        grades = grades_for(item)
        engine.configure_decisions(backends={"oracle": _GradeOracle(grades)})
        # weight 0 still judges and records every signal without moving the order
        result = _recall_run(engine, item["cue"], rerank="oracle", weight=0.0)
        assert result.rerank_trace["status"] == "applied", result.rerank_trace
        assert result.rerank_trace["policy_version"] == "m6.rerank.1"
        calibration_runs.append({
            "candidates": list(result.candidate_trace), "grades": grades,
        })

    table = sweep_weight(calibration_runs, RERANK_WEIGHTS, k=RERANK_K)
    chosen = choose_weight(table, max_false_recall=FALSE_RECALL_BOUND)
    weight = float(chosen["weight"])
    assert weight > 0.0, table

    # ------------------------------------------------------- held-out comparison
    rrf_scores: list[float] = []
    rerank_scores: list[float] = []
    false_recalls: list[float] = []
    for item in HELD_OUT_CUES:
        grades = grades_for(item)
        baseline = _recall_run(engine, item["cue"])
        assert baseline.rerank_trace["status"] == "disabled", baseline.rerank_trace
        engine.configure_decisions(backends={"oracle": _GradeOracle(grades)})
        reranked = _recall_run(engine, item["cue"], rerank="oracle", weight=weight)
        assert reranked.rerank_trace["status"] == "applied"
        rrf_scores.append(ndcg(baseline.memory_ids, grades, RERANK_K))
        rerank_scores.append(ndcg(reranked.memory_ids, grades, RERANK_K))
        false_recalls.append(
            1.0 if any(
                memory_id in grades and grades[memory_id] <= 0
                for memory_id in reranked.memory_ids[:RERANK_K]
            ) else 0.0
        )
        # The reranker reorders candidates; it never adds one.
        assert set(reranked.memory_ids) <= {
            entry["memory_id"] for entry in reranked.candidate_trace
        }
        # Judged candidates are named in the trace.
        judged = {entry["memory_id"] for entry in reranked.rerank_trace["judged"]}
        assert judged
        assert judged <= {entry["memory_id"] for entry in reranked.candidate_trace}

    mean_rrf = sum(rrf_scores) / len(rrf_scores)
    mean_rerank = sum(rerank_scores) / len(rerank_scores)
    mean_false = sum(false_recalls) / len(false_recalls)
    assert mean_rerank >= mean_rrf, (mean_rrf, mean_rerank)
    assert any(rr > rf + 1e-9 for rf, rr in zip(rrf_scores, rerank_scores)), (
        rrf_scores, rerank_scores,
    )
    assert mean_false <= FALSE_RECALL_BOUND, mean_false

    # ------------------------------------------------------ budget on candidates
    engine.configure_decisions(backends={"oracle": _GradeOracle({})})
    bounded = _recall_run(engine, HELD_OUT_CUES[0]["cue"], rerank="oracle", candidates=3)
    assert bounded.rerank_trace["candidates"] <= 3
    assert len(bounded.rerank_trace["judged"]) <= 3

    # ------------------------------------------------- unavailable backend → RRF
    engine.configure_decisions(backends={"down": _FailingBackend()})
    baseline = _recall_run(engine, HELD_OUT_CUES[1]["cue"])
    degraded = _recall_run(engine, HELD_OUT_CUES[1]["cue"], rerank="down")
    assert degraded.status is Status.DEGRADED
    assert "rerank:failed" in degraded.degraded_layers
    assert any(item.code == "recall.rerank_degraded" for item in degraded.diagnostics)
    assert degraded.memory_ids == baseline.memory_ids
    assert degraded.rerank_trace["status"] == "failed"
    assert degraded.rerank_trace["policy_version"] == "m6.rerank.1"

    # ------------------------------------------------------- audited injection
    engine.configure_decisions(
        backends={"oracle": _GradeOracle(grades_for(HELD_OUT_CUES[2]))},
    )
    injected = _recall_run(
        engine, HELD_OUT_CUES[2]["cue"], rerank="oracle", weight=weight,
        session_id="m6r", record_injection=True,
    )
    assert injected.injection_id
    rows = engine.injection_log(session_id="m6r", limit=5)
    row = next(item for item in rows if item["injection_id"] == injected.injection_id)
    assert row["policy_version"] == "m6.rerank.1"
    assert row["rerank"]["status"] == "applied"
    assert row["rerank"]["judged"]
    assert [item["memory_id"] for item in row["rerank"]["judged"]] == \
        row["envelope"]["rerank"]["judged"]

    # ------------------------------------------------------------- live Jev pass
    jev_url = os.environ.get("SHIKO_JEV_URL", "http://127.0.0.1:8765")
    health = _jev_health(jev_url)
    live: dict[str, Any] = {"status": "blocked"}
    if health is None:
        print("BLOCKED: jev rerank — no server")
        if os.environ.get("SHIKO_REQUIRE_JEV") == "1":
            raise AssertionError("live Jev rerank was required but no server is reachable")
    else:
        engine.configure_decisions(backends={"jev": JevDecisionBackend(url=jev_url)})
        live_calibration = []
        for item in CALIBRATION_CUES:
            grades = grades_for(item)
            result = _recall_run(
                engine, item["cue"], rerank="jev", weight=0.0, candidates=8, timeout=20.0,
            )
            assert result.rerank_trace["status"] in {"applied", "abstained"}, result.rerank_trace
            live_calibration.append({"candidates": list(result.candidate_trace), "grades": grades})
        live_table = sweep_weight(live_calibration, RERANK_WEIGHTS, k=RERANK_K)
        live_choice = choose_weight(live_table, max_false_recall=FALSE_RECALL_BOUND)
        live_weight = float(live_choice["weight"])
        live_rrf: list[float] = []
        live_rerank: list[float] = []
        for item in HELD_OUT_CUES:
            grades = grades_for(item)
            baseline = _recall_run(engine, item["cue"])
            result = _recall_run(
                engine, item["cue"], rerank="jev", weight=live_weight, timeout=20.0,
            )
            live_rrf.append(ndcg(baseline.memory_ids, grades, RERANK_K))
            live_rerank.append(ndcg(result.memory_ids, grades, RERANK_K))
        live = {
            "status": "ran", "health": health, "weight": live_weight,
            "table": live_table,
            "rrf_ndcg": round(sum(live_rrf) / len(live_rrf), 4),
            "rerank_ndcg": round(sum(live_rerank) / len(live_rerank), 4),
            "floors": live_choice,
        }
        print(
            f"jev rerank held-out nDCG rrf={live['rrf_ndcg']} "
            f"rerank={live['rerank_ndcg']} weight={live_weight}"
        )

    artifact = _save_artifact("rerank.json", {
        "weights": list(RERANK_WEIGHTS), "calibration": table, "chosen": chosen,
        "held_out": {
            "rrf_ndcg": round(mean_rrf, 4), "rerank_ndcg": round(mean_rerank, 4),
            "false_recall": round(mean_false, 4),
            "per_cue": [
                {"cue": item["cue"], "rrf": round(rrf, 4), "rerank": round(rr, 4)}
                for item, rrf, rr in zip(HELD_OUT_CUES, rrf_scores, rerank_scores)
            ],
        },
        "budget": bounded.rerank_trace,
        "degraded": degraded.rerank_trace,
        "injection": {
            "injection_id": injected.injection_id, "policy_version": row["policy_version"],
            "judged": row["rerank"]["judged"],
        },
        "live": live,
    })
    print(
        f"rerank held-out nDCG rrf={mean_rrf:.3f} rerank={mean_rerank:.3f} "
        f"false_recall={mean_false:.3f} weight={weight} | artifact: {artifact}"
    )
    engine.close()


# --------------------------------------------------------------------------
# Phase 6.4 — epistemic agenda and triage
# --------------------------------------------------------------------------


def test_epistemic_agenda_and_triage(tmp_path):
    """Phase 6.4 — anomalies, deduplicated questions, triage, recall placement."""
    engine = _engine(tmp_path)
    _, old, new = _arm_fixture(engine, "anom")
    before = engine.get_memory(old) or {}
    before_confidence = float(before.get("confidence") or 0.0)
    before_evidence = len(before.get("evidence") or [])

    # ------------------------------------------------ conflict → anomaly + question
    conflict = engine.mark_conflict(old, new)
    anomaly = conflict["anomaly"]
    assert anomaly["kind"] == "contradiction"
    assert anomaly["status"] == "promoted"
    assert conflict["triage"]["outcome"] == "ask"
    assert conflict["triage"]["question_id"]

    questions = engine.questions(status="open")
    assert len(questions) == 1, questions
    question = questions[0]
    assert question["kind"] == "conflict_resolution"
    links = {(item["target_type"], item["target_id"]) for item in question["links"]}
    assert ("memory", old) in links and ("memory", new) in links
    assert question["premise"] == [old, new]
    assert question["policy_version"] == "m6.triage.1"

    # --------------------------------------------------------------- deduplication
    engine.mark_conflict(old, new)
    assert len(engine.anomalies()) == 1
    assert len(engine.questions()) == 1
    assert engine.get_anomaly(anomaly["anomaly_id"])["occurrences"] == 2

    # ------------------------------------------------------------ noise is ignored
    noisy = engine.record_anomaly(
        "sensory_outlier", "camera frame flickered for one frame",
        trigger_ref="sensor-1", severity=0.1,
    )
    decisions = engine.triage_anomalies()
    noise_decision = next(
        item for item in decisions if item["anomaly_id"] == noisy["anomaly_id"]
    )
    assert noise_decision["outcome"] == "ignore"
    assert engine.get_anomaly(noisy["anomaly_id"])["status"] == "ignored"
    assert len(engine.questions()) == 1

    # ------------------------------------------------------- missing profile attribute
    profile = engine.register_profile(
        "alpha", "agent", attributes={"timezone": "NST"},
    )
    gaps = engine.detect_profile_gaps(
        profile["profile_id"], required=("timezone", "display_name"),
    )
    assert len(gaps) == 1, gaps
    assert gaps[0]["outcome"] == "ask"
    gap_question = engine.get_question(gaps[0]["question_id"]) or {}
    assert gap_question["kind"] == "missing_attribute"
    assert any(
        item["target_type"] == "profile" and item["target_id"] == profile["profile_id"]
        for item in gap_question["links"]
    )
    assert "display_name" in gap_question["text"]

    # ------------------------------------------------ model triage abstains visibly
    engine.configure_decisions(backends={
        "triager": RecordedDecisionBackend(responses=[{
            "answers": {
                "worth_asking": {"value": True, "confidence": 0.9},
                "action": {"abstain": True, "reason": "not confident enough"},
            },
        }]),
    })
    unresolved = engine.record_anomaly(
        "unresolved_reference", "the bracket part number is unknown",
        trigger_ref="pn-1", severity=0.7,
    )
    triaged = engine.triage_anomalies(backend="triager")
    row = next(item for item in triaged if item["anomaly_id"] == unresolved["anomaly_id"])
    assert row["abstained"] is True
    assert row["question_id"], "the deterministic fallback kept the question open"
    kept_open = engine.get_question(row["question_id"]) or {}
    assert kept_open["status"] == "open"
    records = engine.decision_records(operation="anomaly.triage", limit=5)
    assert records, "the triage decision is recorded"
    assert records[0]["policy_version"] == "m6.triage.1"

    # ------------------------------------------------ recall presents unresolved work
    recalled = engine.recall(
        "Which motors are in the arm?", limit=5, budget_tokens=1200,
        session_id="m6e", record_injection=True,
    )
    assert "<shiko-questions>" in recalled.context, recalled.context
    assert "unresolved" in recalled.context
    assert "disagree" in recalled.context
    rows = engine.injection_log(session_id="m6e", limit=1)
    assert rows and rows[0]["sections"].get("questions") is True

    # ------------------------------------------- no canonical confidence or evidence change
    after = engine.get_memory(old) or {}
    assert float(after.get("confidence") or 0.0) == before_confidence
    assert len(after.get("evidence") or []) == before_evidence
    assert after.get("verification_status") == "disputed"

    # ------------------------------------------------------------- survives reopen
    anomaly_count = len(engine.anomalies())
    question_count = len(engine.questions())
    engine.close()
    reopened = _engine(tmp_path)
    assert len(reopened.anomalies()) == anomaly_count
    assert len(reopened.questions()) == question_count
    persisted = reopened.get_question(question["question_id"]) or {}
    assert persisted["status"] == "open"
    assert len(persisted["links"]) == 2
    artifact = _save_artifact("epistemic-agenda.json", {
        "anomalies": reopened.anomalies(),
        "questions": reopened.questions(),
        "decisions": triaged,
        "recall_sections": rows[0]["sections"] if rows else {},
    })
    print(
        f"anomalies={anomaly_count} questions={question_count} "
        f"recall questions section={rows[0]['sections'].get('questions') if rows else None} "
        f"| artifact: {artifact}"
    )
    reopened.close()
