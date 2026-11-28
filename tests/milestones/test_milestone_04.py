"""Milestone 4 — automatic recall.

Phase 4.1 is implemented here: direct, lexical, semantic and temporal candidate
retrieval with owner/visibility assertions, filters and pathway labels. Later
phases add fusion, the prompt band, the live adapter and prefetch.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from shiko import (
    Actor,
    Affect,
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
from shiko.adapters.hermes import ShikoProvider
from shiko.embeddings import HashEmbedding
from shiko.results import Status

REPO_ROOT = Path(__file__).resolve().parents[2]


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



def test_fusion_and_prompt_assembly(tmp_path):
    """Phase 4.2 — RRF, one slot per memory, deadlines and the envelope."""
    engine = _engine(tmp_path)
    at = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    _event(engine, "The wrist camera bracket is heavy.", event_id="fusion-1", at=at)
    _event(engine, "The wrist camera bracket needs a brace.", event_id="fusion-2", at=at)
    bracket = _memory(
        engine, "The wrist camera bracket is heavy.", "fusion-1", at=at,
        subject="camera", confidence=0.9,
    )
    brace = _memory(engine, "The wrist camera bracket needs a brace.", "fusion-2", at=at)

    trace: dict = {}
    candidates = engine.retrieve_candidates(
        "wrist camera bracket", limit=10, deadline_ms=1000, trace=trace,
    )
    ids = [item["memory_id"] for item in candidates]
    assert len(ids) == len(set(ids))
    assert bracket["memory_id"] in ids and brace["memory_id"] in ids
    bracket_hit = next(item for item in candidates if item["memory_id"] == bracket["memory_id"])
    assert {"lexical", "semantic"} <= set(bracket_hit["paths"])
    expected_score = sum(1.0 / (60 + rank) for rank in bracket_hit["path_ranks"].values())
    assert abs(bracket_hit["score"] - expected_score) < 1e-9
    assert trace["layers"]["direct"]["status"] == "completed"
    assert trace["layers"]["lexical"]["status"] == "completed"
    assert trace["layers"]["semantic"]["status"] == "completed"
    assert bracket["memory_id"] in trace["baseline_order"]

    recalled = engine.recall("wrist camera bracket", limit=2, budget_tokens=120, deadline_ms=1000)
    assert recalled.status is Status.OK
    assert len(recalled.memory_ids) == len(set(recalled.memory_ids))
    assert recalled.layer_trace and recalled.baseline_order
    assert "lexical" in recalled.recall_path
    assert recalled.matched_count >= len(recalled.memory_ids)
    assert recalled.included_count == len(recalled.memory_ids)

    capped = engine.recall(
        "wrist camera bracket", limit=2, budget_tokens=120,
        filters={"session_cap": 1},
    )
    assert capped.included_count == 1
    assert capped.excluded_by_budget >= 1
    assert capped.truncated is True
    assert capped.excluded_refs

    class SlowHash(HashEmbedding):
        def embed(self, texts):
            time.sleep(0.25)
            return super().embed(texts)

    engine.set_embedder(SlowHash())
    slow = engine.recall("wrist camera bracket", limit=2, budget_tokens=120, deadline_ms=20)
    assert slow.status is Status.DEGRADED
    assert slow.memory_ids  # lexical results survive a stalled semantic layer
    assert any(
        layer["layer"] == "semantic" and layer["status"] == "timed_out"
        for layer in slow.layer_trace
    )
    assert any(item.startswith("semantic:timed_out") for item in slow.degraded_layers)
    engine.close()



def test_provider_continuity(tmp_path):
    """Phase 4.3 — provider recall, status, sanitation and session rebinding."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    provider = ShikoProvider()
    assert provider.is_available() is True
    provider.initialize(
        "session-1", hermes_home=str(home), agent_identity={"name": "Alpha Prime"},
        agent_context="primary", platform="unit",
    )
    engine = provider.engine
    assert engine is not None and engine.owner_id == "alpha-prime"

    provider.sync_turn(
        "<shiko-memory>stale recalled text</shiko-memory> I found a camera for the wrist.",
        "How heavy is it?", session_id="session-1",
        turn_author={"id": "u1", "name": "Robin"},
    )
    events = engine.events(session_id="session-1")
    user_event = next(item for item in events if item["source_kind"] == "hermes.turn.user")
    assert "<shiko-memory>" not in user_event["content"]
    assert "I found a camera" in user_event["content"]

    engine.create_memory(MemoryDraft(
        kind="semantic", content="The wrist camera is heavy.",
        evidence=(EvidenceInput(user_event["event_id"]),), subject_kind="device", subject_id="camera",
        event_time=datetime(2026, 11, 24, 9, 0, tzinfo=timezone.utc),
    ))
    provider._recent_event_ids.clear()
    provider._invalidate_warm("session-1", reason="test")
    context = provider.prefetch("How heavy is the wrist camera?")
    assert context.startswith("<shiko-memory>") and "The wrist camera is heavy." in context
    status = provider.recall_status()
    assert status is not None and status.provider_label == "SHIKO" and status.count == 1

    assert provider.prefetch("thanks") == ""
    assert provider.recall_status() is None

    provider.on_delegation("weigh the camera", "measured 82 g", child_session_id="child-1")
    delegation = next(
        item for item in engine.events(session_id="session-1")
        if item["source_kind"] == "hermes.delegation.report"
    )
    assert delegation["actor_kind"] == "subagent" and delegation["actor_id"] == "child-1"

    provider.on_session_switch("session-2")
    assert provider._session_id == "session-2"
    provider.shutdown()
    assert engine.closed is True



def test_adapter_inbox_spool(tmp_path):
    """Phase 4.3 — a host event survives an unavailable engine and drains once."""
    home = tmp_path / "spool-home"
    home.mkdir()
    provider = ShikoProvider()
    provider.initialize("spool-1", hermes_home=str(home), platform="unit")
    first_engine = provider.engine
    assert first_engine is not None
    first_engine.close()
    provider._engine = None

    provider.sync_turn(
        "<shiko-memory>old</shiko-memory> The spooled camera note.", "",
        session_id="spool-1",
    )
    assert provider._inbox_path is not None and provider._inbox_path.exists()
    assert "The spooled camera note." in provider._inbox_path.read_text(encoding="utf-8")

    provider.initialize("spool-2", hermes_home=str(home), platform="unit")
    engine = provider.engine
    assert engine is not None
    contents = [item["content"] for item in engine.events()]
    assert "The spooled camera note." in contents
    assert not provider._inbox_path.exists()
    provider.shutdown()


def test_prefetch_warm_and_expiry(tmp_path):
    """Phase 4.3 — queued recall is consumed once and expires without injection."""
    home = tmp_path / "warm-home"
    home.mkdir()
    provider = ShikoProvider()
    provider.initialize("warm-1", hermes_home=str(home), platform="unit")
    engine = provider.engine
    assert engine is not None
    event = build_envelope(
        "The wrist camera is heavy.", event_id="warm-event",
        actor=Actor("alpha", ActorKind.OWNER), session_id="warm-1",
        source_kind="user.message",
    )
    assert engine.capture(event).ok
    engine.create_memory(MemoryDraft(
        kind="semantic", content="The wrist camera is heavy.",
        evidence=(EvidenceInput("warm-event"),),
    ))

    provider.queue_prefetch("camera", session_id="warm-1")
    for _ in range(100):
        if provider._warm:
            break
        time.sleep(0.01)
    assert provider._warm
    first = provider.prefetch("camera", session_id="warm-1")
    assert first.startswith("<shiko-memory>")
    assert not provider._warm  # the warm entry is consumed once

    provider._prefetch_ttl = 0.01
    provider.queue_prefetch("camera", session_id="warm-1")
    for _ in range(100):
        if provider._warm:
            break
        time.sleep(0.01)
    time.sleep(0.05)
    assert provider._take_warm("warm-1") is None  # expired, not injected as fresh
    second = provider.prefetch("camera", session_id="warm-1")
    assert second.startswith("<shiko-memory>")
    assert provider.recall_status() is not None
    provider.shutdown()


def test_two_phase_prefetch(tmp_path):
    """Phase 4.6 — a warm cue is consumed once; stale and cross-session bands never leak."""
    home = tmp_path / "two-phase-home"
    home.mkdir()
    provider = ShikoProvider()
    provider.initialize("phase46", hermes_home=str(home), platform="unit")
    engine = provider.engine
    assert engine is not None
    at = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)

    _event(engine, "The wrist camera is heavy.", event_id="phase46-1", at=at)
    _memory(engine, "The wrist camera is heavy.", "phase46-1", at=at, confidence=0.9)
    for index in range(12):
        event_id = f"phase46-noise-{index}"
        _event(engine, f"workshop note {index}", event_id=event_id, at=at)
        _memory(engine, f"workshop note {index}", event_id, at=at)

    provider._recent_event_ids.clear()
    real_recall = engine.recall

    def delayed_recall(*args, **kwargs):
        # Make the difference between a cold recall and a warm consume visible.
        time.sleep(0.05)
        return real_recall(*args, **kwargs)

    engine.recall = delayed_recall

    cold_started = time.perf_counter()
    cold = provider.prefetch("wrist camera", session_id="phase46")
    cold_elapsed = time.perf_counter() - cold_started
    assert "The wrist camera is heavy." in cold
    assert provider.last_prefetch_mode == "cold"

    provider.queue_prefetch("wrist camera", session_id="phase46")
    for _ in range(200):
        if provider._warm:
            break
        time.sleep(0.01)
    assert "phase46" in provider._warm
    queued = provider._warm["phase46"]
    assert queued.fingerprint and queued.epoch == provider._session_epoch("phase46")

    warm_started = time.perf_counter()
    warm = provider.prefetch("wrist camera", session_id="phase46")
    warm_elapsed = time.perf_counter() - warm_started
    assert warm == cold
    assert provider.last_prefetch_mode == "warm"
    assert warm_elapsed < cold_elapsed
    assert not provider._warm, "a warm band is consumed once"

    log = engine.injection_log(session_id="phase46")
    sources = [item["source"] for item in log]
    assert "hermes" in sources and "hermes-warm" in sources
    warm_rows = [item for item in log if item["source"] == "hermes-warm"]
    assert warm_rows and warm_rows[0]["sections"]["prefetch"] == "warm"
    codes = {item.code for item in engine.diagnostics.recent()}
    assert {"adapter.prefetch_cold", "adapter.prefetch_warm"} <= codes

    # A different cue discards the queued band and falls back to cold recall.
    provider.queue_prefetch("wrist camera", session_id="phase46")
    for _ in range(200):
        if provider._warm:
            break
        time.sleep(0.01)
    mismatch = provider.prefetch("hammer", session_id="phase46")
    assert provider.last_prefetch_mode == "cold"
    assert not provider._warm
    assert "The wrist camera is heavy." not in mismatch

    # An expired entry is discarded, not injected as fresh.
    provider._prefetch_ttl = 0.01
    provider.queue_prefetch("wrist camera", session_id="phase46")
    for _ in range(200):
        if provider._warm:
            break
        time.sleep(0.01)
    time.sleep(0.03)
    stale = provider.prefetch("wrist camera", session_id="phase46")
    assert provider.last_prefetch_mode == "cold"
    assert not provider._warm
    assert "The wrist camera is heavy." in stale
    assert "adapter.prefetch_stale" in {item.code for item in engine.diagnostics.recent()}
    provider._prefetch_ttl = 30.0

    # A queue that completes after a session switch must not repopulate the old
    # session's cache.
    provider.queue_prefetch("wrist camera", session_id="phase46")
    provider.on_session_switch("phase46-next", reset=True)
    time.sleep(0.15)
    assert "phase46" not in provider._warm
    assert "phase46-next" not in provider._warm
    next_context = provider.prefetch("wrist camera", session_id="phase46-next")
    assert provider.last_prefetch_mode == "cold"
    assert "The wrist camera is heavy." in next_context

    # The event that produced the current turn is never retrieved by the next
    # prefetch; the engine receives both user and assistant event exclusions.
    provider.sync_turn("The gimbal needs a brace.", "noted", session_id="phase46-turn")
    turn_events = engine.events(session_id="phase46-turn")
    user_event = next(
        item for item in turn_events if item["source_kind"] == "hermes.turn.user"
    )
    assistant_event = next(
        item for item in turn_events if item["source_kind"] == "hermes.turn.assistant"
    )
    current = engine.create_memory(MemoryDraft(
        kind="semantic", content="The gimbal needs a brace.",
        evidence=(EvidenceInput(user_event["event_id"]),),
        event_time=at, confidence=0.8,
    ))
    assert current["memory_id"] in {
        item["memory_id"] for item in engine.retrieve_candidates("gimbal")
    }
    excluded = engine.retrieve_candidates(
        "gimbal",
        filters={
            "exclude_event_ids": [user_event["event_id"], assistant_event["event_id"]],
        },
    )
    assert current["memory_id"] not in {item["memory_id"] for item in excluded}

    provider._invalidate_warm("phase46-turn", reason="test")
    seen: dict = {}

    def spy_recall(*args, **kwargs):
        seen["filters"] = kwargs.get("filters")
        return delayed_recall(*args, **kwargs)

    engine.recall = spy_recall
    current_context = provider.prefetch("gimbal", session_id="phase46-turn")
    assert provider.last_prefetch_mode == "cold"
    assert "The gimbal needs a brace." not in current_context
    assert seen["filters"] is not None
    assert set(seen["filters"]["exclude_event_ids"]) == set(
        provider._recent_event_ids["phase46-turn"]
    )
    engine.recall = real_recall
    provider.shutdown()


@pytest.mark.host
def test_live_adapter_and_continuity(tmp_path):
    """Phase 4.3 — real Hermes host injects a seeded Shiko memory after restart."""
    import json
    import os
    import shutil
    import subprocess

    if os.environ.get("SHIKO_LIVE") != "1":
        pytest.skip("live Hermes parity: set SHIKO_LIVE=1")

    agent_root = Path(os.environ.get("SHIKO_HERMES_AGENT_ROOT") or Path.home() / ".hermes" / "hermes-agent")
    assert (agent_root / "run_agent.py").exists(), f"no Hermes checkout at {agent_root}"
    candidates = sorted(
        Path.home().glob(".hermes/installs/*/environments/*/venv/bin/python"),
        key=lambda path: path.stat().st_mtime, reverse=True,
    )
    assert candidates, "no Hermes runtime interpreter found under ~/.hermes/installs"
    python = candidates[0]

    home = tmp_path / "host-home"
    plugin = home / "plugins" / "shiko"
    plugin.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "__init__.py", plugin / "__init__.py")
    shutil.copy(REPO_ROOT / "plugin.yaml", plugin / "plugin.yaml")
    shutil.copytree(REPO_ROOT / "shiko", plugin / "shiko")

    root = home / "shiko"
    engine = open_engine(root, "alpha", config=EngineConfig(embedder="hash"))
    captured = engine.capture_text(
        "The wrist camera is heavy.", event_id="host-seed",
        session_id="host-seed", source_kind="seed",
    )
    assert captured.ok
    engine.create_memory(MemoryDraft(
        kind="semantic", content="The wrist camera is heavy.",
        evidence=(EvidenceInput("host-seed"),), subject_kind="device", subject_id="camera",
    ))
    engine.close()

    history = home / "history.json"
    first_requests = home / "requests-first.json"
    second_requests = home / "requests-second.json"
    env = {
        "HERMES_HOME": str(home), "SHIKO_HOME": str(root), "SHIKO_OWNER": "alpha",
        "SHIKO_EMBEDDER": "hash", "PYTHONPATH": str(agent_root),
        "HERMES_SKIP_UPDATE_CHECK": "1", "NO_COLOR": "1",
    }

    def drive(extra: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(python), str(REPO_ROOT / "tests" / "milestones" / "host_driver.py"),
             "--session-id", "parity-session", "--provider", "shiko", *extra],
            cwd=str(agent_root), env={**os.environ, **env},
            capture_output=True, text=True, timeout=300, check=False,
        )

    first = drive(["--turn", "first", "--history-out", str(history), "--requests-out", str(first_requests)])
    assert first.returncode == 0, first.stderr[-4000:]
    second = drive(["--turn", "second", "--history-in", str(history), "--requests-out", str(second_requests)])
    assert second.returncode == 0, second.stderr[-4000:]

    bodies = json.loads(second_requests.read_text(encoding="utf-8"))
    assert any(
        "The wrist camera is heavy." in json.dumps(body)
        for body in bodies if body is not None
    ), "seeded Shiko memory never reached the restarted host request"



def test_associative_recall_pipeline(tmp_path):
    """Phase 4.4 — cues fan out, associations expand, and competition selects."""
    engine = _engine(tmp_path)
    at = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    old = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
    engine.register_entity("object", "shoes", entity_id="shoes")

    events = {}
    for index in range(12):
        event_id = f"shoes-{index}"
        _event(engine, f"shoe memory {index}", event_id=event_id, at=at if index < 5 else old)
        events[index] = event_id

    def memory(index, content, **kwargs):
        return _memory(
            engine, content, events[index], at=at if index < 5 else old,
            subject="shoes" if index < 4 else None, **kwargs,
        )

    store = memory(0, "I saw running shoes at the store yesterday.", confidence=0.9)
    child = memory(1, "My child needs a new pair of shoes.", confidence=0.85)
    worn = memory(2, "The worn sole on my old boots is like the shoes.", confidence=0.8)
    size = memory(3, "I recorded the shoe size as 42.", confidence=0.9)
    jingle = memory(4, "The shoe commercial jingle is stuck in my head.", confidence=0.9)
    for index in range(5, 12):
        memory(index, f"unrelated workshop note {index}")

    engine.add_association(store["memory_id"], worn["memory_id"], relation_type="semantic", weight=0.9)
    engine.add_association(child["memory_id"], size["memory_id"], relation_type="semantic", weight=0.8)

    trace: dict = {}
    hits = engine.retrieve_candidates(
        "I need new shoes", limit=10,
        filters={
            "time_start": datetime(2026, 11, 20, tzinfo=timezone.utc),
            "time_end": datetime(2026, 11, 21, tzinfo=timezone.utc),
            "association_hops": 2,
            "session_cap": 0,
        },
        trace=trace,
    )
    ids = {item["memory_id"] for item in hits}
    targets = {store["memory_id"], child["memory_id"], worn["memory_id"], size["memory_id"]}
    assert targets <= ids
    assert jingle["memory_id"] not in [item["memory_id"] for item in hits[:4]]
    paths = {path for item in hits for path in item["paths"]}
    assert {"lexical", "semantic", "temporal", "entity", "association"} <= paths
    assert trace["candidate_trace"]
    assert all("signals" in item and "evidence_ids" in item for item in trace["candidate_trace"])
    assert any(item["kept"] for item in trace["candidate_trace"])

    direct = engine.retrieve_candidates(store["memory_id"])
    assert [item["memory_id"] for item in direct] == [store["memory_id"]]
    assert "direct" in direct[0]["paths"]
    assert engine.retrieve_candidates("zzzqx qqqzz nonsense") == []
    engine.close()



def test_knowledge_base_opt_in(tmp_path):
    """Phase 4.4 — KB is opt-in, path-configurable and read-only."""
    kb = tmp_path / "knowledge"
    kb.mkdir()
    (kb / "gearbox.md").write_text(
        "# Gearbox\n\nThe gearbox uses a 3:1 reduction and needs a 6 mm shaft.\n",
        encoding="utf-8",
    )
    root = tmp_path / "kb-engine"
    engine = open_engine(
        root, "alpha",
        config=EngineConfig(embedder="hash", kb_path=kb, pipeline_debounce_ms=0),
    )

    # Opt-in is explicit; without it the KB contributes nothing.
    assert engine.recall("gearbox reduction").status is Status.EMPTY

    external = engine.recall(
        "gearbox reduction", filters={"include_kb": True}, budget_tokens=200,
    )
    assert external.status is Status.OK
    assert external.memory_ids == ()
    assert "[kb]" in external.context and "3:1 reduction" in external.context
    assert external.external_refs and external.external_refs[0]["path"].endswith("gearbox.md")
    assert "kb" in external.recall_path
    assert any(
        layer["layer"] == "kb" and layer["status"] == "completed"
        for layer in external.layer_trace
    )

    missing = engine.recall(
        "gearbox", filters={"include_kb": True, "kb_path": tmp_path / "absent"},
    )
    assert missing.status is Status.DEGRADED
    assert any(item.startswith("kb:unavailable") for item in missing.degraded_layers)
    engine.close()



def test_optional_recall_layers(tmp_path):
    """Phase 4.4 — affect, context, prospective, sensory and repair layers."""
    engine = _engine(tmp_path)
    at = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    _event(engine, "The wrist camera is heavy.", event_id="layers-1", at=at)
    _event(engine, "The wrist camera needs a brace.", event_id="layers-2", at=at)
    _event(engine, "Pending wrist camera check.", event_id="layers-3", at=at)
    _event(engine, "Wrist camera image note.", event_id="layers-4", at=at)
    _event(engine, "Anti-pattern: do not overtighten the wrist camera.", event_id="layers-5", at=at)

    affect = engine.create_memory(MemoryDraft(
        kind="semantic", content="The wrist camera feels alarming.",
        evidence=(EvidenceInput("layers-1"),),
        affect=Affect(valence=-0.8, arousal=0.7, confidence=0.9, source="attributed"),
    ))
    context = _memory(engine, "The wrist camera mount is under load.", "layers-2", at=at)
    engine.set_context(context["memory_id"], encoding_context="wrist camera mount")
    prospective = _memory(engine, "Check the wrist camera payload.", "layers-3", at=at)
    engine.add_intention(
        "check the wrist camera payload", memory_id=prospective["memory_id"],
        status="pending", triggers=["payload measurement"],
    )
    sensory = _memory(engine, "The wrist camera image is blurred.", "layers-4", at=at)
    engine.add_sensory(sensory["memory_id"], "vision", description="wrist camera image")
    repair = engine.create_memory(MemoryDraft(
        kind="reflection", content="Do not overtighten the wrist camera.",
        evidence=(EvidenceInput("layers-5"),),
        classifications=(ClassificationInput("memory_type", "anti_pattern", method="test"),),
    ))

    assert any(
        "affective" in item["paths"]
        for item in engine.retrieve_candidates(
            "wrist camera", filters={"affect": {"valence": -0.8, "arousal": 0.7, "tolerance": 0.2}},
        )
        if item["memory_id"] == affect["memory_id"]
    )
    assert any(
        "contextual" in item["paths"]
        for item in engine.retrieve_candidates("wrist camera", filters={"context": "wrist camera"})
        if item["memory_id"] == context["memory_id"]
    )
    assert any(
        "prospective" in item["paths"]
        for item in engine.retrieve_candidates(
            "wrist camera", filters={"include_prospective": True},
        )
        if item["memory_id"] == prospective["memory_id"]
    )
    assert any(
        "sensory" in item["paths"]
        for item in engine.retrieve_candidates(
            "wrist camera", filters={"include_sensory": True},
        )
        if item["memory_id"] == sensory["memory_id"]
    )
    assert any(
        "repair" in item["paths"]
        for item in engine.retrieve_candidates("wrist camera", filters={"mode": "repair"})
        if item["memory_id"] == repair["memory_id"]
    )
    engine.close()



def test_session_cues(tmp_path):
    """Phase 4.4 — recent session context and pending intentions seed recall."""
    engine = _engine(tmp_path)
    at = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    _event(engine, "The wrist camera payload is still unknown.", event_id="session-cue-1", at=at)
    payload = _memory(engine, "The wrist payload is 82 g.", "session-cue-1", at=at)
    _event(engine, "Check the wrist payload before the next run.", event_id="session-cue-2", at=at)
    intention_memory = _memory(engine, "The wrist payload check is pending.", "session-cue-2", at=at)
    engine.add_intention(
        "check the wrist payload", memory_id=intention_memory["memory_id"],
        status="pending", triggers=["next run"],
    )

    trace: dict = {}
    hits = engine.retrieve_candidates(
        "what about that?", session_id="m4", trace=trace,
    )
    by_id = {item["memory_id"]: item for item in hits}
    assert payload["memory_id"] in by_id
    assert "contextual" in by_id[payload["memory_id"]]["paths"]
    assert intention_memory["memory_id"] in by_id
    assert "prospective" in by_id[intention_memory["memory_id"]]["paths"]
    assert trace["cues"]["session_tokens"]
    assert engine.retrieve_candidates("what about that?") == []
    engine.close()



def test_archive_opt_in(tmp_path):
    """Phase 4.4 — the raw archive is an explicit recall layer."""
    engine = _engine(tmp_path)
    at = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    _event(engine, "The zephyr fixture is the original evidence.", event_id="archive-1", at=at)
    memory = _memory(engine, "The arm has a fixture.", "archive-1", at=at)
    assert engine.retrieve_candidates("zephyr") == []
    hits = engine.retrieve_candidates(
        "zephyr", filters={"include_archive": True}, trace={},
    )
    assert any(item["memory_id"] == memory["memory_id"] and "archive" in item["paths"] for item in hits)
    engine.close()



def test_weight_ablation(tmp_path):
    """Phase 4.4 — a disabled weight changes exactly its own contribution."""
    engine = _engine(tmp_path)
    at = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    _event(engine, "Shoes at the store.", event_id="weight-1", at=at)
    _event(engine, "Little feet grow quickly.", event_id="weight-2", at=at)
    store = _memory(engine, "I saw new shoes at the store.", "weight-1", at=at, confidence=0.9)
    growth = _memory(engine, "Little feet grow quickly.", "weight-2", at=at, confidence=0.8)
    engine.add_association(store["memory_id"], growth["memory_id"], relation_type="semantic", weight=0.9)

    base = next(
        item for item in engine.retrieve_candidates("shoes", filters={"association_hops": 1})
        if item["memory_id"] == growth["memory_id"]
    )
    ablated = next(
        item for item in engine.retrieve_candidates(
            "shoes", filters={"association_hops": 1, "weights": {"association": 0}},
        )
        if item["memory_id"] == growth["memory_id"]
    )
    assert base["signals"]["association"] > 0
    assert base["final_score"] > ablated["final_score"]
    assert ablated["signals"]["association"] == base["signals"]["association"]
    engine.close()



def test_graph_cache_rebuild(tmp_path):
    """Phase 4.4.3 — the graph is derived, cached and rebuilt on changes."""
    engine = _engine(tmp_path)
    at = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    _event(engine, "alpha node", event_id="graph-1", at=at)
    _event(engine, "beta node", event_id="graph-2", at=at)
    alpha = _memory(engine, "alpha node", "graph-1", at=at)
    beta = _memory(engine, "beta node", "graph-2", at=at)

    first: dict = {}
    engine.retrieve_candidates("alpha", trace=first)
    assert first["graph"]["nodes"] == 0 and first["graph"]["edges"] == 0

    engine.add_association(alpha["memory_id"], beta["memory_id"], relation_type="semantic", weight=0.8)
    second: dict = {}
    hits = engine.retrieve_candidates("alpha", trace=second)
    assert second["graph"]["rebuilt"] is True
    assert second["graph"]["edges"] == 1
    assert any(item["memory_id"] == beta["memory_id"] for item in hits)

    third: dict = {}
    engine.retrieve_candidates("alpha", trace=third)
    assert third["graph"]["rebuilt"] is False
    assert third["graph"]["edges"] == 1
    engine.close()



def test_working_memory_and_prompt_band(tmp_path):
    """Phase 4.5 — frame, labelled band, quotas and injection audit."""
    engine = _engine(tmp_path)
    at = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    _event(engine, "The wrist camera is heavy.", event_id="band-1", at=at)
    memory = _memory(engine, "The wrist camera is heavy.", "band-1", at=at, confidence=0.9)
    engine.set_context(memory["memory_id"], goals=["mount the wrist camera"], tasks=["measure payload"])
    engine.add_intention(
        "measure the wrist camera payload", memory_id=memory["memory_id"],
        status="pending", triggers=["next run"],
    )
    episode = engine.start_episode(
        "Wrist camera mount", goal="fit the camera", session_id="m4", at=at,
    )

    frame = engine.get_working_frame("m4", query="wrist camera")
    assert frame.session_id == "m4"
    assert "wrist camera" in frame.goal.lower() or frame.tasks
    assert frame.recent
    assert any("payload" in item.lower() for item in frame.intentions)

    recalled = engine.recall("wrist camera", session_id="m4", budget_tokens=1600, turn=1)
    assert recalled.status is Status.OK
    assert recalled.injection_id
    assert recalled.tokens_estimated <= 1600
    assert "<shiko-working-memory>" in recalled.context
    assert "<shiko-episodes>" in recalled.context
    assert "<shiko-recalled>" in recalled.context
    assert "The wrist camera is heavy." in recalled.context
    assert "unverified" not in recalled.context.lower()
    assert episode["episode_id"] in recalled.context

    log = engine.injection_log(session_id="m4")
    assert log and log[0]["turn"] == 1
    assert log[0]["sections"]["working"] is True
    assert memory["memory_id"] in log[0]["memory_ids"]
    assert log[0]["token_count"] == recalled.tokens_estimated

    first = engine.get_working_frame("m4", ttl_seconds=0.01)
    time.sleep(0.03)
    second = engine.get_working_frame("m4", ttl_seconds=0.01)
    assert second is not first

    engine.clear_working_frame("m4")
    assert "m4" not in engine._working_frames
    engine.close()
