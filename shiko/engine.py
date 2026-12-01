"""The engine: one owner, one data root, one canonical store.

``Engine.open`` provisions or adopts a deployment root, verifies ownership and
migrates the store. Milestone 1 defined the public contract (open, capture,
recall, outcome feedback, maintenance, close). Milestone 2 makes capture atomic
with its follow-up work, materialises the JSONL archive with a recoverable
checkpoint, and adds canonical memories, revisions, provenance and artifacts.

Operations that arrive in later milestones still answer ``UNSUPPORTED`` with a
diagnostic rather than pretending to be empty.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ._version import __version__
from .archive import Archive
from .band import assemble_band
from .diagnostics import Diagnostics
from .envelope import (
    Actor,
    ActorKind,
    SourceEnvelope,
    Subject,
    Visibility,
    build_envelope,
)
from .embeddings import (
    EmbeddingProvider,
    FastEmbedProvider,
    HashEmbedding,
    cosine,
    pack_vector,
    unpack_vector,
    vector_checksum,
)
from .errors import EngineClosedError, ShikoError, StorageError
from .episodes import (
    EpisodeError,
    add_step as add_episode_step_record,
    close_episode as close_episode_record,
    episode_for_session as episode_for_session_record,
    get_episode as get_episode_record,
    link_memory as link_episode_memory_record,
    list_episodes,
    record_outcome as record_episode_outcome_record,
    start_episode as start_episode_record,
)
from .extraction import (
    Candidate,
    ExtractionError,
    ExtractionResult,
    GenerativeExtractor,
    Rejection,
    StructuredExtractor,
    ground_candidate_time,
    locate_quote,
    negation_gaps,
    validate_candidate,
)
from .graph import AssociationGraph
from .working import WorkingFrame, build_working_frame
from .ingestion import ExtractionStage
from .knowledge import KnowledgeBase
from .owner import OwnerManifest, ensure_manifest, slugify_owner
from .pipeline import IngestionPipeline
from .policy import (
    MEMORY_TYPES,
    TransitionDecision,
    classify_provenance,
    decide_correction,
    decide_corroboration,
    decide_disagreement,
    decide_state_change,
    content_fingerprint,
    similarity,
)
from .queue import complete_by_kind, failed_jobs, is_pending, pending_count
from .support import (
    GRADE_RANK,
    grade_association as grade_association_support,
    support_factor,
    support_rank,
)
from .dynamics import bounded_reinforcement, hebbian_delta
from .records import (
    Affect,
    ClassificationInput,
    EvidenceInput,
    MemoryDraft,
    RecordError,
    artifacts_for_event,
    attach_artifact,
    create_memory,
    derive_memory,
    effective_activation_for,
    effective_dynamics_for,
    entities_for_memory,
    evidence_roots,
    get_dynamics,
    get_memory,
    link_alias,
    list_memories,
    memory_event_rollups,
    memory_events,
    note_evidence_root,
    prune_memory_events,
    record_memory_event,
    register_entity,
    resolve_entity,
    revise_memory,
    set_dynamics,
)
from .schema_map import PROPERTY_GROUPS, schema_map
from .temporal import resolve_relative_time
from .anomalies import (
    ANOMALY_POLICY,
    TRIAGE_POLICY,
    AnomalyDraft,
    TriageDecision,
    decide_triage,
    get_anomaly as get_anomaly_record,
    get_question as get_question_record,
    link_question,
    list_anomalies,
    list_questions,
    promote_question,
    record_anomaly as record_anomaly_record,
    set_anomaly_status,
    set_question_status,
)
from .consolidation import (
    CONSOLIDATION_POLICY,
    candidates as consolidation_candidates_record,
    decay_record,
    get_candidate as get_consolidation_candidate,
    get_record as get_consolidation_record,
    invalidate_record,
    records as consolidation_records_record,
    records_for_parent,
    replay_record,
    retire_record,
    save_record as save_consolidation_record,
    signature_of,
    upsert_candidate,
    expire_candidates,
)
from .metamemory import (
    CURIOSITY_POLICY,
    ranking as curiosity_ranking,
    refresh as refresh_curiosity_record,
    snapshot as metamemory_snapshot,
)
from .profiles import (
    attribute_evidence,
    detect_gaps as detect_profile_gaps_record,
    gap_signals,
    list_gaps,
    rebuild_profile as rebuild_profile_record,
    self_profile,
    set_self_entity as set_self_entity_record,
)
from .decisions import (
    DecisionAnswer,
    DecisionQuestion,
    DecisionRouter,
    DecisionService,
    DeterministicBackend,
    GenerativeDecisionBackend,
    JevDecisionBackend,
    RoutePolicy,
    UnavailableBackend,
    decide_retention,
    decide_revision,
    decision_digest,
    load_decision_config,
)
from .backends import backend_from_env
from .properties import (
    add_association as add_association_record,
    add_intention as add_intention_record,
    add_sensory as add_sensory_record,
    associations_for as associations_for_record,
    access_events as access_events_record,
    effective_association as effective_association_record,
    get_access as get_access_record,
    get_association as get_association_record,
    get_context as get_context_record,
    get_prediction as get_prediction_record,
    get_profile as get_profile_record,
    intentions as intentions_record,
    link_profile_memory as link_profile_memory_record,
    record_access as record_access_record,
    record_association_access as record_association_access_record,
    register_profile as register_profile_record,
    set_context as set_context_record,
    set_prediction as set_prediction_record,
    touch_association as touch_association_record,
    update_association as update_association_record,
    update_intention as update_intention_record,
)
from .results import (
    CaptureResult,
    CloseResult,
    DecisionApplication,
    DecisionResult,
    Diagnostic,
    MaintenanceResult,
    OpenResult,
    OutcomeResult,
    RecallResult,
    Severity,
    Status,
)
from .storage import DB_NAME, SCHEMA_VERSION, Store, new_id
from .worker import Worker

DEFAULT_OWNER = "hermes"
DEFAULT_POLICY = "m2.policy.1"
DEFAULT_JOB_KINDS = ("archive.event", "index.event")


@dataclass
class EngineConfig:
    """Optional overrides; every value has a host-derived default."""

    root: str | Path | None = None
    owner_id: str | None = None
    display_name: str = ""
    visibility: Visibility = Visibility.PRIVATE
    log_diagnostics: bool = True
    auto_archive: bool = True
    archive_dir: str | Path | None = None
    pipeline_debounce_ms: int = 200
    pipeline_max_delay_ms: int = 1500
    pipeline_coalesce_at: int = 50
    pipeline_batch_size: int = 20
    embedder: str | None = None
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    kb_path: str | Path | None = None
    decision_routes: Mapping[str, Any] | None = None
    decision_default_backend: str = ""
    decision_default_fallback: str = ""
    decision_timeout: float = 0.0
    jev_url: str | None = None
    rerank_backend: str = ""
    rerank_candidates: int = 8
    rerank_weight: float = 0.15
    rerank_timeout: float = 8.0
    rerank_min_confidence: float = 0.0
    rerank_policy_version: str = "m6.rerank.1"


def default_root() -> Path:
    """Where a deployment lives when the caller names nothing."""
    explicit = os.environ.get("SHIKO_HOME", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    hermes_home = os.environ.get("HERMES_HOME", "").strip()
    if hermes_home:
        return Path(hermes_home).expanduser() / "shiko"
    return Path.home() / ".hermes" / "shiko"


def resolve_root(root: str | Path | None = None, config: EngineConfig | None = None) -> Path:
    candidate = root if root is not None else (config.root if config else None)
    if candidate is None:
        return default_root().resolve()
    return Path(candidate).expanduser().resolve()


def resolve_owner_id(
    owner_id: str | None = None, config: EngineConfig | None = None, *, root: Path | None = None,
) -> str:
    candidate = owner_id if owner_id is not None else (config.owner_id if config else None)
    if not candidate:
        candidate = os.environ.get("SHIKO_OWNER", "").strip()
    if not candidate and root is not None:
        candidate = ""
    return slugify_owner(candidate or DEFAULT_OWNER)


class Engine:
    """A deployment's memory engine. Construct through :func:`shiko.open_engine`."""

    def __init__(
        self,
        *,
        root: Path,
        manifest: OwnerManifest,
        store: Store,
        diagnostics: Diagnostics,
        created: bool,
        config: EngineConfig,
    ) -> None:
        self._root = root
        self._manifest = manifest
        self._store = store
        self._diagnostics = diagnostics
        self._created = created
        self._config = config
        self._closed = False
        self._archive = Archive(store, config.archive_dir or root)
        self._extractor: object = StructuredExtractor()
        self._embedder: EmbeddingProvider | None = None
        self._embedder_error: str | None = None
        choice = (config.embedder or os.environ.get("SHIKO_EMBEDDER") or "hash").strip().lower()
        try:
            if choice in {"none", "off", "disabled"}:
                self._embedder = None
            elif choice == "fastembed":
                self._embedder = FastEmbedProvider(model_name=config.embed_model)
            elif choice == "auto":
                try:
                    self._embedder = FastEmbedProvider(model_name=config.embed_model)
                except Exception as exc:
                    self._embedder = HashEmbedding()
                    self._embedder_error = str(exc)
            else:
                self._embedder = HashEmbedding()
        except Exception as exc:  # an unavailable encoder is a degraded path
            self._embedder = None
            self._embedder_error = str(exc)
        self._graph_cache: AssociationGraph | None = None
        self._graph_signature: tuple[int, str] | None = None
        self._working_frames: dict[str, WorkingFrame] = {}
        self._session_dynamics: dict[tuple[str, str], dict[str, Any]] = {}
        self._stage = ExtractionStage(self)
        self._decisions = self._build_decision_service()
        self._pipeline = IngestionPipeline(
            store,
            debounce_ms=config.pipeline_debounce_ms,
            max_delay_ms=config.pipeline_max_delay_ms,
            coalesce_at=config.pipeline_coalesce_at,
            batch_size=config.pipeline_batch_size,
            processor=self._stage.process,
        )

    # -- construction -------------------------------------------------------

    @classmethod
    def open(
        cls,
        root: str | Path | None = None,
        owner_id: str | None = None,
        *,
        display_name: str = "",
        config: EngineConfig | None = None,
    ) -> "Engine":
        config = config or EngineConfig()
        resolved_root = resolve_root(root, config)
        resolved_owner = resolve_owner_id(owner_id, config, root=resolved_root)
        try:
            resolved_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as exc:
            raise StorageError(
                f"cannot create data root: {exc}", detail={"root": str(resolved_root)}
            ) from exc

        manifest, created = ensure_manifest(
            resolved_root, resolved_owner, display_name=display_name or config.display_name
        )
        store = Store(resolved_root / DB_NAME, resolved_owner)
        schema_version = store.open()
        log_path = resolved_root / "logs" / "shiko.jsonl" if config.log_diagnostics else None
        diagnostics = Diagnostics(log_path, owner_id=resolved_owner)
        engine = cls(
            root=resolved_root,
            manifest=manifest,
            store=store,
            diagnostics=diagnostics,
            created=created,
            config=config,
        )
        engine._diagnostics.emit(
            Diagnostic(
                "engine.opened",
                "deployment root opened",
                Severity.INFO,
                {
                    "root": str(resolved_root),
                    "owner_id": resolved_owner,
                    "created": created,
                    "schema_version": schema_version,
                    "engine_version": __version__,
                },
            )
        )
        # Any session with unprocessed events gets its coalesced job back after a
        # crash, a paused pipeline or a reopened deployment.
        engine._pipeline.ensure_all()
        return engine

    # -- identity -----------------------------------------------------------

    @property
    def root(self) -> Path:
        return self._root

    @property
    def owner_id(self) -> str:
        return self._manifest.owner_id

    @property
    def manifest(self) -> OwnerManifest:
        return self._manifest

    @property
    def schema_version(self) -> int:
        return self._store.schema_version

    @property
    def diagnostics(self) -> Diagnostics:
        return self._diagnostics

    @property
    def archive(self) -> Archive:
        return self._archive

    @property
    def pipeline(self) -> IngestionPipeline:
        return self._pipeline

    @property
    def extractor(self) -> object:
        return self._extractor

    def set_extractor(self, extractor: object) -> None:
        """Choose the extractor the pipeline and direct calls use."""
        if not hasattr(extractor, "extract"):
            raise TypeError("extractor must expose extract(event)")
        self._extractor = extractor
        stage = getattr(self, "_stage", None)
        if stage is not None:
            stage.primary = extractor
            if getattr(extractor, "name", "") == "structured":
                stage.fallback = None
            elif stage.fallback is None:
                from .extraction import StructuredExtractor

                stage.fallback = StructuredExtractor()

    def set_extraction_budget(
        self, *, max_calls: int | None = None, max_seconds: float | None = None,
    ) -> None:
        self._ensure_open()
        if max_calls is not None:
            self._stage.max_calls = max(1, int(max_calls))
        if max_seconds is not None:
            self._stage.max_seconds = max(0.1, float(max_seconds))

    def backfill_extraction(
        self, *, extractor: object | None = None, limit: int = 100,
    ) -> dict[str, Any]:
        """Run an extractor version over events that have no succeeded run."""
        self._ensure_open()
        active = extractor or self._extractor
        name = str(getattr(active, "name", "structured"))
        version = str(getattr(active, "version", "1"))
        total_row = self._store.read_one("SELECT COUNT(*) FROM source_events")
        total = int(total_row[0]) if total_row else 0
        rows = self._store.read(
            """
            SELECT e.event_id FROM source_events e
            WHERE NOT EXISTS (
                SELECT 1 FROM extraction_runs r
                WHERE r.event_id = e.event_id AND r.extractor = ?
                  AND r.extractor_version = ? AND r.status = 'succeeded'
            )
            ORDER BY e.capture_seq LIMIT ?
            """,
            (name, version, int(limit)),
        )
        processed = accepted = rejected = failed = 0
        for (event_id,) in rows:
            result = self.extract_event(str(event_id), extractor=active)
            if result.status == "failed":
                failed += 1
                continue
            processed += 1
            accepted += len(result.accepted)
            rejected += len(result.rejected)
        return {
            "extractor": name, "version": version, "processed": processed,
            "failed": failed, "accepted": accepted, "rejected": rejected,
            "skipped": max(0, total - len(rows)),
        }

    @property
    def store(self) -> Store:
        return self._store

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def event_count(self) -> int:
        self._ensure_open()
        return self._store.count_events()

    def open_result(self) -> OpenResult:
        return OpenResult.success(
            root=str(self._root),
            owner_id=self.owner_id,
            schema_version=self.schema_version,
            created=self._created,
        )

    def get_event(self, event_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return self._store.get_event(event_id)

    def events(self, *, session_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        self._ensure_open()
        return self._store.list_events(session_id=session_id, limit=limit)

    # -- capture ------------------------------------------------------------

    def capture(self, envelope: SourceEnvelope) -> CaptureResult:
        """Accept one observation: event + follow-up work commit together.

        The archive append is attempted immediately so a caller learns whether
        the derived copy is current. A failure there leaves the canonical write
        committed, the work queued, and the result visibly ``DEGRADED``.
        """
        self._ensure_open()
        if not isinstance(envelope, SourceEnvelope):
            raise TypeError("capture() expects a SourceEnvelope")
        try:
            result = self._store.capture(
                envelope, job_kinds=DEFAULT_JOB_KINDS, on_insert=self._pipeline.note_capture,
            )
        except StorageError as exc:
            diagnostic = Diagnostic(
                "event.write_failed", str(exc), Severity.ERROR, {"event_id": envelope.event_id}
            )
            self._diagnostics.emit(diagnostic)
            return CaptureResult.failure(envelope.event_id, (diagnostic,))
        self._diagnostics.extend(result.diagnostics)
        if not result.ok or result.duplicate or not self._config.auto_archive:
            return result

        try:
            self._archive.sync_event(envelope.event_id)
        except Exception as exc:  # an unavailable archive must not lose the event
            diagnostic = Diagnostic(
                "archive.write_failed",
                f"event is committed but the JSONL archive was not written: {exc}",
                Severity.ERROR,
                {"event_id": envelope.event_id, "capture_seq": result.capture_seq},
            )
            self._diagnostics.emit(diagnostic)
            return CaptureResult.with_archive_failure(
                envelope.event_id, capture_seq=result.capture_seq, diagnostics=(diagnostic,)
            )
        complete_by_kind(self._store, "archive.event", envelope.event_id)
        return replace(result, archived=True)

    def capture_text(
        self,
        content: str,
        *,
        actor: Actor | None = None,
        session_id: str,
        source_kind: str,
        event_id: str | None = None,
        source_id: str = "",
        source_detail: dict[str, Any] | None = None,
        visibility: Visibility | None = None,
        delegation_parent: str | None = None,
        subjects: tuple[Subject, ...] = (),
        metadata: dict[str, Any] | None = None,
        content_type: str = "text/plain",
    ) -> CaptureResult:
        """Convenience for hosts and harnesses: build an envelope, then capture it."""
        envelope = build_envelope(
            content,
            event_id=event_id or f"shiko:{uuid.uuid4().hex}",
            actor=actor or Actor(id=self.owner_id, kind=ActorKind.OWNER),
            session_id=session_id,
            source_kind=source_kind,
            source_id=source_id,
            source_detail=source_detail,
            visibility=visibility or self._config.visibility,
            delegation_parent=delegation_parent,
            subjects=subjects,
            metadata=metadata,
            content_type=content_type,
        )
        return self.capture(envelope)

    # -- canonical memories -------------------------------------------------

    def create_memory(self, draft: MemoryDraft, *, policy_version: str = DEFAULT_POLICY) -> dict[str, Any]:
        """Record an interpretation with its evidence, classifications and affect."""
        self._ensure_open()
        memory = create_memory(self._store, draft, policy_version=policy_version)
        self._index_memory_safe(memory["memory_id"])
        return memory

    def revise_memory(
        self, memory_id: str, content: str, *, policy_version: str = DEFAULT_POLICY,
        source_event_id: str | None = None, event_time: datetime | None = None,
        valid_from: datetime | None = None, valid_to: datetime | None = None,
        at: datetime | None = None, supersedes_revision: int | None = None,
        superseded_by: str | None = None,
    ) -> dict[str, Any]:
        """Append a revision; earlier revisions and their sources stay readable."""
        self._ensure_open()
        revision = revise_memory(
            self._store, memory_id, content, policy_version=policy_version,
            source_event_id=source_event_id, event_time=event_time,
            valid_from=valid_from, valid_to=valid_to, at=at,
            supersedes_revision=supersedes_revision, superseded_by=superseded_by,
        )
        memory = get_memory(self._store, memory_id) or {}
        memory["appended_revision"] = revision
        self._index_memory_safe(memory_id)
        self.invalidate_dependents(memory_id, reason="parent revised")
        return memory

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_memory(self._store, memory_id)

    def memories(self, *, limit: int = 100) -> list[dict[str, Any]]:
        self._ensure_open()
        return list_memories(self._store, limit=limit)

    def memory_evidence_roots(self, memory_id: str) -> list[str]:
        self._ensure_open()
        memory = self.get_memory(memory_id)
        if memory is None:
            return []
        return sorted({str(item["independence_root"]) for item in memory.get("evidence", []) if item.get("independence_root")})

    def memory_independence_count(self, memory_id: str) -> int:
        """Number of distinct evidence roots; a retelling does not add one."""
        return len(self.memory_evidence_roots(memory_id))

    def attach_evidence(
        self, memory_id: str, event_id: str, *, role: str = "supports",
        independence_root: str | None = None,
    ) -> dict[str, Any]:
        """Append a source link without inventing a new independent root."""
        self._ensure_open()
        if self.get_memory(memory_id) is None:
            raise RecordError("evidence references an unknown memory", detail={"memory_id": memory_id})
        event = self.get_event(event_id)
        if event is None:
            raise RecordError("evidence references an unknown event", detail={"event_id": event_id})
        if role not in {"supports", "contradicts", "derives", "describes"}:
            raise RecordError("unknown evidence role", detail={"role": role})
        root = independence_root
        if not root:
            try:
                metadata = json.loads(event.get("metadata_json") or "{}")
            except (TypeError, ValueError):
                metadata = {}
            root = str(metadata.get("independence_root") or event_id)
        with self._store.transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO evidence_links "
                "(link_id, memory_id, event_id, role, span_start, span_end, independence_root, created_at) "
                "VALUES (?, ?, ?, ?, NULL, NULL, ?, ?)",
                (new_id("evl"), memory_id, event_id, role, root, _utc_iso()),
            )
        return self.get_memory(memory_id) or {}

    def set_provenance_class(self, event_id: str, provenance_class: str) -> dict[str, Any]:
        self._ensure_open()
        value = str(provenance_class or "").strip().lower()
        if value not in {
            "observed", "stated", "inferred", "imported", "corrected", "unknown",
        }:
            raise RecordError("unknown provenance class", detail={"provenance_class": provenance_class})
        with self._store.transaction() as conn:
            updated = conn.execute(
                "UPDATE source_events SET provenance_class=? WHERE event_id=?",
                (value, event_id),
            ).rowcount
        if not updated:
            raise RecordError("provenance references an unknown event", detail={"event_id": event_id})
        return self.get_event(event_id) or {}

    def set_memory_type(
        self, memory_id: str, memory_type: str, *, confidence: float | None = None,
        method: str = "policy", model_id: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        value = str(memory_type or "").strip().lower()
        if value not in MEMORY_TYPES:
            raise RecordError("unknown memory type", detail={"memory_type": memory_type})
        if self.get_memory(memory_id) is None:
            raise RecordError("memory type references an unknown memory", detail={"memory_id": memory_id})
        with self._store.transaction() as conn:
            conn.execute(
                "DELETE FROM classifications WHERE memory_id=? AND axis='memory_type'",
                (memory_id,),
            )
            conn.execute(
                "INSERT INTO classifications "
                "(classification_id, memory_id, axis, value, confidence, method, model_id, created_at) "
                "VALUES (?, ?, 'memory_type', ?, ?, ?, ?, ?)",
                (new_id("cls"), memory_id, value, confidence, method, model_id, _utc_iso()),
            )
        return {"memory_id": memory_id, "memory_type": value, "confidence": confidence}

    def correct_memory(
        self, memory_id: str, content: str, *, event_id: str | None = None,
        actor: Actor | None = None, session_id: str = "", at: datetime | None = None,
        policy_version: str = "m5.correction.1", memory_type: str | None = None,
    ) -> dict[str, Any]:
        """Apply a direct correction, even with no independent second source."""
        self._ensure_open()
        current = self.get_memory(memory_id)
        if current is None:
            raise RecordError("correction references an unknown memory", detail={"memory_id": memory_id})
        source_id = str(event_id or "")
        if not source_id:
            captured = self.capture_text(
                content, actor=actor or Actor(self.owner_id, ActorKind.OWNER),
                session_id=session_id or "correction", source_kind="user.correction",
                metadata={"provenance_class": "corrected"},
            )
            if not captured.ok:
                raise RecordError("correction source event was not captured", detail={"memory_id": memory_id})
            source_id = captured.event_id
        event = self.get_event(source_id)
        if event is None:
            raise RecordError("correction references an unknown event", detail={"event_id": source_id})
        roots = self.memory_independence_count(memory_id)
        decision = decide_correction(
            provenance_class=str(event.get("provenance_class") or "unknown"),
            actor_kind=str(event.get("actor_kind") or ""),
            independent_roots=roots,
        )
        if decision.action != "revise":
            raise RecordError(
                "correction needs direct testimony or independent corroboration",
                detail={"memory_id": memory_id, "decision": decision.to_dict()},
            )
        moment = at or datetime.now(timezone.utc)
        self.revise_memory(
            memory_id, content, policy_version=policy_version,
            source_event_id=source_id, event_time=moment, valid_from=moment, at=moment,
            supersedes_revision=int(current["current_revision"]), superseded_by=memory_id,
        )
        if memory_type:
            self.set_memory_type(memory_id, memory_type)
        updated = self.get_memory(memory_id) or {}
        updated["policy_decision"] = decision.to_dict()
        self.revision_impact(memory_id, reason="correction")
        return updated

    def supersede_memory(
        self, memory_id: str, by_memory_id: str, *, at: datetime | None = None,
        policy_version: str = "m5.supersede.1", reason: str = "",
    ) -> dict[str, Any]:
        """Make a dated replacement explicit while retaining the old record by ID."""
        self._ensure_open()
        old = self.get_memory(memory_id)
        new = self.get_memory(by_memory_id)
        if old is None or new is None:
            raise RecordError("supersession references an unknown memory", detail={
                "memory_id": memory_id, "by_memory_id": by_memory_id,
            })
        if memory_id == by_memory_id:
            raise RecordError("a memory cannot supersede itself", detail={"memory_id": memory_id})
        decision = decide_state_change(
            incoming_at=str(new.get("learned_at") or ""), current_at=str(old.get("learned_at") or ""),
            explicit=True,
        )
        if decision.action != "supersede":
            raise RecordError("policy did not accept the state change", detail={"decision": decision.to_dict()})
        moment = _utc_iso_at(at or datetime.now(timezone.utc))
        with self._store.transaction() as conn:
            old_revision = int(old["current_revision"])
            conn.execute(
                "UPDATE canonical_memories SET status='superseded' WHERE memory_id=?",
                (memory_id,),
            )
            conn.execute(
                "UPDATE memory_revisions SET status='superseded', superseded_by=?, "
                "valid_to=COALESCE(valid_to, ?) WHERE memory_id=? AND revision=?",
                (by_memory_id, moment, memory_id, old_revision),
            )
            conn.execute(
                "UPDATE memory_temporal SET valid_to=COALESCE(valid_to, ?), updated_at=? WHERE memory_id=?",
                (moment, moment, memory_id),
            )
        self.record_memory_event(
            memory_id, "superseded", at=at, policy_version=policy_version,
            detail={"by_memory_id": by_memory_id, "reason": reason, **decision.to_dict()},
        )
        self.record_memory_event(
            by_memory_id, "promoted", at=at, policy_version=policy_version,
            detail={"supersedes_memory_id": memory_id, "reason": reason},
        )
        self.revision_impact(memory_id, reason="supersede")
        self.invalidate_dependents(memory_id, reason="parent superseded")
        return {"old": self.get_memory(memory_id), "new": self.get_memory(by_memory_id),
                "policy_decision": decision.to_dict()}

    def mark_conflict(
        self, memory_id: str, other_memory_id: str, *, at: datetime | None = None,
        policy_version: str = "m5.conflict.1", reason: str = "",
    ) -> dict[str, Any]:
        """Keep both alternatives active but make the disagreement visible."""
        self._ensure_open()
        if self.get_memory(memory_id) is None or self.get_memory(other_memory_id) is None:
            raise RecordError("conflict references an unknown memory", detail={
                "memory_id": memory_id, "other_memory_id": other_memory_id,
            })
        decision = decide_disagreement(independent_roots=2)
        with self._store.transaction() as conn:
            for current in (memory_id, other_memory_id):
                conn.execute("UPDATE canonical_memories SET verification_status='disputed' WHERE memory_id=?", (current,))
                conn.execute(
                    "INSERT OR IGNORE INTO classifications "
                    "(classification_id, memory_id, axis, value, confidence, method, model_id, created_at) "
                    "VALUES (?, ?, 'conflict', ?, NULL, 'policy', NULL, ?)",
                    (new_id("cls"), current, other_memory_id if current == memory_id else memory_id, _utc_iso()),
                )
        for current in (memory_id, other_memory_id):
            self.record_memory_event(
                current, "disputed", at=at, policy_version=policy_version,
                detail={"with": other_memory_id if current == memory_id else memory_id,
                        "reason": reason, **decision.to_dict()},
            )
        anomaly = self.record_anomaly(
            "contradiction",
            f"memory {memory_id} conflicts with {other_memory_id}",
            trigger_type="memory", trigger_ref=memory_id,
            detail={"other_memory_id": other_memory_id, "reason": reason},
            severity=0.7, novelty=0.6,
            premise=(memory_id, other_memory_id),
        )
        triage = self._triage_anomaly(anomaly)
        anomaly = self.get_anomaly(str(anomaly["anomaly_id"])) or anomaly
        return {
            "memory_id": memory_id, "other_memory_id": other_memory_id,
            "policy_decision": decision.to_dict(),
            "anomaly": anomaly, "triage": triage,
        }

    def conflict_candidates(self, memory_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Advisory near-duplicate/conflict candidates; never an automatic merge."""
        self._ensure_open()
        memory = self.get_memory(memory_id)
        if memory is None:
            return []
        content = str((memory.get("revisions") or [{}])[-1].get("content") or "")
        fingerprint = content_fingerprint(content)
        found: list[dict[str, Any]] = []
        for other in self.memories(limit=max(limit * 5, 50)):
            if other["memory_id"] == memory_id:
                continue
            other_content = str((other.get("revisions") or [{}])[-1].get("content") or "")
            signals = similarity(content, other_content)
            other_fp = content_fingerprint(other_content)
            if other_fp == fingerprint:
                kind = "exact_retelling"
            elif signals["containment"] >= 0.60 or signals["jaccard"] >= 0.40:
                kind = "conflict_candidate"
            else:
                continue
            found.append({
                "memory_id": other["memory_id"], "kind": kind,
                "fingerprint": other_fp, "similarity": signals,
                "content": other_content, "status": other.get("status"),
            })
        found.sort(key=lambda item: (-item["similarity"]["containment"], item["memory_id"]))
        return found[: max(1, int(limit))]

    def revision_at(self, memory_id: str, at: datetime) -> dict[str, Any] | None:
        """Return the revision whose validity interval contains ``at``."""
        self._ensure_open()
        moment = _utc_iso_at(at)
        memory = self.get_memory(memory_id)
        if memory is None:
            return None
        for revision in reversed(memory.get("revisions", [])):
            start = revision.get("valid_from") or revision.get("event_time") or revision.get("learned_at")
            end = revision.get("valid_to")
            if start and str(start) <= moment and (not end or str(end) > moment):
                return revision
        return None

    def revision_known_at(self, memory_id: str, at: datetime) -> dict[str, Any] | None:
        """Return what the engine believed at a wall-clock moment, by learned time."""
        self._ensure_open()
        moment = _utc_iso_at(at)
        memory = self.get_memory(memory_id)
        if memory is None:
            return None
        known = [
            revision for revision in memory.get("revisions", [])
            if revision.get("learned_at") and str(revision["learned_at"]) <= moment
        ]
        return known[-1] if known else None

    def revision_impact(self, memory_id: str, *, reason: str = "") -> dict[str, Any]:
        """Mark affected profiles and report downstream derived records."""
        self._ensure_open()
        profiles = [row[0] for row in self._store.read(
            "SELECT DISTINCT profile_id FROM profile_memberships WHERE memory_id=?", (memory_id,)
        )]
        derived = [row[0] for row in self._store.read(
            "SELECT DISTINCT memory_id FROM memory_derivations WHERE parent_memory_id=?", (memory_id,)
        )]
        if profiles:
            with self._store.transaction() as conn:
                conn.executemany(
                    "UPDATE profiles SET updated_at=? WHERE profile_id=?",
                    [(_utc_iso(), profile_id) for profile_id in profiles],
                )
        result = {"memory_id": memory_id, "profiles": profiles, "derived_memory_ids": derived, "reason": reason}
        self._diagnostics.emit(Diagnostic(
            "memory.revision_impact", "downstream records flagged after a revision",
            Severity.INFO, result,
        ))
        return result

    # -- extraction ---------------------------------------------------------

    def extract_event(
        self, event_id: str, *, extractor: object | None = None,
    ) -> ExtractionResult:
        """Run one extractor over one source event and write validated candidates.

        A failed extraction never removes or mutates the source event. A replay
        of a succeeded (event, extractor, version) returns the existing memories
        without calling the backend again.
        """
        self._ensure_open()
        event = self._store.get_event(event_id)
        if event is None:
            raise RecordError("extraction references an unknown event", detail={"event_id": event_id})
        active = extractor or self._extractor
        name = str(getattr(active, "name", "structured"))
        version = str(getattr(active, "version", "1"))

        previous = self._store.read_one(
            "SELECT run_id FROM extraction_runs WHERE event_id=? AND extractor=? AND extractor_version=? "
            "AND status='succeeded' ORDER BY started_at LIMIT 1",
            (event_id, name, version),
        )
        if previous is not None:
            memory_ids = tuple(
                row[0]
                for row in self._store.read(
                    "SELECT memory_id FROM extraction_candidates WHERE run_id=? "
                    "AND status='accepted' AND memory_id IS NOT NULL ORDER BY created_at",
                    (previous[0],),
                )
            )
            return ExtractionResult(
                run_id=str(previous[0]), event_id=event_id, extractor=name,
                extractor_version=version, status="replayed", accepted=memory_ids,
            )

        run_id = new_id("run")
        started = _utc_iso()
        with self._store.transaction() as conn:
            conn.execute(
                """
                INSERT INTO extraction_runs
                    (run_id, event_id, extractor, extractor_version, status, calls, started_at, detail_json)
                VALUES (?, ?, ?, ?, 'running', 0, ?, '{}')
                """,
                (run_id, event_id, name, version, started),
            )
        try:
            outcome = active.extract(event)  # type: ignore[attr-defined]
        except Exception as exc:
            diagnostic = Diagnostic(
                "extraction.failed", f"extractor failed: {exc}", Severity.ERROR,
                {"event_id": event_id, "extractor": name, "extractor_version": version},
            )
            self._diagnostics.emit(diagnostic)
            with self._store.transaction() as conn:
                conn.execute(
                    """
                    UPDATE extraction_runs
                    SET status='failed', error=?, model_id=?, calls=?, tokens=?, finished_at=?
                    WHERE run_id=?
                    """,
                    (
                        str(exc)[:2000], _model_id(active), _calls(active), _tokens(active),
                        _utc_iso(), run_id,
                    ),
                )
            return ExtractionResult(
                run_id=run_id, event_id=event_id, extractor=name, extractor_version=version,
                status="failed", diagnostics=(diagnostic,), calls=_calls(active),
            )

        artifacts = artifacts_for_event(self._store, event_id)
        accepted: list[str] = []
        rejected: list[Rejection] = list(outcome.rejected)
        model_id = (outcome.detail or {}).get("model_id") or _model_id(active)
        event_text = str(event.get("content") or "")
        anchor = _parse_iso(str(event["observed_at"]))

        def prepare(items: Any) -> list[Candidate]:
            ready: list[Candidate] = []
            for candidate in items:
                reason = validate_candidate(event, candidate, artifacts=artifacts)
                if reason is not None:
                    rejected.append(Rejection(candidate.content, reason))
                    continue
                if candidate.quote:
                    located = locate_quote(event_text, candidate.quote)
                    if located is not None:
                        candidate = replace(candidate, span=located)
                candidate = ground_candidate_time(candidate, event_text, anchor)
                ready.append(candidate)
            return ready

        prepared = prepare(outcome.candidates)
        gaps_before = negation_gaps(event, prepared)
        repair_calls = 0
        repair_error: str | None = None
        if gaps_before and hasattr(active, "repair"):
            try:
                repaired = active.repair(event, gaps_before)  # type: ignore[attr-defined]
            except Exception as exc:  # repair is best-effort; the gap stays visible
                repair_error = f"{type(exc).__name__}: {exc}"
            else:
                repair_calls = 1
                rejected.extend(repaired.rejected)
                prepared.extend(prepare(repaired.candidates))
                unique: list[Candidate] = []
                keys: set[tuple[str, tuple[int, int] | None]] = set()
                for candidate in prepared:
                    key = (candidate.content_sha256(), candidate.span)
                    if key in keys:
                        continue
                    keys.add(key)
                    unique.append(candidate)
                prepared = unique

        gaps_after = negation_gaps(event, prepared)
        if gaps_after:
            for gap in gaps_after:
                rejected.append(Rejection(gap["quote"], "negation_uncovered", {"cue": gap["cue"]}))
            self._diagnostics.emit(Diagnostic(
                "extraction.negation_uncovered",
                "some denials or doubts were not covered by a negated claim",
                Severity.WARNING,
                {"event_id": event_id, "gaps": [gap["quote"] for gap in gaps_after]},
            ))

        for candidate in prepared:
            duplicate = self._store.read_one(
                "SELECT memory_id FROM extraction_candidates WHERE event_id=? AND extractor_version=? "
                "AND content_sha256=? AND span_start IS ? AND span_end IS ? AND status='accepted'",
                (
                    event_id, version, candidate.content_sha256(),
                    candidate.span[0] if candidate.span else None,
                    candidate.span[1] if candidate.span else None,
                ),
            )
            if duplicate is not None:
                if duplicate[0]:
                    accepted.append(str(duplicate[0]))
                continue

            classifications = [
                ClassificationInput("epistemic", candidate.epistemic, method=f"extractor:{name}", model_id=model_id),
                ClassificationInput("modality", candidate.modality, method=f"extractor:{name}", model_id=model_id),
                ClassificationInput("scope", candidate.scope, method=f"extractor:{name}", model_id=model_id),
                ClassificationInput("extraction", name, method="deterministic", model_id=model_id),
            ]
            if candidate.negated:
                classifications.append(ClassificationInput("polarity", "negated", method=f"extractor:{name}"))
            if candidate.quoted_speaker:
                classifications.append(
                    ClassificationInput("attribution", candidate.quoted_speaker, method=f"extractor:{name}")
                )
            draft = MemoryDraft(
                kind=candidate.kind,
                content=candidate.content,
                evidence=(EvidenceInput(event_id, "supports", candidate.span),),
                classifications=tuple(classifications),
                subject_kind=candidate.subject_kind,
                subject_id=candidate.subject_id,
                event_time=candidate.event_time,
                modality=candidate.modality,
                confidence=candidate.confidence,
                metadata={
                    "extractor": name, "extractor_version": version, "run_id": run_id,
                    "quoted_speaker": candidate.quoted_speaker, "negated": candidate.negated,
                    "confidence": candidate.confidence, "time_basis": candidate.time_basis,
                },
            )
            memory = create_memory(self._store, draft, policy_version=f"extract:{name}.{version}")
            memory_id = str(memory["memory_id"])
            accepted.append(memory_id)
            self._record_candidate(run_id, event_id, name, version, candidate, memory_id, None)
            self._index_memory_safe(memory_id)

        for rejection in rejected:
            self._record_candidate(
                run_id, event_id, name, version,
                Candidate(content=rejection.content or "(empty)", kind="semantic"), None, rejection.reason,
            )

        detail = dict(outcome.detail or {})
        time_basis_counts: dict[str, int] = {}
        for candidate in prepared:
            basis = candidate.time_basis or "unknown"
            time_basis_counts[basis] = time_basis_counts.get(basis, 0) + 1
        detail.update({
            "accepted": len(accepted), "rejected": len(rejected),
            "repair_calls": repair_calls,
            "negation_gaps_before": len(gaps_before),
            "negation_gaps_after": len(gaps_after),
            "time_basis": time_basis_counts,
        })
        if repair_error:
            detail["repair_error"] = repair_error
        with self._store.transaction() as conn:
            conn.execute(
                """
                UPDATE extraction_runs
                SET status='succeeded', prompt_version=?, model_id=?, calls=?, tokens=?,
                    finished_at=?, detail_json=?
                WHERE run_id=?
                """,
                (
                    detail.get("prompt_version"), model_id, _calls(active), _tokens(active),
                    _utc_iso(), json.dumps(detail, sort_keys=True), run_id,
                ),
            )
        if rejected:
            self._diagnostics.emit(Diagnostic(
                "extraction.rejected", "some candidates were rejected", Severity.WARNING,
                {"event_id": event_id, "count": len(rejected), "reasons": [r.reason for r in rejected]},
            ))
        return ExtractionResult(
            run_id=run_id, event_id=event_id, extractor=name, extractor_version=version,
            status="succeeded", accepted=tuple(accepted), rejected=tuple(rejected),
            model_id=model_id, calls=_calls(active),
        )

    def _record_candidate(
        self, run_id: str, event_id: str, extractor: str, version: str,
        candidate: Candidate, memory_id: str | None, reason: str | None,
    ) -> None:
        with self._store.transaction() as conn:
            conn.execute(
                """
                INSERT INTO extraction_candidates
                    (candidate_id, run_id, event_id, memory_id, extractor, extractor_version,
                     content, content_sha256, kind, epistemic, modality, scope, subject_kind,
                     subject_id, span_start, span_end, negated, quoted_speaker, confidence,
                     event_time, time_basis, status, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id("cand"), run_id, event_id, memory_id, extractor, version,
                    candidate.content, candidate.content_sha256(), candidate.kind,
                    candidate.epistemic, candidate.modality, candidate.scope,
                    candidate.subject_kind, candidate.subject_id,
                    candidate.span[0] if candidate.span else None,
                    candidate.span[1] if candidate.span else None,
                    int(candidate.negated), candidate.quoted_speaker, candidate.confidence,
                    candidate.event_time.isoformat() if candidate.event_time else None,
                    candidate.time_basis,
                    "accepted" if memory_id else "rejected", reason, _utc_iso(),
                ),
            )

    def extraction_runs(self, *, event_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_open()
        if event_id is None:
            rows = self._store.read(
                "SELECT run_id, event_id, extractor, extractor_version, status, model_id, calls, "
                "error, started_at, detail_json FROM extraction_runs ORDER BY started_at DESC LIMIT ?",
                (int(limit),),
            )
        else:
            rows = self._store.read(
                "SELECT run_id, event_id, extractor, extractor_version, status, model_id, calls, "
                "error, started_at, detail_json FROM extraction_runs WHERE event_id=? "
                "ORDER BY started_at DESC LIMIT ?",
                (event_id, int(limit)),
            )
        return [
            {
                "run_id": row[0], "event_id": row[1], "extractor": row[2],
                "extractor_version": row[3], "status": row[4], "model_id": row[5],
                "calls": int(row[6]), "error": row[7], "started_at": row[8],
                "detail": json.loads(row[9] or "{}"),
            }
            for row in rows
        ]

    # -- identity and lineage -----------------------------------------------

    def register_entity(
        self, kind: str, name: str, *, entity_id: str | None = None,
        aliases: tuple[str, ...] = (), metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        return register_entity(
            self._store, kind, name, entity_id=entity_id, aliases=aliases, metadata=metadata,
        )

    def resolve_entity(self, name: str) -> dict[str, Any]:
        self._ensure_open()
        return resolve_entity(self._store, name)

    def link_alias(self, alias: str, entity_id: str, *, source_event_id: str | None = None) -> None:
        self._ensure_open()
        link_alias(self._store, alias, entity_id, source_event_id=source_event_id)

    def entities_for_memory(self, memory_id: str) -> list[dict[str, Any]]:
        self._ensure_open()
        return entities_for_memory(self._store, memory_id)

    def note_evidence_root(
        self, origin_event_id: str, *, root_id: str | None = None,
        kind: str = "observation", parent_root_id: str | None = None,
    ) -> str:
        self._ensure_open()
        return note_evidence_root(
            self._store, origin_event_id, root_id=root_id, kind=kind, parent_root_id=parent_root_id,
        )

    def evidence_roots(self, *, limit: int = 200) -> list[dict[str, Any]]:
        self._ensure_open()
        return evidence_roots(self._store, limit=limit)

    def derive_memory(
        self, parent_memory_ids: list[str], *, content: str, kind: str = "reflection",
        method: str = "summary", policy_version: str = DEFAULT_POLICY,
        classifications: tuple[ClassificationInput, ...] = (),
        subject_kind: str | None = None, subject_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a derived memory that inherits its parents' evidence roots."""
        self._ensure_open()
        memory = derive_memory(
            self._store, parent_memory_ids, content=content, kind=kind, method=method,
            policy_version=policy_version, classifications=classifications,
            subject_kind=subject_kind, subject_id=subject_id,
        )
        self._index_memory_safe(memory["memory_id"])
        return memory

    # -- episodes -----------------------------------------------------------

    def start_episode(
        self, title: str, *, goal: str | None = None, participants: tuple[str, ...] = (),
        tags: tuple[str, ...] = (), session_id: str | None = None,
        at: datetime | None = None, metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        return start_episode_record(
            self._store, title, goal=goal, participants=participants, tags=tags,
            session_id=session_id, at=at, metadata=metadata,
        )

    def add_episode_step(self, episode_id: str, role: str, content: str, **kwargs: Any) -> dict[str, Any]:
        self._ensure_open()
        return add_episode_step_record(self._store, episode_id, role, content, **kwargs)

    def record_episode_outcome(
        self, episode_id: str, correlation_id: str, content: str, **kwargs: Any,
    ) -> dict[str, Any]:
        self._ensure_open()
        return record_episode_outcome_record(
            self._store, episode_id, correlation_id, content, **kwargs,
        )

    def link_episode_memory(
        self, episode_id: str, memory_id: str, *, role: str = "supports",
    ) -> None:
        self._ensure_open()
        link_episode_memory_record(self._store, episode_id, memory_id, role=role)

    def close_episode(
        self, episode_id: str, *, status: str = "completed", at: datetime | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        return close_episode_record(self._store, episode_id, status=status, at=at)

    def get_episode(self, episode_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_episode_record(self._store, episode_id)

    def episodes(self, *, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_open()
        return list_episodes(self._store, status=status, limit=limit)

    def episode_for_session(self, session_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return episode_for_session_record(self._store, session_id)

    @property
    def embedder(self) -> EmbeddingProvider | None:
        return self._embedder

    def set_embedder(self, provider: EmbeddingProvider | None) -> None:
        """Swap the encoder; vectors keep their model identity in the store."""
        self._embedder = provider
        self._embedder_error = None if provider is not None else "embedder disabled"

    def index_memory(self, memory_id: str) -> dict[str, Any]:
        """Compute and store the current revision's semantic vector."""
        self._ensure_open()
        provider = self._embedder
        if provider is None:
            raise ShikoError("no embedding provider is configured")
        memory = get_memory(self._store, memory_id)
        if memory is None:
            raise RecordError("index references an unknown memory", detail={"memory_id": memory_id})
        content = memory["revisions"][-1]["content"]
        vector = provider.embed([content])[0]
        blob = pack_vector(vector)
        checksum = vector_checksum(blob)
        with self._store.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memory_vectors
                    (memory_id, kind, model_id, dim, version, vector, checksum, created_at)
                VALUES (?, 'semantic', ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id, kind, model_id, version) DO UPDATE SET
                    dim=excluded.dim, vector=excluded.vector, checksum=excluded.checksum,
                    created_at=excluded.created_at
                """,
                (memory_id, provider.model_id, int(provider.dim), provider.version,
                 blob, checksum, _utc_iso()),
            )
        return {
            "memory_id": memory_id, "dim": provider.dim, "model_id": provider.model_id,
            "version": provider.version, "checksum": checksum,
        }

    def _index_memory_safe(self, memory_id: str) -> None:
        if self._embedder is None:
            return
        try:
            self.index_memory(memory_id)
        except Exception as exc:
            self._diagnostics.emit(Diagnostic(
                "vector.index_failed", f"memory stored without a vector: {exc}", Severity.WARNING,
                {"memory_id": memory_id},
            ))

    def memory_vector(self, memory_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        provider = self._embedder
        if provider is None:
            return None
        row = self._store.read_one(
            "SELECT memory_id, kind, model_id, dim, version, vector, checksum "
            "FROM memory_vectors WHERE memory_id=? AND model_id=? AND version=?",
            (memory_id, provider.model_id, provider.version),
        )
        if row is None:
            return None
        return {
            "memory_id": row[0], "kind": row[1], "model_id": row[2], "dim": int(row[3]),
            "version": row[4], "values": unpack_vector(row[5], int(row[3])), "checksum": row[6],
        }

    def rebuild_vectors(self) -> dict[str, Any]:
        """Recompute the current provider's vectors for every memory."""
        self._ensure_open()
        provider = self._embedder
        if provider is None:
            return {"status": "unavailable", "indexed": 0, "failed": 0}
        rows = self._store.read("SELECT memory_id FROM canonical_memories ORDER BY memory_id")
        with self._store.transaction() as conn:
            conn.execute(
                "DELETE FROM memory_vectors WHERE model_id=? AND version=?",
                (provider.model_id, provider.version),
            )
        indexed = failed = 0
        for (memory_id,) in rows:
            try:
                self.index_memory(memory_id)
                indexed += 1
            except Exception:
                failed += 1
        return {
            "status": "ok" if not failed else "degraded",
            "indexed": indexed, "failed": failed,
            "model_id": provider.model_id, "version": provider.version, "dim": provider.dim,
        }

    def semantic_search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        self._ensure_open()
        provider = self._embedder
        if provider is None or not str(query or "").strip():
            return []
        vector = provider.embed([query])[0]
        rows = self._store.read(
            "SELECT v.memory_id, v.dim, v.vector FROM memory_vectors v "
            "JOIN canonical_memories m ON m.memory_id=v.memory_id "
            "WHERE v.kind='semantic' AND v.model_id=? AND v.version=? "
            "AND m.owner_id=? AND m.status='active'",
            (provider.model_id, provider.version, self.owner_id),
        )
        scored = [
            {"memory_id": row[0], "score": cosine(vector, unpack_vector(row[2], int(row[1])))}
            for row in rows
        ]
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[: max(1, int(limit))]

    def keyword_search(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        self._ensure_open()
        tokens = [token for token in re.findall(r"[a-z0-9_]+", str(query or "").lower()) if token]
        if not tokens:
            return []
        match = " OR ".join(f'"{token}"' for token in tokens)
        try:
            rows = self._store.read(
                "SELECT memory_fts.memory_id, bm25(memory_fts) FROM memory_fts "
                "JOIN canonical_memories m ON m.memory_id=memory_fts.memory_id "
                "WHERE m.owner_id=? AND m.status='active' AND memory_fts MATCH ? "
                "ORDER BY bm25(memory_fts) LIMIT ?",
                (self.owner_id, match, int(limit)),
            )
            return [{"memory_id": row[0], "score": -float(row[1])} for row in rows]
        except sqlite3.OperationalError:
            # A malformed FTS expression must not turn an otherwise useful
            # lexical path into an empty result.
            pattern = f"%{str(query).strip()}%"
            rows = self._store.read(
                "SELECT m.memory_id, 0.0 FROM canonical_memories m "
                "JOIN memory_revisions r ON r.memory_id=m.memory_id AND r.revision=m.current_revision "
                "WHERE m.owner_id=? AND m.status='active' AND r.content LIKE ? "
                "ORDER BY m.created_at DESC LIMIT ?",
                (self.owner_id, pattern, int(limit)),
            )
            return [{"memory_id": row[0], "score": float(row[1])} for row in rows]

    def hybrid_search(
        self, query: str, *, limit: int = 10, rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        """Fuse lexical and semantic rankings by canonical id with RRF."""
        self._ensure_open()
        fused: dict[str, dict[str, Any]] = {}
        for source, results in (
            ("semantic", self.semantic_search(query, limit=limit * 2)),
            ("lexical", self.keyword_search(query, limit=limit * 2)),
        ):
            for rank, item in enumerate(results, start=1):
                entry = fused.setdefault(
                    item["memory_id"],
                    {"memory_id": item["memory_id"], "score": 0.0, "sources": []},
                )
                entry["score"] += 1.0 / (rrf_k + rank)
                entry["sources"].append(source)
        ranked = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
        return ranked[: max(1, int(limit))]

    def vector_stats(self) -> dict[str, Any]:
        self._ensure_open()
        provider = self._embedder
        rows = self._store.read(
            "SELECT model_id, version, kind, COUNT(*) FROM memory_vectors "
            "GROUP BY model_id, version, kind ORDER BY model_id, version"
        )
        fts = self._store.read_one("SELECT COUNT(*) FROM memory_fts")
        memories = self._store.read_one("SELECT COUNT(*) FROM canonical_memories")
        return {
            "provider": None if provider is None else {
                "model_id": provider.model_id, "dim": provider.dim, "version": provider.version,
            },
            "error": self._embedder_error,
            "vectors": [
                {"model_id": row[0], "version": row[1], "kind": row[2], "count": int(row[3])}
                for row in rows
            ],
            "fts_rows": int(fts[0]) if fts else 0,
            "memory_count": int(memories[0]) if memories else 0,
        }

    # -- property groups ----------------------------------------------------

    def set_context(self, memory_id: str, **fields: Any) -> dict[str, Any]:
        self._ensure_open()
        return set_context_record(self._store, memory_id, **fields)

    def get_context(self, memory_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_context_record(self._store, memory_id)

    def set_prediction(self, memory_id: str, **fields: Any) -> dict[str, Any]:
        self._ensure_open()
        return set_prediction_record(self._store, memory_id, **fields)

    def get_prediction(self, memory_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_prediction_record(self._store, memory_id)

    def add_intention(self, intention: str, **fields: Any) -> dict[str, Any]:
        self._ensure_open()
        return add_intention_record(self._store, intention, **fields)

    def update_intention(self, intention_id: str, **fields: Any) -> dict[str, Any]:
        self._ensure_open()
        return update_intention_record(self._store, intention_id, **fields)

    def intentions(
        self, *, status: str | None = None, memory_id: str | None = None, limit: int = 50,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return intentions_record(self._store, status=status, memory_id=memory_id, limit=limit)

    def add_association(
        self, source_id: str, target_id: str, *, relation_type: str = "semantic",
        source_kind: str = "memory", target_kind: str = "memory", **fields: Any,
    ) -> dict[str, Any]:
        self._ensure_open()
        return add_association_record(
            self._store, source_id, target_id, relation_type=relation_type,
            source_kind=source_kind, target_kind=target_kind, **fields,
        )

    def update_association(self, association_id: str, **fields: Any) -> dict[str, Any]:
        self._ensure_open()
        return update_association_record(self._store, association_id, **fields)

    def get_association(self, association_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_association_record(self._store, association_id)

    def associations_for(self, memory_id: str, *, direction: str = "both") -> list[dict[str, Any]]:
        self._ensure_open()
        return associations_for_record(self._store, memory_id, direction=direction)

    def touch_association(
        self, association_id: str, *, traversed: bool = False, reinforced: bool = False,
    ) -> dict[str, Any]:
        self._ensure_open()
        return touch_association_record(
            self._store, association_id, traversed=traversed, reinforced=reinforced,
        )

    def register_profile(self, name: str, entity_type: str, **fields: Any) -> dict[str, Any]:
        self._ensure_open()
        return register_profile_record(self._store, name, entity_type, **fields)

    def link_profile_memory(
        self, profile_id: str, memory_id: str, *, role: str = "supports",
        confidence: float | None = None,
    ) -> None:
        self._ensure_open()
        link_profile_memory_record(
            self._store, profile_id, memory_id, role=role, confidence=confidence,
        )

    def get_profile(self, profile_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_profile_record(self._store, profile_id)

    def record_memory_access(self, memory_id: str, **fields: Any) -> dict[str, Any]:
        self._ensure_open()
        return record_access_record(self._store, memory_id, **fields)

    def get_memory_access(self, memory_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_access_record(self._store, memory_id)

    def access_events(
        self, *, memory_id: str | None = None, association_id: str | None = None,
        session_id: str | None = None, limit: int = 200,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return access_events_record(
            self._store, memory_id=memory_id, association_id=association_id,
            session_id=session_id, limit=limit,
        )

    def record_recall_failure(
        self, memory_id: str, *, session_id: str = "", turn: int | None = None,
        policy_version: str = "m5.utility.1", at: datetime | None = None,
    ) -> dict[str, Any]:
        """Increment the failed-recall counter without touching factual confidence."""
        self._ensure_open()
        return record_access_record(
            self._store, memory_id, failed=True, feedback="failure", at=at,
            session_id=session_id, turn=turn, policy_version=policy_version,
        )

    def reinforcement_comparison(self, memory_id: str) -> dict[str, Any]:
        """Compare frequency- and utility-weighted reinforcement for one memory."""
        self._ensure_open()
        access = get_access_record(self._store, memory_id)
        if access is None:
            return {
                "memory_id": memory_id, "frequency_weighted": 0.0,
                "utility_weighted": 0.0, "divergence": 0.0,
                "counters": None,
            }
        exposures = int(access.get("retrieval_count") or 0) + int(access.get("injection_count") or 0)
        use_signals = (
            int(access.get("utilization_count") or 0)
            + int(access.get("successful_use_count") or 0)
            + int(access.get("failed_recall_count") or 0)
        )
        frequency = use_signals / max(1, exposures)
        utility = access.get("utility")
        utility_value = float(utility) if utility is not None else 0.0
        return {
            "memory_id": memory_id,
            "frequency_weighted": max(0.0, min(1.0, frequency)),
            "utility_weighted": max(0.0, min(1.0, utility_value)),
            "divergence": utility_value - frequency,
            "counters": access,
        }

    def compare_reinforcement(self, memory_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Compare both policies over the same exposure set."""
        return [self.reinforcement_comparison(memory_id) for memory_id in memory_ids]

    def add_sensory(
        self, memory_id: str, modality: str, *, ref_id: str = "",
        artifact_id: str | None = None, description: str | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        return add_sensory_record(
            self._store, memory_id, modality, ref_id=ref_id,
            artifact_id=artifact_id, description=description,
        )

    def failed_extractions(
        self, *, extractor: object | None = None, max_attempts: int = 3, limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Events with failed runs, no success, and attempts left."""
        self._ensure_open()
        active = extractor or self._extractor
        name = str(getattr(active, "name", "structured"))
        version = str(getattr(active, "version", "1"))
        rows = self._store.read(
            """
            SELECT e.event_id, COUNT(r.run_id) AS attempts, MAX(r.started_at) AS last_attempt,
                   MAX(r.error) AS last_error
            FROM source_events e
            JOIN extraction_runs r ON r.event_id = e.event_id
            WHERE r.extractor = ? AND r.extractor_version = ? AND r.status = 'failed'
              AND NOT EXISTS (
                  SELECT 1 FROM extraction_runs s
                  WHERE s.event_id = e.event_id AND s.extractor = ?
                    AND s.extractor_version = ? AND s.status = 'succeeded'
              )
            GROUP BY e.event_id
            HAVING attempts < ?
            ORDER BY MIN(e.capture_seq)
            LIMIT ?
            """,
            (name, version, name, version, int(max_attempts), int(limit)),
        )
        return [
            {"event_id": row[0], "attempts": int(row[1]), "last_attempt": row[2], "last_error": row[3]}
            for row in rows
        ]

    def retry_failed_extractions(
        self, *, extractor: object | None = None, max_attempts: int = 3, limit: int = 50,
    ) -> dict[str, Any]:
        """Retry failed events without blocking the live batch."""
        self._ensure_open()
        active = extractor or self._extractor
        pending = self.failed_extractions(
            extractor=active, max_attempts=max_attempts, limit=limit
        )
        processed = accepted = failed = 0
        for item in pending:
            result = self.extract_event(item["event_id"], extractor=active)
            if result.status == "failed":
                failed += 1
                continue
            processed += 1
            accepted += len(result.accepted)
        return {
            "extractor": str(getattr(active, "name", "structured")),
            "version": str(getattr(active, "version", "1")),
            "attempted": len(pending), "processed": processed,
            "failed": failed, "accepted": accepted,
        }

    def attach_artifact(
        self, event_id: str, source: str | Path | bytes, *, media_type: str, name: str = "",
    ) -> dict[str, Any]:
        """Copy non-text input into the deployment and record its integrity metadata."""
        self._ensure_open()
        return self._store_artifact(event_id, source, media_type=media_type, name=name)

    def capture_artifact(
        self, envelope: SourceEnvelope, source: str | Path | bytes, *, media_type: str, name: str = "",
    ) -> dict[str, Any]:
        """Capture a non-text observation: event, copied artifact, archive line.

        The artifact row exists before the archive line is written, so the line
        carries the reference; the event is committed first, as always.
        """
        self._ensure_open()
        payload = source if isinstance(source, bytes) else Path(source).read_bytes()
        filename = name or (Path(source).name if not isinstance(source, bytes) else "artifact.bin")
        try:
            result = self._store.capture(
                envelope, job_kinds=DEFAULT_JOB_KINDS, on_insert=self._pipeline.note_capture,
            )
        except StorageError as exc:
            diagnostic = Diagnostic(
                "event.write_failed", str(exc), Severity.ERROR, {"event_id": envelope.event_id}
            )
            self._diagnostics.emit(diagnostic)
            return {"capture": CaptureResult.failure(envelope.event_id, (diagnostic,)).to_dict(), "artifact": None}
        self._diagnostics.extend(result.diagnostics)
        if not result.ok or result.duplicate:
            return {"capture": result.to_dict(), "artifact": None}
        artifact = self._store_artifact(envelope.event_id, payload, media_type=media_type, name=filename)
        if self._config.auto_archive:
            try:
                self._archive.sync_event(envelope.event_id)
                complete_by_kind(self._store, "archive.event", envelope.event_id)
                result = replace(result, archived=True)
            except Exception as exc:
                diagnostic = Diagnostic(
                    "archive.write_failed",
                    f"event is committed but the JSONL archive was not written: {exc}",
                    Severity.ERROR,
                    {"event_id": envelope.event_id, "capture_seq": result.capture_seq},
                )
                self._diagnostics.emit(diagnostic)
                result = CaptureResult.with_archive_failure(
                    envelope.event_id, capture_seq=result.capture_seq, diagnostics=(diagnostic,)
                )
        return {"capture": result.to_dict(), "artifact": artifact}

    def _store_artifact(
        self, event_id: str, source: str | Path | bytes, *, media_type: str, name: str = "",
    ) -> dict[str, Any]:
        if isinstance(source, bytes):
            payload = source
            filename = name or "artifact.bin"
        else:
            path = Path(source)
            payload = path.read_bytes()
            filename = name or path.name
        digest = hashlib.sha256(payload).hexdigest()
        artifact_id = f"art_{uuid.uuid4().hex}"
        safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in filename)[-80:] or "artifact.bin"
        target_dir = self._root / "artifacts"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{artifact_id}-{safe_name}"
        target.write_bytes(payload)
        uri = str(target.relative_to(self._root))
        artifact_id = attach_artifact(
            self._store, event_id, uri=uri, media_type=media_type,
            size_bytes=len(payload), sha256=digest,
        )
        return {
            "artifact_id": artifact_id, "event_id": event_id, "uri": uri,
            "media_type": media_type, "size_bytes": len(payload), "sha256": digest,
        }

    def verify_artifacts(self) -> list[dict[str, Any]]:
        self._ensure_open()
        return self._archive.verify(base_dir=self._root)

    # -- ordering and recovery ----------------------------------------------

    def recent_context(
        self, *, session_id: str, exclude_event_id: str | None = None, limit: int = 6,
    ) -> dict[str, Any]:
        """Bounded fallback over committed events, with the indexed boundary.

        Milestone 4 replaces this with ranked recall; here it is the honest way a
        next turn can see a correction that has not been indexed yet.
        """
        self._ensure_open()
        boundary = self._store.indexed_through()
        events = self._store.recent_events_for_session(
            session_id, exclude_event_id=exclude_event_id, limit=limit
        )
        shaped = [
            {
                "event_id": event["event_id"],
                "capture_seq": event["capture_seq"],
                "content": event["content"],
                "source_kind": event["source_kind"],
                "actor_kind": event["actor_kind"],
                "observed_at": event["observed_at"],
                "indexed": int(event["capture_seq"]) <= boundary,
                "pending": is_pending(self._store, event["event_id"]),
            }
            for event in events
        ]
        return {
            "session_id": session_id,
            "boundary": boundary,
            "events": shaped,
            "pending_jobs": pending_count(self._store),
        }

    def recover(self) -> dict[str, Any]:
        """Re-materialize the archive from canonical state; idempotent."""
        self._ensure_open()
        recovered = self._archive.recover()
        diagnostic = Diagnostic(
            "archive.recovered", "archive recovery pass", Severity.INFO, dict(recovered)
        )
        self._diagnostics.emit(diagnostic)
        return {"archive": recovered, "integrity": self._store.integrity_check()}

    def failed_jobs(self) -> list[dict[str, Any]]:
        self._ensure_open()
        return failed_jobs(self._store)

    def pending_jobs(self) -> int:
        self._ensure_open()
        return pending_count(self._store)

    def create_worker(self, **kwargs: Any) -> Worker:
        """A worker bound to this deployment's store, archive and pipeline."""
        self._ensure_open()
        kwargs.setdefault("pipeline", self._pipeline)
        kwargs.setdefault("gate", self._pipeline.can_run)
        return Worker(self._store, self._archive, **kwargs)

    # -- ingestion pipeline -------------------------------------------------

    def pipeline_status(self) -> dict[str, Any]:
        self._ensure_open()
        status = self._pipeline.status()
        status["failed_extractions"] = len(self.failed_extractions(max_attempts=1_000_000))
        return status

    def set_pipeline_paused(self, paused: bool) -> dict[str, Any]:
        self._ensure_open()
        self._pipeline.set_paused(bool(paused))
        return self._pipeline.status()

    def ingestion_state(self, session_id: str | None = None) -> list[dict[str, Any]]:
        self._ensure_open()
        if session_id is None:
            rows = self._store.read(
                "SELECT session_id, watermark_seq, last_enqueued_seq, last_batch_at "
                "FROM ingestion_state ORDER BY session_id"
            )
        else:
            rows = self._store.read(
                "SELECT session_id, watermark_seq, last_enqueued_seq, last_batch_at "
                "FROM ingestion_state WHERE session_id=?",
                (session_id,),
            )
        return [
            {
                "session_id": row[0], "watermark_seq": int(row[1]),
                "last_enqueued_seq": int(row[2]), "last_batch_at": row[3],
            }
            for row in rows
        ]

    def sweep(self, *, budget_seconds: float = 2.0, max_jobs: int = 200) -> dict[str, Any]:
        """Drain queued work and retry failed extractions; the cron/systemd entry point."""
        self._ensure_open()
        worker = self.create_worker(worker_id="sweep")
        summary = worker.run_until_idle(budget_seconds=budget_seconds, max_jobs=max_jobs)
        summary["retry"] = self.retry_failed_extractions()
        self._diagnostics.emit(
            Diagnostic("pipeline.sweep", "sweep drained queued work", Severity.INFO, dict(summary))
        )
        return summary

    # -- lifecycle history and dynamics -------------------------------------

    def record_memory_event(
        self, memory_id: str, kind: str, **kwargs: Any,
    ) -> None:
        self._ensure_open()
        record_memory_event(self._store, memory_id, kind, **kwargs)

    def memory_events(
        self, *, memory_id: str | None = None, kind: str | None = None, limit: int = 200,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return memory_events(self._store, memory_id=memory_id, kind=kind, limit=limit)

    def prune_memory_events(self, *, retention_days: int = 30) -> dict[str, Any]:
        self._ensure_open()
        result = prune_memory_events(self._store, retention_days=retention_days)
        self._diagnostics.emit(
            Diagnostic("memory_events.pruned", "lifecycle history pruned", Severity.INFO, dict(result))
        )
        return result

    def memory_event_rollups(self, *, memory_id: str | None = None) -> list[dict[str, Any]]:
        self._ensure_open()
        return memory_event_rollups(self._store, memory_id=memory_id)

    def set_dynamics(self, memory_id: str, **kwargs: Any) -> None:
        self._ensure_open()
        set_dynamics(self._store, memory_id, **kwargs)

    def get_dynamics(self, memory_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_dynamics(self._store, memory_id)

    def effective_activation(self, memory_id: str, *, at: datetime | None = None) -> float | None:
        self._ensure_open()
        return effective_activation_for(self._store, memory_id, at=at)

    def effective_dynamics(self, memory_id: str, *, at: datetime | None = None) -> dict[str, Any] | None:
        """Evaluate decayed activation and strength without writing a row or event."""
        self._ensure_open()
        return effective_dynamics_for(self._store, memory_id, at=at)

    def reinforce_memory(
        self, memory_id: str, *, amount: float = 0.1, at: datetime | None = None,
        policy_version: str = "m5.policy.1", session_id: str = "",
    ) -> dict[str, Any] | None:
        """Bounded reinforcement of accessibility; confidence is untouched."""
        self._ensure_open()
        current = self.effective_dynamics(memory_id, at=at)
        activation = bounded_reinforcement(
            (current or {}).get("effective_activation"), amount,
        )
        reinforcement = bounded_reinforcement(
            (current or {}).get("reinforcement"), amount,
        )
        self.set_dynamics(
            memory_id, activation=activation, reinforcement=reinforcement, at=at,
        )
        if session_id:
            self.set_session_activation(
                memory_id, session_id=session_id, activation=activation,
            )
        self.record_memory_event(
            memory_id, "reinforced", at=at, policy_version=policy_version,
            detail={"amount": float(amount), "activation": activation},
        )
        return self.effective_dynamics(memory_id, at=at)

    def effective_association(
        self, association_id: str, *, at: datetime | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_open()
        return effective_association_record(self._store, association_id, at=at)

    def grade_association(
        self, association_id: str, *, seed: int = 7, max_depth: int = 2,
    ) -> dict[str, Any]:
        """Grade one derived causal/contrastive edge without changing its endpoints."""
        self._ensure_open()
        association = self.get_association(association_id)
        if association is None:
            raise RecordError("support references an unknown association", detail={"association_id": association_id})
        graph, _rebuilt = self._association_graph()
        generation = f"{self._graph_signature or ()}"
        detail = grade_association_support(
            association, graph, generation=generation, seed=seed, max_depth=max_depth,
        )
        updated = self.update_association(
            association_id, support_grade=detail["grade"],
            support_detail=detail, support_graded_at=_utc_iso(),
        )
        if (
            float(association.get("confidence") or 0.0) >= 0.75
            and support_rank(detail["grade"]) <= support_rank("C")
        ):
            self._diagnostics.emit(Diagnostic(
                "support.grade_disagreement",
                "high extraction confidence but weak structural support",
                Severity.INFO,
                {
                    "association_id": association_id,
                    "confidence": association.get("confidence"),
                    "support_grade": detail["grade"],
                    "tests": detail.get("tests", {}),
                },
            ))
        return updated

    def grade_associations(
        self, *, seed: int = 7, max_depth: int = 2,
    ) -> list[dict[str, Any]]:
        """Grade all causal/contrastive edges against one deterministic graph snapshot."""
        self._ensure_open()
        graph, _rebuilt = self._association_graph()
        generation = f"{self._graph_signature or ()}"
        associations = [
            item for item in self._all_associations()
            if item.get("relation_type") in {
                "causal", "causes", "caused_by", "contrast", "competes",
                "competition", "contradicts", "inhibits", "prevents",
                "prevented", "blocked_by",
            }
        ]
        graded: list[dict[str, Any]] = []
        for association in associations:
            detail = grade_association_support(
                association, graph, generation=generation, seed=seed, max_depth=max_depth,
            )
            updated = self.update_association(
                str(association["association_id"]), support_grade=detail["grade"],
                support_detail=detail, support_graded_at=_utc_iso(),
            )
            if (
                float(association.get("confidence") or 0.0) >= 0.75
                and support_rank(detail["grade"]) <= support_rank("C")
            ):
                self._diagnostics.emit(Diagnostic(
                    "support.grade_disagreement",
                    "high extraction confidence but weak structural support",
                    Severity.INFO,
                    {
                        "association_id": association["association_id"],
                        "confidence": association.get("confidence"),
                        "support_grade": detail["grade"],
                        "tests": detail.get("tests", {}),
                    },
                ))
            graded.append(updated)
        return graded

    def _all_associations(self) -> list[dict[str, Any]]:
        rows = self._store.read(
            "SELECT association_id FROM associations ORDER BY association_id"
        )
        return [
            item for row in rows
            if (item := self.get_association(str(row[0]))) is not None
        ]

    def record_association_access(
        self, association_id: str, **fields: Any,
    ) -> dict[str, Any]:
        self._ensure_open()
        return record_association_access_record(self._store, association_id, **fields)

    def set_session_activation(
        self, memory_id: str, *, session_id: str,
        activation: float | None = None, inhibition: float | None = None,
    ) -> dict[str, Any]:
        """Session-local activation/inhibition; deliberately not durable evidence."""
        self._ensure_open()
        if self.get_memory(memory_id) is None:
            raise RecordError("session activation references an unknown memory", detail={"memory_id": memory_id})
        key = (str(session_id or ""), memory_id)
        state = dict(self._session_dynamics.get(key) or {})
        if activation is not None:
            state["activation"] = float(activation)
        if inhibition is not None:
            state["inhibition"] = float(inhibition)
        state["updated_at"] = _utc_iso()
        self._session_dynamics[key] = state
        return {"session_id": key[0], "memory_id": memory_id, **state}

    def get_session_activation(self, memory_id: str, *, session_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        state = self._session_dynamics.get((str(session_id or ""), memory_id))
        return {"session_id": str(session_id or ""), "memory_id": memory_id, **state} if state else None

    def clear_session_dynamics(self, session_id: str | None = None) -> None:
        self._ensure_open()
        if session_id is None:
            self._session_dynamics.clear()
            return
        prefix = str(session_id)
        for key in [item for item in self._session_dynamics if item[0] == prefix]:
            self._session_dynamics.pop(key, None)

    def coactivate(
        self, memory_ids: Sequence[str], *, session_id: str = "", at: datetime | None = None,
        amount: float = 0.05, relation_type: str = "co_activation",
    ) -> list[dict[str, Any]]:
        """Bounded Hebbian co-activation: strengthen edges, never evidence confidence."""
        self._ensure_open()
        ids = [str(item) for item in memory_ids if item]
        if len(ids) < 2:
            return []
        memories = [self.get_memory(memory_id) for memory_id in ids]
        if any(memory is None for memory in memories):
            raise RecordError("co-activation references an unknown memory", detail={"memory_ids": ids})
        moment = at or datetime.now(timezone.utc)
        updated: list[dict[str, Any]] = []
        for index, source in enumerate(ids):
            for target in ids[index + 1:]:
                source_dyn = self.effective_dynamics(source, at=moment) or {}
                target_dyn = self.effective_dynamics(target, at=moment) or {}
                delta = hebbian_delta(
                    source_dyn.get("effective_activation"),
                    target_dyn.get("effective_activation"),
                    rate=0.1, cap=0.25,
                ) or float(amount)
                existing = next(
                    (
                        item for item in self.associations_for(source, direction="out")
                        if item["target_id"] == target and item["relation_type"] == relation_type
                    ),
                    None,
                )
                if existing is None:
                    assoc = self.add_association(
                        source, target, relation_type=relation_type,
                        weight=max(-1.0, min(1.0, delta)),
                        confidence=None, activation=delta,
                        reinforcement=delta, last_reinforced=_utc_iso_at(moment),
                    )
                else:
                    weight = max(-1.0, min(1.0, float(existing.get("weight") or 0.0) + delta))
                    assoc = self.update_association(
                        existing["association_id"],
                        weight=weight,
                        activation=bounded_reinforcement(existing.get("activation"), delta),
                        reinforcement=bounded_reinforcement(existing.get("reinforcement"), delta),
                        last_reinforced=_utc_iso_at(moment),
                    )
                if session_id:
                    self.set_session_activation(
                        source, session_id=session_id,
                        activation=(source_dyn.get("effective_activation") or 0.0) + delta,
                    )
                    self.set_session_activation(
                        target, session_id=session_id,
                        activation=(target_dyn.get("effective_activation") or 0.0) + delta,
                    )
                updated.append(assoc)
        self._graph_cache = None  # association changes invalidate the derived graph
        return updated

    def schema_map(self) -> list[dict[str, Any]]:
        self._ensure_open()
        return schema_map(self._store)

    # -- later milestones ---------------------------------------------------

    def get_working_frame(
        self, session_id: str, *, query: str = "", ttl_seconds: float = 300.0,
        force: bool = False,
    ) -> WorkingFrame:
        """Return the current derived frame, rebuilding it after TTL expiry."""
        self._ensure_open()
        session = str(session_id or "")
        frame = self._working_frames.get(session)
        if frame is not None:
            frame.ttl_seconds = max(0.001, float(ttl_seconds))
            if not force and not frame.expired():
                return frame
        frame = build_working_frame(self._store, session, query)
        frame.ttl_seconds = max(0.001, float(ttl_seconds))
        self._working_frames[session] = frame
        return frame

    def clear_working_frame(self, session_id: str) -> None:
        self._working_frames.pop(str(session_id or ""), None)

    def record_injection(
        self, *, session_id: str, turn: int | None = None, source: str = "python",
        status: str = "ok", sections: Mapping[str, Any] | None = None,
        memory_ids: Sequence[str] = (), external_refs: Sequence[Mapping[str, Any]] = (),
        token_count: int = 0, elapsed_ms: float | None = None,
        degraded: Sequence[str] = (), envelope: Mapping[str, Any] | None = None,
        count_access: bool = False, policy_version: str = "m5.utility.1",
        injection_policy_version: str = "", rerank: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Persist one recall-band injection for audit and diagnostics."""
        self._ensure_open()
        injection_id = new_id("inj")
        try:
            with self._store.transaction() as conn:
                conn.execute(
                    "INSERT INTO recall_injections "
                    "(injection_id, owner_id, session_id, turn, source, status, sections_json, "
                    "memory_ids_json, external_refs_json, token_count, elapsed_ms, degraded_json, "
                    "envelope_json, policy_version, rerank_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        injection_id, self.owner_id, str(session_id or ""), turn, str(source),
                        str(status), json.dumps(_json_safe(sections or {}), sort_keys=True),
                        json.dumps(list(memory_ids), sort_keys=True),
                        json.dumps([_json_safe(item) for item in external_refs], sort_keys=True),
                        int(token_count), elapsed_ms,
                        json.dumps(list(degraded), sort_keys=True),
                        json.dumps(_json_safe(envelope or {}), sort_keys=True),
                        str(injection_policy_version or ""),
                        json.dumps(_json_safe(rerank or {}), sort_keys=True),
                        _utc_iso(),
                    ),
                )
        except Exception as exc:
            self._diagnostics.emit(Diagnostic(
                "recall.injection_record_failed", f"could not record injection: {exc}",
                Severity.WARNING, {"session_id": session_id},
            ))
            return None
        if count_access:
            for memory_id in memory_ids:
                try:
                    record_access_record(
                        self._store, str(memory_id), recalled=True, injected=True,
                        session_id=session_id, turn=turn, policy_version=policy_version,
                    )
                except Exception as exc:
                    self._diagnostics.emit(Diagnostic(
                        "recall.access_record_failed", f"could not record recall access: {exc}",
                        Severity.WARNING, {"session_id": session_id, "memory_id": memory_id},
                    ))
        return injection_id

    def injection_log(self, *, session_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        self._ensure_open()
        if session_id is None:
            rows = self._store.read(
                "SELECT injection_id, session_id, turn, source, status, sections_json, memory_ids_json, "
                "external_refs_json, token_count, elapsed_ms, degraded_json, envelope_json, "
                "policy_version, rerank_json, created_at "
                "FROM recall_injections ORDER BY created_at DESC LIMIT ?", (int(limit),),
            )
        else:
            rows = self._store.read(
                "SELECT injection_id, session_id, turn, source, status, sections_json, memory_ids_json, "
                "external_refs_json, token_count, elapsed_ms, degraded_json, envelope_json, "
                "policy_version, rerank_json, created_at "
                "FROM recall_injections WHERE session_id=? ORDER BY created_at DESC LIMIT ?",
                (str(session_id), int(limit)),
            )
        return [{
            "injection_id": row[0], "session_id": row[1], "turn": row[2], "source": row[3],
            "status": row[4], "sections": json.loads(row[5] or "{}"),
            "memory_ids": json.loads(row[6] or "[]"), "external_refs": json.loads(row[7] or "[]"),
            "token_count": int(row[8]), "elapsed_ms": row[9],
            "degraded": json.loads(row[10] or "[]"), "envelope": json.loads(row[11] or "{}"),
            "policy_version": row[12], "rerank": json.loads(row[13] or "{}"),
            "created_at": row[14],
        } for row in rows]

    def _association_graph(self, *, force: bool = False) -> tuple[AssociationGraph, bool]:
        row = self._store.read_one(
            "SELECT COUNT(*), COALESCE(MAX(updated_at), '') FROM associations"
        )
        signature = (int(row[0]) if row else 0, str(row[1]) if row else "")
        if force or self._graph_cache is None or signature != self._graph_signature:
            self._graph_cache = AssociationGraph.from_store(self._store)
            self._graph_signature = signature
            return self._graph_cache, True
        return self._graph_cache, False

    def retrieve_candidates(
        self, query: str, *, limit: int = 20, filters: Mapping[str, Any] | None = None,
        deadline_ms: float | None = None, trace: dict[str, Any] | None = None,
        session_id: str = "",
    ) -> list[dict[str, Any]]:
        """Return candidate memories from every enabled 4.1 pathway.

        This is the candidate stage, not the fused recall band. Each hit carries
        the pathways that found it; 4.2 adds RRF, deadlines and the envelope.
        Filters are applied before a candidate is admitted, including owner,
        status and evidence visibility. ``exclude_event_id`` and
        ``exclude_event_ids`` remove memories whose evidence includes an event
        the host has just placed in the current turn.
        """
        self._ensure_open()
        spec = dict(filters or {})
        status = str(spec.get("status") or "active")
        kinds = spec.get("kind")
        if isinstance(kinds, str):
            kinds = {kinds}
        kinds = {str(item) for item in kinds} if kinds else None
        classification = spec.get("classification")
        entity_id = spec.get("entity_id")
        min_confidence = spec.get("min_confidence")
        verification = spec.get("verification_status")
        epistemic = spec.get("epistemic")
        visibility = spec.get("visibility")
        time_start = _optional_time(spec.get("time_start"))
        time_end = _optional_time(spec.get("time_end"))
        now = datetime.now(timezone.utc)
        exclude_event_id = str(spec.get("exclude_event_id") or "")
        raw_exclusions = spec.get("exclude_event_ids")
        if isinstance(raw_exclusions, str):
            exclude_event_ids = {raw_exclusions}
        elif raw_exclusions:
            exclude_event_ids = {str(item) for item in raw_exclusions if item}
        else:
            exclude_event_ids = set()
        if exclude_event_id:
            exclude_event_ids.add(exclude_event_id)
        query_text = str(query or "").strip()

        def _terms(value: str) -> set[str]:
            return {
                token for token in re.findall(r"[a-z0-9_]+", str(value or "").lower())
                if len(token) > 2 and token not in {
                    "the", "and", "for", "with", "that", "this", "from", "what", "when",
                    "where", "how", "need", "new", "does", "did", "was", "were", "you",
                    "your", "about", "into", "have", "has", "had", "are", "its", "our",
                    "them", "then", "than", "but", "not", "can", "could", "would",
                }
            }

        cue_terms = _terms(query_text)
        session_intentions: list[tuple[str, str]] = []
        session_terms: set[str] = set()
        if session_id:
            recent = self._store.read(
                "SELECT content FROM source_events WHERE session_id=? ORDER BY capture_seq DESC LIMIT 6",
                (session_id,),
            )
            for (content,) in recent:
                session_terms |= _terms(str(content))
            memory_rows = self._store.read(
                "SELECT DISTINCT el.memory_id FROM evidence_links el "
                "JOIN source_events se ON se.event_id=el.event_id WHERE se.session_id=?",
                (session_id,),
            )
            session_memory_ids = [str(row[0]) for row in memory_rows if row[0]]
            if session_memory_ids:
                placeholders = ",".join("?" for _ in session_memory_ids)
                for goals, tasks in self._store.read(
                    "SELECT goals_json, tasks_json FROM memory_context "
                    f"WHERE memory_id IN ({placeholders})", tuple(session_memory_ids),
                ):
                    for raw in (goals, tasks):
                        try:
                            value = json.loads(raw or "[]")
                        except ValueError:
                            value = raw
                        session_terms |= _terms(json.dumps(value))
                for memory_id, intention in self._store.read(
                    "SELECT memory_id, intention FROM memory_intentions "
                    f"WHERE memory_id IN ({placeholders}) AND status IN ('pending','active')",
                    tuple(session_memory_ids),
                ):
                    if memory_id:
                        session_intentions.append((str(memory_id), str(intention or "")))
                        session_terms |= _terms(str(intention or ""))
        cue_tokens = sorted((cue_terms | session_terms))[:48]
        deadline_ms = deadline_ms if deadline_ms is not None else spec.get("deadline_ms")
        deadline_at = (
            time.perf_counter() + max(0.0, float(deadline_ms)) / 1000.0
            if deadline_ms is not None
            else None
        )
        trace = trace if trace is not None else {}
        layers: dict[str, dict[str, Any]] = trace.setdefault("layers", {})
        trace.setdefault("cues", {})["session_tokens"] = sorted(session_terms)[:48]

        def run_layer(name: str, fn: Any) -> Any:
            remaining = None if deadline_at is None else deadline_at - time.perf_counter()
            if remaining is not None and remaining <= 0:
                layers[name] = {"status": "skipped_deadline", "elapsed_ms": 0.0, "candidates": 0}
                return None
            started = time.perf_counter()
            status = "completed"
            result: Any = None
            try:
                if remaining is None:
                    result = fn()
                else:
                    executor = ThreadPoolExecutor(max_workers=1)
                    future = executor.submit(fn)
                    try:
                        result = future.result(timeout=max(0.001, remaining))
                    except FutureTimeoutError:
                        status = "timed_out"
                    finally:
                        executor.shutdown(wait=False)
            except Exception as exc:
                status = "failed"
                layers[name] = {
                    "status": status, "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                    "candidates": 0, "error": str(exc)[:200],
                }
                return None
            layers[name] = {
                "status": status,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                "candidates": 0,
            }
            return result

        def matches(memory: dict[str, Any]) -> bool:
            if memory.get("owner_id") != self.owner_id or memory.get("status") != status:
                return False
            if kinds and memory.get("kind") not in kinds:
                return False
            if classification:
                axis, value = classification
                if not any(
                    item.get("axis") == axis and item.get("value") == value
                    for item in memory.get("classifications", [])
                ):
                    return False
            if epistemic and not any(
                item.get("axis") == "epistemic" and item.get("value") == epistemic
                for item in memory.get("classifications", [])
            ):
                return False
            if entity_id:
                refs = entities_for_memory(self._store, memory["memory_id"])
                if not any(item.get("entity_id") == entity_id for item in refs):
                    return False
            if min_confidence is not None:
                confidence = memory.get("confidence")
                if confidence is None or float(confidence) < float(min_confidence):
                    return False
            if verification is not None and memory.get("verification_status") != verification:
                return False
            temporal = memory.get("temporal") or {}
            event_time = _optional_time(temporal.get("event_time"))
            valid_to = _optional_time(temporal.get("valid_to"))
            if valid_to is not None and valid_to <= now:
                return False
            if time_start is not None and (event_time is None or event_time < time_start):
                return False
            if time_end is not None and (event_time is None or event_time > time_end):
                return False
            evidence = memory.get("evidence") or []
            if not evidence:
                return False
            if exclude_event_ids and any(link.get("event_id") in exclude_event_ids for link in evidence):
                return False
            visible = False
            for link in evidence:
                row = self._store.read_one(
                    "SELECT owner_id, visibility FROM source_events WHERE event_id=?",
                    (link["event_id"],),
                )
                if row is None or row[0] != self.owner_id:
                    continue
                if visibility is not None and row[1] != visibility:
                    continue
                visible = True
                break
            return visible

        hits: dict[str, dict[str, Any]] = {}
        path_counts: dict[str, int] = {}
        rrf_k = float(spec.get("rrf_k", 60))

        def add(memory_id: str, path: str, score: float) -> dict[str, Any] | None:
            memory = self.get_memory(memory_id)
            if memory is None or not matches(memory):
                return None
            path_counts[path] = path_counts.get(path, 0) + 1
            rank = path_counts[path]
            entry = hits.setdefault(
                memory_id,
                {
                    "memory_id": memory_id, "score": 0.0, "paths": [],
                    "path_ranks": {}, "raw": {}, "association_weight": 0.0,
                    "association_signal": 0.0,
                    "association_paths": [],
                    "content": memory["revisions"][-1]["content"],
                    "kind": memory.get("kind"),
                    "event_time": (memory.get("temporal") or {}).get("event_time"),
                    "confidence": memory.get("confidence"),
                    "verification_status": memory.get("verification_status"),
                },
            )
            if path not in entry["paths"]:
                entry["paths"].append(path)
            if path not in entry["path_ranks"]:
                entry["path_ranks"][path] = rank
            entry["raw"][path] = max(float(entry["raw"].get(path, 0.0)), float(score))
            entry["score"] += 1.0 / (rrf_k + rank)
            return entry

        exact = self.get_memory(query_text) if query_text else None
        if query_text and exact is not None:
            before = len(hits)
            add(query_text, "direct", 1.0)
            layers["direct"] = {
                "status": "completed", "elapsed_ms": 0.0,
                "candidates": len(hits) - before,
            }
        elif query_text:
            def direct_candidates() -> list[str]:
                return [query_text] if self.get_memory(query_text) is not None else []

            before = len(hits)
            for memory_id in run_layer("direct", direct_candidates) or []:
                add(str(memory_id), "direct", 1.0)
            layers["direct"]["candidates"] = len(hits) - before

            before = len(hits)
            for item in run_layer(
                "lexical",
                lambda: self.keyword_search(query_text, limit=max(limit * 3, 10)),
            ) or []:
                add(str(item["memory_id"]), "lexical", float(item["score"]))
            layers["lexical"]["candidates"] = len(hits) - before

            semantic_min = float(spec.get("semantic_min_score", 0.2))

            def semantic_candidates() -> list[dict[str, Any]]:
                return [
                    item for item in self.semantic_search(query_text, limit=max(limit * 3, 10))
                    if float(item["score"]) >= semantic_min
                ]

            before = len(hits)
            for item in run_layer("semantic", semantic_candidates) or []:
                add(str(item["memory_id"]), "semantic", float(item["score"]))
            layers["semantic"]["candidates"] = len(hits) - before

            def entity_candidates() -> list[str]:
                found: list[str] = []
                for token in cue_tokens:
                    resolution = resolve_entity(self._store, token)
                    for match in resolution.get("matches", []):
                        for (memory_id,) in self._store.read(
                            "SELECT DISTINCT memory_id FROM entity_refs "
                            "WHERE entity_id=? AND memory_id IS NOT NULL",
                            (match["entity_id"],),
                        ):
                            found.append(str(memory_id))
                return found

            before = len(hits)
            for memory_id in run_layer("entity", entity_candidates) or []:
                add(str(memory_id), "entity", 0.7)
            layers["entity"]["candidates"] = len(hits) - before

            def cue_temporal_candidates() -> list[str]:
                resolved, _basis = resolve_relative_time(query_text, now)
                if resolved is None:
                    return []
                start = resolved.replace(hour=0, minute=0, second=0, microsecond=0)
                end = start + timedelta(days=1)
                rows = self._store.read(
                    "SELECT t.memory_id FROM memory_temporal t "
                    "JOIN canonical_memories m ON m.memory_id=t.memory_id "
                    "WHERE m.owner_id=? AND m.status=? AND t.event_time >= ? AND t.event_time < ? "
                    "ORDER BY t.event_time DESC LIMIT ?",
                    (self.owner_id, status, start.isoformat().replace("+00:00", "Z"),
                     end.isoformat().replace("+00:00", "Z"), max(limit * 3, 10)),
                )
                return [str(row[0]) for row in rows]

            before = len(hits)
            for memory_id in run_layer("temporal", cue_temporal_candidates) or []:
                add(str(memory_id), "temporal", 0.5)
            layers["temporal"]["candidates"] = len(hits) - before
            trace["cues"].update({
                "tokens": cue_tokens,
                "entities": [match.get("entity_id") for token in cue_tokens
                             for match in resolve_entity(self._store, token).get("matches", [])],
            })

        if time_start is not None or time_end is not None:
            clauses = ["m.owner_id=?", "m.status=?"]
            params: list[Any] = [self.owner_id, status]
            if time_start is not None:
                clauses.append("t.event_time >= ?")
                params.append(time_start.isoformat().replace("+00:00", "Z"))
            if time_end is not None:
                clauses.append("t.event_time <= ?")
                params.append(time_end.isoformat().replace("+00:00", "Z"))

            def temporal_candidates() -> list[str]:
                rows = self._store.read(
                    "SELECT t.memory_id FROM memory_temporal t "
                    "JOIN canonical_memories m ON m.memory_id=t.memory_id "
                    "WHERE " + " AND ".join(clauses) + " ORDER BY t.event_time DESC LIMIT ?",
                    (*params, max(limit * 3, 10)),
                )
                return [str(row[0]) for row in rows]

            before = len(hits)
            for memory_id in run_layer("temporal", temporal_candidates) or []:
                add(str(memory_id), "temporal", 0.5)
            layers["temporal"]["candidates"] = len(hits) - before

        if spec.get("include_archive"):
            before = len(hits)
            events = run_layer(
                "archive", lambda: self._archive.search(query_text, limit=max(limit, 5)),
            ) or []
            for event in events:
                for (memory_id,) in self._store.read(
                    "SELECT DISTINCT memory_id FROM evidence_links WHERE event_id=?",
                    (event.get("event_id"),),
                ):
                    add(str(memory_id), "archive", float(event.get("score") or 0.0))
            layers["archive"]["candidates"] = len(hits) - before

        include_kb = bool(spec.get("include_kb") or spec.get("kb"))
        kb_path = spec.get("kb_path") or self._config.kb_path or os.environ.get("SHIKO_KB_PATH", "").strip()
        if include_kb:
            if not kb_path:
                layers["kb"] = {"status": "unavailable", "elapsed_ms": 0.0, "candidates": 0,
                                "error": "no kb_path configured"}
            elif not Path(str(kb_path)).expanduser().is_dir():
                layers["kb"] = {"status": "unavailable", "elapsed_ms": 0.0, "candidates": 0,
                                "error": "kb_path is not a directory", "path": str(kb_path)}
            else:
                external = run_layer(
                    "kb", lambda: KnowledgeBase(str(kb_path)).search(query_text, limit=max(limit, 5)),
                ) or []
                trace["external_candidates"] = external
                layers["kb"]["candidates"] = len(external)

        affect_filter = spec.get("affect")
        if isinstance(affect_filter, Mapping) and affect_filter:
            clauses = []
            params_affect: list[Any] = []
            for key in ("valence", "arousal", "dominance"):
                if key in affect_filter:
                    clauses.append(f"{key} BETWEEN ? AND ?")
                    value = float(affect_filter[key])
                    tolerance = float(affect_filter.get("tolerance", 0.35))
                    params_affect.extend([value - tolerance, value + tolerance])
            if clauses:
                def affective_candidates() -> list[str]:
                    rows = self._store.read(
                        "SELECT memory_id FROM memory_affect WHERE " + " AND ".join(clauses) + " LIMIT ?",
                        (*params_affect, max(limit * 3, 10)),
                    )
                    return [str(row[0]) for row in rows]
                before = len(hits)
                for memory_id in run_layer("affective", affective_candidates) or []:
                    add(str(memory_id), "affective", 0.6)
                layers["affective"]["candidates"] = len(hits) - before

        context_filter = str(spec.get("context") or "").strip()
        if context_filter:
            like = f"%{context_filter}%"
            def contextual_candidates() -> list[str]:
                rows = self._store.read(
                    "SELECT memory_id FROM memory_context WHERE encoding_context LIKE ? "
                    "OR goals_json LIKE ? OR tasks_json LIKE ? OR environment LIKE ? LIMIT ?",
                    (like, like, like, like, max(limit * 3, 10)),
                )
                return [str(row[0]) for row in rows]
            before = len(hits)
            for memory_id in run_layer("contextual", contextual_candidates) or []:
                add(str(memory_id), "contextual", 0.55)
            layers["contextual"]["candidates"] = len(hits) - before

        if session_terms and "contextual" not in layers:
            session_query = " ".join(sorted(session_terms))
            before = len(hits)
            for item in run_layer(
                "contextual", lambda: self.keyword_search(session_query, limit=max(limit * 3, 10)),
            ) or []:
                add(str(item["memory_id"]), "contextual", 0.45)
            layers["contextual"]["candidates"] = len(hits) - before

        if spec.get("include_prospective") or spec.get("prospective") or session_intentions:
            like = f"%{query_text}%"
            def prospective_candidates() -> list[str]:
                rows = self._store.read(
                    "SELECT memory_id FROM memory_intentions WHERE status IN ('pending','active') "
                    "AND memory_id IS NOT NULL AND (intention LIKE ? OR triggers_json LIKE ?) LIMIT ?",
                    (like, like, max(limit * 3, 10)),
                )
                return [str(row[0]) for row in rows]
            before = len(hits)
            for memory_id in run_layer("prospective", prospective_candidates) or []:
                add(str(memory_id), "prospective", 0.65)
            for memory_id, _intention in session_intentions:
                add(memory_id, "prospective", 0.7)
            layers["prospective"]["candidates"] = len(hits) - before

        if spec.get("include_sensory") or spec.get("sensory"):
            like = f"%{query_text}%"
            def sensory_candidates() -> list[str]:
                rows = self._store.read(
                    "SELECT memory_id FROM memory_sensory WHERE description LIKE ? LIMIT ?",
                    (like, max(limit * 3, 10)),
                )
                return [str(row[0]) for row in rows]
            before = len(hits)
            for memory_id in run_layer("sensory", sensory_candidates) or []:
                add(str(memory_id), "sensory", 0.55)
            layers["sensory"]["candidates"] = len(hits) - before

        if spec.get("mode") == "repair" or spec.get("include_repair"):
            def repair_candidates() -> list[str]:
                rows = self._store.read(
                    "SELECT DISTINCT m.memory_id FROM canonical_memories m "
                    "LEFT JOIN classifications c ON c.memory_id=m.memory_id "
                    "WHERE m.owner_id=? AND m.status=? AND "
                    "(m.kind='reflection' OR (c.axis='memory_type' AND c.value IN ('anti_pattern','repair'))) "
                    "LIMIT ?",
                    (self.owner_id, status, max(limit * 3, 10)),
                )
                return [str(row[0]) for row in rows]
            before = len(hits)
            for memory_id in run_layer("repair", repair_candidates) or []:
                add(str(memory_id), "repair", 0.6)
            layers["repair"]["candidates"] = len(hits) - before

        competition_pairs: list[tuple[str, str, float]] = []
        association_stats = {"expanded": 0, "hub_suppressed": 0, "negative_skipped": 0}
        if exact is None and hits:
            seed_limit = int(spec.get("association_seeds", 12) or 12)
            hops = max(0, int(spec.get("association_hops", 2) or 2))
            fanout = max(1, int(spec.get("association_fanout", 8) or 8))
            hub_cap = max(1, int(spec.get("association_hub_cap", 12) or 12))
            hub_fanout = max(1, int(spec.get("association_hub_fanout", 2) or 2))
            min_weight = float(spec.get("association_min_weight", 0.05) or 0.05)
            hop_decay = float(spec.get("association_hop_decay", 0.5) or 0.5)
            min_support = spec.get("min_support_grade")
            support_weight = max(0.0, min(1.0, float(spec.get("support_weight", 1.0) or 1.0)))
            support_filtered = 0
            current = sorted(hits, key=lambda item: -hits[item]["score"])[:seed_limit]
            graph, rebuilt = self._association_graph()
            seed_miss = any(not graph.has_node(node) for node in current)
            if seed_miss:
                graph, rebuilt = self._association_graph(force=True)
                seed_miss = any(not graph.has_node(node) for node in current)
            seen_edges: set[str] = set()
            expanded = 0
            for _hop in range(hops):
                if not current:
                    break
                next_nodes: list[str] = []
                for node in current:
                    degree = graph.degree(node)
                    is_hub = degree > hub_cap
                    if is_hub:
                        association_stats["hub_suppressed"] += 1
                    edge_limit = min(fanout, hub_fanout) if is_hub else fanout
                    for edge in graph.neighbors(node, limit=edge_limit):
                        if edge.association_id in seen_edges:
                            continue
                        seen_edges.add(edge.association_id)
                        if abs(edge.weight) < min_weight:
                            continue
                        if (
                            min_support
                            and edge.support_grade is not None
                            and support_rank(edge.support_grade) < support_rank(str(min_support))
                        ):
                            support_filtered += 1
                            continue
                        neighbor = edge.other(node)
                        if neighbor == node or not edge.accepts(node):
                            continue
                        effect = edge.effect * (hop_decay ** _hop)
                        factor = 1.0 - support_weight + support_weight * support_factor(edge.support_grade)
                        effect *= factor
                        already_hit = neighbor in hits
                        if effect < 0 and not already_hit:
                            association_stats["negative_skipped"] += 1
                            continue
                        is_new = not already_hit
                        entry = add(neighbor, "association", 0.35)
                        if entry is None:
                            continue
                        if is_new:
                            expanded += 1
                            next_nodes.append(neighbor)
                        entry["association_signal"] = float(entry.get("association_signal", 0.0)) + effect
                        entry["association_weight"] = max(
                            float(entry.get("association_weight", 0.0)), abs(effect),
                        )
                        entry["association_paths"].append({
                            "association_id": edge.association_id,
                            "relation": edge.relation_type,
                            "from": edge.source_id, "to": edge.target_id,
                            "from_node": node, "neighbor": neighbor,
                            "weight": edge.weight, "effect": effect,
                            "inhibitory": edge.inhibitory,
                            "directed": edge.directed,
                            "hop": _hop + 1,
                            "support_grade": edge.support_grade,
                            "support_factor": factor,
                            "evidence_ids": list(edge.evidence_ids),
                        })
                        if edge.relation_type in {"competes", "competition", "contrast"}:
                            if edge.source_id in hits and edge.target_id in hits:
                                competition_pairs.append((edge.source_id, edge.target_id, abs(edge.weight)))
                current = next_nodes[:seed_limit]
            association_stats["expanded"] = expanded
            association_stats["support_filtered"] = support_filtered
            layers["association"] = {
                "status": "completed", "elapsed_ms": 0.0,
                "candidates": expanded,
                "hub_cap": hub_cap, "hub_suppressed": association_stats["hub_suppressed"],
                "negative_skipped": association_stats["negative_skipped"],
                "support_filtered": support_filtered,
            }
            trace["association_edges"] = len(seen_edges)
            trace["association_stats"] = association_stats
            trace["graph"] = {
                "nodes": graph.node_count, "edges": graph.edge_count,
                "rebuilt": rebuilt, "seed_miss": seed_miss,
                "generation": list(self._graph_signature or ()),
            }

        for disabled in ("archive", "kb", "skills", "affective", "contextual", "prospective", "structural", "repair"):
            layers.setdefault(disabled, {
                "status": "disabled", "elapsed_ms": 0.0, "candidates": 0,
            })

        trace["matched_before_cap"] = len(hits)

        def session_of(memory_id: str) -> str:
            row = self._store.read_one(
                "SELECT se.session_id FROM evidence_links el "
                "JOIN source_events se ON se.event_id=el.event_id "
                "WHERE el.memory_id=? ORDER BY el.created_at LIMIT 1",
                (memory_id,),
            )
            return str(row[0]) if row else ""

        session_cap = int(spec.get("session_cap", 0) or 0)
        if session_cap > 0:
            counts: dict[str, int] = {}
            kept: dict[str, dict[str, Any]] = {}
            excluded_sessions: list[str] = []
            for memory_id, entry in hits.items():
                session = session_of(memory_id)
                if counts.get(session, 0) >= session_cap:
                    excluded_sessions.append(memory_id)
                    continue
                counts[session] = counts.get(session, 0) + 1
                kept[memory_id] = entry
            hits = kept
            trace["session_capped"] = len(excluded_sessions)
            trace["session_excluded_ids"] = excluded_sessions

        weight_defaults = {
            "rrf": 0.55, "activation": 0.10, "utility": 0.10, "recency": 0.10,
            "confidence": 0.10, "association": 0.10, "familiarity": 0.05,
            "storage_strength": 0.05, "reinforcement": 0.05,
            "novelty": 0.03, "surprise": 0.03, "inhibition": 0.10,
            "affective_salience": 0.04, "state_congruence": 0.03,
            "context_congruence": 0.03, "goal_congruence": 0.03,
        }
        weights = {**weight_defaults, **dict(spec.get("weights") or {})}
        max_rrf = max((float(entry["score"]) for entry in hits.values()), default=1.0) or 1.0
        for entry in hits.values():
            event_time = _optional_time(entry.get("event_time"))
            recency = (
                1.0 / (1.0 + max(0.0, (now - event_time).total_seconds() / 86400.0))
                if event_time is not None else 0.5
            )
            relevance = max(0.0, min(1.0, max(entry["raw"].values(), default=0.0)))
            salience = float(entry.get("confidence") or 0.5)
            access = self._store.read_one(
                "SELECT d.activation, a.utility, a.familiarity, a.inhibition, "
                "d.storage_strength, d.reinforcement "
                "FROM memory_access a LEFT JOIN memory_dynamics d ON d.memory_id=a.memory_id "
                "WHERE a.memory_id=?",
                (entry["memory_id"],),
            )
            activation = float(access[0] or 0.0) if access else 0.0
            utility = float(access[1] or 0.0) if access else 0.0
            familiarity = float(access[2] or 0.0) if access else 0.0
            inhibition = float(access[3] or 0.0) if access else 0.0
            storage_strength = float(access[4] or 0.0) if access else 0.0
            reinforcement = float(access[5] or 0.0) if access else 0.0
            prediction = self._store.read_one(
                "SELECT novelty, surprise FROM memory_predictions WHERE memory_id=?",
                (entry["memory_id"],),
            )
            novelty = float(prediction[0] or 0.0) if prediction else 0.0
            surprise = float(prediction[1] or 0.0) if prediction else 0.0
            affect = self._store.read_one(
                "SELECT valence, arousal, confidence FROM memory_affect WHERE memory_id=?",
                (entry["memory_id"],),
            )
            affective_salience = (
                abs(float(affect[0] or 0.0)) * float(affect[1] or 0.0) * float(affect[2] or 1.0)
                if affect else 0.0
            )
            context_row = self._store.read_one(
                "SELECT encoding_context, state_json, goals_json, tasks_json "
                "FROM memory_context WHERE memory_id=?",
                (entry["memory_id"],),
            )

            def overlap(value: Any) -> float:
                words = set(_terms(str(value or "")))
                return len(set(cue_tokens) & words) / max(1, len(set(cue_tokens)))

            state_congruence = overlap(context_row[1]) if context_row else 0.0
            context_congruence = overlap(" ".join(str(context_row[i] or "") for i in (0, 3))) if context_row else 0.0
            goal_congruence = overlap(context_row[2]) if context_row else 0.0
            signals = {
                "rrf": float(entry["score"]) / max_rrf,
                "activation": activation,
                "utility": utility,
                "recency": recency,
                "confidence": float(entry.get("confidence") or 0.5),
                "association": max(-1.0, min(1.0, float(entry.get("association_signal", 0.0)))),
                "familiarity": familiarity,
                "storage_strength": storage_strength,
                "reinforcement": reinforcement,
                "novelty": novelty,
                "surprise": surprise,
                "affective_salience": affective_salience,
                "state_congruence": state_congruence,
                "context_congruence": context_congruence,
                "goal_congruence": goal_congruence,
                "inhibition": inhibition,
            }
            entry["signals"] = signals
            entry["baseline"] = recency * relevance * salience
            entry["base_final"] = (
                weights["rrf"] * signals["rrf"]
                + weights["activation"] * activation
                + weights["utility"] * utility
                + weights["recency"] * recency
                + weights["confidence"] * signals["confidence"]
                + weights["association"] * signals["association"]
                + weights["familiarity"] * familiarity
                + weights["storage_strength"] * storage_strength
                + weights["reinforcement"] * reinforcement
                + weights["novelty"] * novelty
                + weights["surprise"] * surprise
                + weights["affective_salience"] * affective_salience
                + weights["state_congruence"] * state_congruence
                + weights["context_congruence"] * context_congruence
                + weights["goal_congruence"] * goal_congruence
                - weights["inhibition"] * inhibition
            )
            entry["final_score"] = entry["base_final"]

        competition_penalty = float(spec.get("competition_penalty", 0.0) or 0.0)
        for source, target, weight in competition_pairs:
            if competition_penalty <= 0:
                break
            left, right = hits.get(source), hits.get(target)
            if left is None or right is None:
                continue
            loser = left if left["final_score"] < right["final_score"] else right
            loser["final_score"] -= competition_penalty * weight
            loser.setdefault("competition", []).append({"with": source if loser is right else target, "weight": weight})

        trace["rerank"] = self._rerank_candidates(
            hits, query_text, spec, session_id=session_id,
        )

        ranked = sorted(
            hits.values(), key=lambda item: (-item["final_score"], item["content"], item["memory_id"])
        )
        kept: dict[str, dict[str, Any]] = {}
        candidate_trace: list[dict[str, Any]] = []
        max_per_kind = int(spec.get("max_per_kind", 0) or 0)
        kind_counts: dict[str, int] = {}
        for entry in ranked:
            key = re.sub(r"[^a-z0-9]+", " ", entry["content"].lower()).strip()
            dropped = key in kept
            kind = str(entry.get("kind") or "unknown")
            if not dropped and max_per_kind > 0 and kind_counts.get(kind, 0) >= max_per_kind:
                dropped = True
                drop_reason = "kind_cap"
            else:
                drop_reason = "duplicate_content"
            trace_item = {
                "memory_id": entry["memory_id"], "paths": list(entry["paths"]),
                "path_ranks": dict(entry["path_ranks"]), "rrf": entry["score"],
                "signals": dict(entry["signals"]), "final": round(entry["final_score"], 6),
                "base_final": round(float(entry.get("base_final", entry["final_score"])), 6),
                "rerank": dict(entry.get("rerank") or {}),
                "baseline": round(entry["baseline"], 6), "kept": not dropped,
                "evidence_ids": [link["event_id"] for link in (self.get_memory(entry["memory_id"]) or {}).get("evidence", [])],
            }
            if dropped:
                trace_item["dropped"] = drop_reason
            else:
                kind_counts[kind] = kind_counts.get(kind, 0) + 1
                kept[entry["memory_id"]] = entry
            candidate_trace.append(trace_item)
        trace["candidate_trace"] = candidate_trace
        trace["baseline_order"] = [
            item["memory_id"]
            for item in sorted(
                hits.values(), key=lambda item: (-item["baseline"], item["memory_id"])
            )
        ]
        trace["competition_pairs"] = len(competition_pairs)
        return sorted(
            kept.values(), key=lambda item: (-item["final_score"], item["content"], item["memory_id"])
        )[: max(1, int(limit))]

    def _rerank_candidates(
        self,
        hits: dict[str, dict[str, Any]],
        query: str,
        spec: Mapping[str, Any],
        *,
        session_id: str = "",
    ) -> dict[str, Any]:
        """Bounded model judgment inside the weight matrix.

        The reranker may only reorder candidates the evidence layer already
        produced. It never adds a memory, never removes one, and any failure
        leaves the fused order untouched with a visible diagnostic.
        """
        backend_name = str(spec.get("rerank") or self._config.rerank_backend or "").strip()
        trace: dict[str, Any] = {
            "status": "disabled", "backend": backend_name, "judged": [],
            "weight": float(self._config.rerank_weight), "candidates": 0,
            "calls": 0, "elapsed_ms": 0.0, "applied": 0,
            "policy_version": str(self._config.rerank_policy_version),
        }
        if not backend_name:
            return trace
        if len(hits) < 2:
            trace["status"] = "skipped"
            trace["reason"] = "fewer than two candidates"
            return trace

        max_candidates = max(
            1, int(spec.get("rerank_candidates") or self._config.rerank_candidates or 8)
        )
        weight = float(spec.get("rerank_weight", self._config.rerank_weight) or 0.0)
        timeout = float(spec.get("rerank_timeout") or self._config.rerank_timeout or 3.0)
        floor = float(
            spec.get("rerank_min_confidence", self._config.rerank_min_confidence) or 0.0
        )
        trace["weight"] = weight
        ordered = sorted(
            hits.values(),
            key=lambda item: (-item["final_score"], item["content"], item["memory_id"]),
        )[:max_candidates]

        questions: list[DecisionQuestion] = []
        for entry in ordered:
            content = " ".join(str(entry.get("content") or "").split())[:280]
            if not content:
                continue
            questions.append(DecisionQuestion(
                f"cand_{entry['memory_id']}", "noul",
                f"The memory is directly relevant to the request. Memory: {content}",
                true_hint="It answers or constrains the request.",
                false_hint="It is on a different topic or too general to use.",
            ))
        if not questions:
            trace["status"] = "skipped"
            trace["reason"] = "no candidate text to judge"
            return trace

        started = time.perf_counter()
        result = self._decisions.decide(
            "recall.rerank", query, tuple(questions),
            session_id=session_id, source="recall",
            route=RoutePolicy(
                backend=backend_name, fallback="", timeout=timeout, max_calls=1,
                policy_version=str(self._config.rerank_policy_version),
            ),
        )
        trace["calls"] = int(result.calls or 0)
        trace["model_id"] = result.model_id
        trace["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        trace["candidates"] = len(questions)
        if result.status is Status.FAILED:
            trace["status"] = "failed"
            trace["reason"] = (
                result.diagnostics[0].message if result.diagnostics else "rerank backend failed"
            )
            return trace

        for entry in hits.values():
            entry.setdefault("rerank", {"judged": False, "signal": 0.0})
        applied = 0
        for question in questions:
            memory_id = question.name[len("cand_"):]
            entry = hits.get(memory_id)
            if entry is None:
                continue
            answer = result.answers.get(question.name) or {}
            probabilities = answer.get("probabilities") or {}
            p_true = probabilities.get("true")
            if p_true is None and answer.get("value") is not None:
                p_true = 1.0 if answer.get("value") else 0.0
            confidence = float(answer.get("confidence") or 0.0)
            if answer.get("abstained") or p_true is None or confidence < floor:
                entry["rerank"] = {
                    "judged": False, "signal": 0.0,
                    "abstained": bool(answer.get("abstained")),
                    "confidence": round(confidence, 4),
                }
                continue
            signal = max(-1.0, min(1.0, 2.0 * float(p_true) - 1.0))
            entry["rerank"] = {
                "judged": True, "p": round(float(p_true), 4),
                "signal": round(signal, 4), "confidence": round(confidence, 4),
            }
            entry["final_score"] = float(entry.get("final_score") or 0.0) + weight * signal
            applied += 1
            trace["judged"].append({
                "memory_id": memory_id, "p": round(float(p_true), 4),
                "confidence": round(confidence, 4), "signal": round(signal, 4),
            })
        trace["applied"] = applied
        trace["status"] = "applied" if applied else "abstained"
        return trace

    def recall(
        self, query: str, *, limit: int = 8, budget_tokens: int = 1600,
        filters: Mapping[str, Any] | None = None, deadline_ms: float | None = None,
        session_id: str = "", turn: int | None = None, source: str = "python",
        record_injection: bool = True,
    ) -> RecallResult:
        """Fuse candidates, assemble the labelled band and record the injection."""
        self._ensure_open()
        started = time.perf_counter()
        trace: dict[str, Any] = {}
        candidates = self.retrieve_candidates(
            query, limit=max(limit * 4, 20), filters=filters,
            deadline_ms=deadline_ms, trace=trace, session_id=session_id,
        )
        matched = int(trace.get("matched_before_cap", len(candidates)))
        external = list(trace.get("external_candidates") or [])
        if not candidates and not external:
            early_trace = tuple(
                {"layer": name, **dict(info)} for name, info in (trace.get("layers") or {}).items()
            )
            early_degraded = [
                f"{name}:{info.get('status')}"
                for name, info in (trace.get("layers") or {}).items()
                if info.get("status") in {"timed_out", "failed", "skipped_deadline", "unavailable"}
            ]
            diagnostic = Diagnostic(
                "recall.degraded" if early_degraded else "recall.empty",
                "no candidate matched; a requested layer was unavailable"
                if early_degraded else "no candidate matched the query in the enabled paths",
                Severity.WARNING if early_degraded else Severity.INFO,
                {"query_length": len(query or ""), "filters": _json_safe(filters or {}),
                 "layers": early_degraded},
            )
            self._diagnostics.emit(diagnostic)
            injection_id = None
            if record_injection and session_id:
                injection_id = self.record_injection(
                    session_id=session_id, turn=turn, source=source,
                    status="degraded" if early_degraded else "empty", sections={},
                    token_count=0, degraded=early_degraded,
                    envelope={"matched_count": 0, "included_count": 0},
                )
            return RecallResult(
                operation="recall", status=Status.DEGRADED if early_degraded else Status.EMPTY,
                diagnostics=(diagnostic,), budget_tokens=budget_tokens,
                layer_trace=early_trace, degraded_layers=tuple(early_degraded),
                injection_id=injection_id,
                rerank_trace={"status": "skipped", "reason": "no candidates"},
            )

        max_chars = max(20, int(budget_tokens) * 4)
        selected: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        selected_external: list[dict[str, Any]] = []
        chars = 0
        minimum_budget: int | None = None
        for item in candidates:
            line = f"[{', '.join(item['paths'])}] {item['content']}"
            if len(selected) >= max(1, int(limit)) or (selected and chars + len(line) + 1 > max_chars):
                excluded.append(item)
                continue
            if not selected and len(line) > max_chars:
                minimum_budget = (len(line) + 3) // 4
                excluded.append(item)
                continue
            selected.append(item)
            chars += len(line) + 1

        for item in external:
            line = f"[kb] {item.get('title', '')}: {item.get('snippet', '')}"
            if chars + len(line) + 1 > max_chars:
                break
            selected_external.append(item)
            chars += len(line) + 1

        diagnostics: list[Diagnostic] = []
        if minimum_budget is not None and not selected:
            diagnostics.append(Diagnostic(
                "recall.budget_too_small",
                "the smallest result does not fit the token budget",
                Severity.WARNING,
                {"minimum_budget": minimum_budget, "budget_tokens": budget_tokens},
            ))
        degraded: list[str] = []
        if self._embedder is None and str(query or "").strip():
            degraded.append("semantic")
        for name, info in (trace.get("layers") or {}).items():
            state = info.get("status")
            if state in {"timed_out", "failed", "skipped_deadline", "unavailable"}:
                degraded.append(f"{name}:{state}")
        rerank_trace = dict(trace.get("rerank") or {})
        if rerank_trace.get("status") == "failed":
            degraded.append("rerank:failed")
            diagnostics.append(Diagnostic(
                "recall.rerank_degraded",
                "the reranker did not answer; the fused order was used unchanged",
                Severity.WARNING,
                {"backend": rerank_trace.get("backend"), "reason": rerank_trace.get("reason")},
            ))
        status = (
            Status.DEGRADED
            if (minimum_budget is not None and not selected) or degraded
            else Status.OK
        )
        layer_trace = tuple(
            {"layer": name, **dict(info)} for name, info in (trace.get("layers") or {}).items()
        )
        baseline_order = tuple(trace.get("baseline_order") or ())
        candidate_trace = tuple(trace.get("candidate_trace") or ())
        selected_paths = sorted({path for item in selected for path in item["paths"]})
        if selected_external:
            selected_paths.append("kb")
        external_refs = tuple({
            "ref": item.get("ref"), "title": item.get("title"), "path": item.get("path"),
            "snippet": item.get("snippet"), "score": item.get("score"),
        } for item in selected_external)
        excluded_refs = tuple(
            {"memory_id": item["memory_id"], "title": item["content"][:80]}
            for item in excluded[:10]
        ) + tuple(
            {"memory_id": memory_id, "title": ""}
            for memory_id in (trace.get("session_excluded_ids") or [])[:10]
        )
        excluded_count = max(len(excluded), matched - len(selected))

        def memory_line(item: dict[str, Any]) -> str:
            labels = list(item["paths"])
            if item.get("kind"):
                labels.append(f"kind={item['kind']}")
            if item.get("event_time"):
                labels.append(str(item["event_time"])[:10])
            if item.get("confidence") is not None:
                labels.append(f"conf={float(item['confidence']):.2f}")
            return f"[{'; '.join(labels)}] {item['content']}"

        memory_lines = [memory_line(item) for item in selected]
        external_lines = [f"[kb] {item.get('title', '')}: {item.get('snippet', '')}" for item in selected_external]
        frame = self.get_working_frame(session_id, query=query) if session_id else WorkingFrame("")
        context, sections, token_count = assemble_band(
            self._store, session_id=session_id, frame=frame,
            memory_lines=memory_lines, external_lines=external_lines,
            budget_tokens=budget_tokens,
        )
        sections.update({
            "matched_count": matched, "included_count": len(selected),
            "excluded_by_budget": excluded_count, "recall_path": selected_paths,
        })
        envelope = {
            "matched_count": matched, "included_count": len(selected),
            "excluded_by_budget": excluded_count, "minimum_budget": minimum_budget,
            "truncated": excluded_count > 0, "tokens_estimated": token_count,
            "recall_path": selected_paths, "degraded_layers": degraded,
            "rerank": {
                "status": rerank_trace.get("status"),
                "backend": rerank_trace.get("backend"),
                "model_id": rerank_trace.get("model_id"),
                "policy_version": rerank_trace.get("policy_version"),
                "weight": rerank_trace.get("weight"),
                "judged": [
                    item.get("memory_id") for item in (rerank_trace.get("judged") or [])
                ],
            },
        }
        elapsed = (time.perf_counter() - started) * 1000.0
        recall_signal: dict[str, Any] = {
            "session_id": session_id, "turn": turn,
            "memories": [],
        }
        for item in selected:
            memory = self.get_memory(str(item["memory_id"])) or {}
            memory_context = memory.get("context") or {}
            recall_signal["memories"].append({
                "memory_id": item["memory_id"],
                "affect": memory.get("affect"),
                "encoding_context": memory_context.get("encoding_context"),
                "state": memory_context.get("state"),
                "goals": memory_context.get("goals"),
                "session_activation": self.get_session_activation(
                    str(item["memory_id"]), session_id=session_id,
                ) if session_id else None,
                "source": "recalled_material",
            })
        injection_id = None
        if record_injection and session_id:
            injection_id = self.record_injection(
                session_id=session_id, turn=turn, source=source, status=status.value,
                sections=sections, memory_ids=[item["memory_id"] for item in selected],
                external_refs=external_refs, token_count=token_count, elapsed_ms=round(elapsed, 3),
                degraded=degraded, envelope=envelope, count_access=True,
                policy_version="m5.utility.1",
                injection_policy_version=str(rerank_trace.get("policy_version") or ""),
                rerank=rerank_trace,
            )
        return RecallResult(
            operation="recall", status=status,
            diagnostics=tuple(diagnostics), context=context,
            memory_ids=tuple(item["memory_id"] for item in selected),
            elapsed_ms=round(elapsed, 3), budget_tokens=budget_tokens,
            matched_count=matched, included_count=len(selected),
            excluded_by_budget=excluded_count,
            excluded_refs=excluded_refs[:10], minimum_budget=minimum_budget,
            truncated=excluded_count > 0, tokens_estimated=token_count,
            recall_path=tuple(selected_paths), degraded_layers=tuple(degraded),
            layer_trace=layer_trace, candidate_trace=candidate_trace,
            external_refs=external_refs, baseline_order=baseline_order,
            injection_id=injection_id, recall_signal=recall_signal,
            rerank_trace=rerank_trace,
        )

    # -- bounded decisions --------------------------------------------------

    @property
    def decisions(self) -> DecisionService:
        """The deployment's decision service (routing, records, replay)."""
        return self._decisions

    def decisions_status(self) -> dict[str, Any]:
        """What is routed where, without revealing credentials."""
        router = self._decisions.router
        default = RoutePolicy()
        return {
            "backends": sorted(router.backends()),
            "routes": router.routes(),
            "default_backend": router.policy("__no_such_operation__").backend,
            "default_fallback": router.policy("__no_such_operation__").fallback,
            "policy_version": default.policy_version,
            "records_table": "decision_records",
        }

    def configure_decisions(
        self,
        *,
        backends: Mapping[str, Any] | None = None,
        routes: Mapping[str, Any] | None = None,
        default: RoutePolicy | None = None,
    ) -> dict[str, Any]:
        """Register a backend or change routing without reopening the engine."""
        self._ensure_open()
        self._decisions.configure(backends=backends, routes=routes, default=default)
        return self.decisions_status()

    def decide(
        self,
        operation: str,
        stimulus: str,
        questions: Sequence[DecisionQuestion],
        *,
        context: Any = None,
        session_id: str = "",
        turn: int | None = None,
        source: str = "python",
        route: RoutePolicy | None = None,
    ) -> DecisionResult:
        """Run one bounded decision and record it.

        ``context`` may be a :class:`RecallResult` (the recalled band becomes the
        supplied evidence) or a sequence of ``{"id", "text", ...}`` mappings.
        """
        self._ensure_open()
        return self._decisions.decide(
            operation, stimulus, questions,
            context=self._decision_context(context),
            session_id=session_id, turn=turn, source=source, route=route,
        )

    def decision_records(
        self, *, operation: str | None = None, limit: int = 50,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return self._decisions.records(operation=operation, limit=limit)

    def replay_decision(self, decision_id: str) -> DecisionResult:
        """Reconstruct a decision from its record; never calls a backend."""
        self._ensure_open()
        result = self._decisions.replay(decision_id)
        diagnostic = result.diagnostics[0] if result.diagnostics else None
        if diagnostic is not None:
            self._diagnostics.emit(diagnostic)
        return result

    def apply_decision(
        self,
        decision_id: str,
        *,
        memory_id: str = "",
        content: str = "",
        replacement_memory_id: str = "",
        actor_kind: str = "user",
        provenance_class: str = "stated",
        independent_roots: int = 1,
        incoming_at: str = "",
        current_at: str = "",
        threshold: float = 0.6,
        policy_version: str = "m6.revision.1",
    ) -> DecisionApplication:
        """Apply the policy binding for a recorded decision.

        The decision stays an input: this method computes the transition,
        records a stable digest, and performs only the memory mutation the
        policy named. It never selects a host or robot action.
        """
        self._ensure_open()
        record = self._decisions.get(decision_id)
        if record is None:
            diagnostic = Diagnostic(
                "decision.unknown_record", "cannot apply an unknown decision",
                Severity.ERROR, {"decision_id": decision_id},
            )
            self._diagnostics.emit(diagnostic)
            return DecisionApplication(
                operation="apply_decision", status=Status.FAILED,
                diagnostics=(diagnostic,), decision_id=decision_id,
            )
        answers = {
            name: DecisionAnswer.from_dict(answer)
            for name, answer in (record.get("answers") or {}).items()
        }
        operation = str(record.get("operation") or "")
        try:
            if operation in {"memory.retain", "retention"}:
                transition = decide_retention(answers["retain"], threshold=threshold)
            elif operation in {"memory.revise", "memory.supersede", "revision"}:
                transition = decide_revision(
                    contradiction=answers["contradiction"],
                    supersedes=answers["supersedes"],
                    actor_kind=actor_kind, provenance_class=provenance_class,
                    independent_roots=independent_roots,
                    incoming_at=incoming_at, current_at=current_at,
                    threshold=threshold,
                )
            else:
                diagnostic = Diagnostic(
                    "decision.no_policy_binding",
                    "this operation has no memory-policy binding; the caller owns the outcome",
                    Severity.WARNING, {"decision_id": decision_id, "operation": operation},
                )
                self._diagnostics.emit(diagnostic)
                return DecisionApplication(
                    operation="apply_decision", status=Status.UNSUPPORTED,
                    diagnostics=(diagnostic,), decision_id=decision_id,
                )
        except KeyError as exc:
            diagnostic = Diagnostic(
                "decision.missing_answer",
                "the recorded decision lacks an answer the policy binding needs",
                Severity.ERROR, {"decision_id": decision_id, "answer": str(exc)},
            )
            self._diagnostics.emit(diagnostic)
            return DecisionApplication(
                operation="apply_decision", status=Status.FAILED,
                diagnostics=(diagnostic,), decision_id=decision_id,
            )

        digest = decision_digest(record, transition)
        previous = str(record.get("applied_digest") or "")
        if previous:
            if previous == digest:
                return DecisionApplication(
                    operation="apply_decision", status=Status.OK,
                    diagnostics=(Diagnostic(
                        "decision.replayed",
                        "the same decision and policy already produced this outcome",
                        Severity.INFO, {"decision_id": decision_id, "digest": digest},
                    ),),
                    decision_id=decision_id, action=transition.action,
                    reason=transition.reason, digest=digest,
                    policy_version=transition.policy_version, replayed=True,
                    transition=transition.to_dict(),
                )
            diagnostic = Diagnostic(
                "decision.already_applied",
                "this decision was already applied with a different outcome",
                Severity.ERROR,
                {"decision_id": decision_id, "applied_digest": previous, "digest": digest},
            )
            self._diagnostics.emit(diagnostic)
            return DecisionApplication(
                operation="apply_decision", status=Status.FAILED,
                diagnostics=(diagnostic,), decision_id=decision_id,
                action=transition.action, digest=digest,
            )

        mutation: dict[str, Any] = {}
        status = Status.OK
        diagnostics: list[Diagnostic] = []
        try:
            if transition.action == "supersede":
                if not memory_id or not replacement_memory_id:
                    raise ShikoError(
                        "supersede needs the old and replacement memory ids",
                        detail={"memory_id": memory_id,
                                "replacement_memory_id": replacement_memory_id},
                    )
                outcome = self.supersede_memory(
                    memory_id, replacement_memory_id, policy_version=policy_version,
                    reason=transition.reason,
                )
                mutation = {
                    "memory_id": memory_id,
                    "replacement_memory_id": replacement_memory_id,
                    "status": (outcome.get("old") or {}).get("status"),
                }
            elif transition.action == "revise":
                if not memory_id or not content:
                    raise ShikoError(
                        "revise needs a memory id and content",
                        detail={"memory_id": memory_id},
                    )
                outcome = self.revise_memory(
                    memory_id, content, policy_version=policy_version,
                )
                revision = (outcome.get("appended_revision") or {}).get("revision")
                mutation = {"memory_id": memory_id, "revision": revision}
            elif transition.action == "keep_both" and memory_id:
                mutation = {"memory_id": memory_id, "status": "active", "conflict": True}
        except ShikoError as exc:
            diagnostic = Diagnostic(
                "decision.mutation_failed", str(exc), Severity.ERROR,
                {"decision_id": decision_id, "action": transition.action},
            )
            diagnostics.append(diagnostic)
            self._diagnostics.emit(diagnostic)
            status = Status.FAILED
        else:
            if transition.action == "abstain":
                diagnostics.append(Diagnostic(
                    "decision.unresolved",
                    "the decision abstained; the transition remains inspectable and open",
                    Severity.WARNING, {"decision_id": decision_id},
                ))
            self._decisions.mark_applied(
                decision_id, action=transition.action, digest=digest,
            )
        return DecisionApplication(
            operation="apply_decision", status=status, diagnostics=tuple(diagnostics),
            decision_id=decision_id, action=transition.action, reason=transition.reason,
            digest=digest, policy_version=transition.policy_version,
            memory_id=memory_id, revision=mutation.get("revision"),
            replayed=False, transition=transition.to_dict(), mutation=mutation,
        )

    # -- epistemic agenda ---------------------------------------------------

    def record_anomaly(
        self, kind: str, summary: str, *, trigger_type: str = "",
        trigger_ref: str = "", scope: str = "", session_id: str = "",
        detail: Mapping[str, Any] | None = None, severity: float = 0.5,
        novelty: float = 0.5, premise: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Record a detected mismatch; a repeat merges into the existing row."""
        self._ensure_open()
        draft = AnomalyDraft(
            kind=kind, summary=summary, trigger_type=trigger_type,
            trigger_ref=trigger_ref, scope=scope, session_id=session_id,
            detail=dict(detail or {}), severity=severity, novelty=novelty,
            premise=tuple(premise),
        )
        return record_anomaly_record(self._store, self.owner_id, draft)

    def anomalies(
        self, *, status: str | None = None, limit: int = 50,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return list_anomalies(self._store, status=status, limit=limit)

    def get_anomaly(self, anomaly_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_anomaly_record(self._store, anomaly_id)

    def questions(
        self, *, status: str | None = None, scope: str | None = None, limit: int = 50,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return list_questions(self._store, status=status, scope=scope, limit=limit)

    def get_question(self, question_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_question_record(self._store, question_id)

    def update_question_status(
        self, question_id: str, status: str, *, resolution_ref: str | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_open()
        return set_question_status(
            self._store, question_id, status, resolution_ref=resolution_ref,
        )

    def triage_anomalies(
        self, *, limit: int = 50, backend: str = "",
    ) -> list[dict[str, Any]]:
        """Apply the bounded triage decision to every new anomaly.

        The deterministic policy is the fallback. When a backend is named, it
        may ignore, keep, ask or hand the signal over; an abstention leaves the
        deterministic outcome in place and is recorded as abstained.
        """
        self._ensure_open()
        results: list[dict[str, Any]] = []
        for anomaly in list_anomalies(self._store, status="new", limit=limit):
            results.append(self._triage_anomaly(anomaly, backend=backend))
        return results

    def _triage_anomaly(self, anomaly: Mapping[str, Any], *, backend: str = "") -> dict[str, Any]:
        decision = decide_triage(anomaly)
        model_id = ""
        abstained = False
        if backend:
            judged, model_id, model_abstained = self._decide_triage_with_model(
                anomaly, backend=backend,
            )
            abstained = model_abstained
            if judged is not None:
                decision = judged
        question_id = ""
        links = [("memory", item) for item in anomaly.get("premise") or []]
        trigger_type = str(anomaly.get("trigger_type") or "")
        trigger_ref = str(anomaly.get("trigger_ref") or "")
        if trigger_type and trigger_ref and (trigger_type, trigger_ref) not in links:
            links.append((trigger_type, trigger_ref))
        if decision.outcome in {"ask", "investigate"}:
            question = promote_question(
                self._store, anomaly,
                text=self._question_text(anomaly),
                kind=self._question_kind(anomaly),
                scope=str(anomaly.get("scope") or ""),
                priority=float(anomaly.get("severity") or 0.5),
                uncertainty=float(anomaly.get("novelty") or 0.5),
                expected_gain=float(anomaly.get("severity") or 0.5),
                cost_cap={"max_queries": 0, "max_fetches": 0, "max_seconds": 0},
                allowed_tools=(),
                links=links,
                policy_version=decision.policy_version,
            )
            question_id = str(question.get("question_id") or "")
            set_anomaly_status(self._store, str(anomaly["anomaly_id"]), "promoted")
        elif decision.outcome == "ignore":
            set_anomaly_status(self._store, str(anomaly["anomaly_id"]), "ignored")
        else:
            set_anomaly_status(self._store, str(anomaly["anomaly_id"]), "triaged")
        return {
            "anomaly_id": anomaly.get("anomaly_id"), "kind": anomaly.get("kind"),
            "outcome": decision.outcome, "reason": decision.reason,
            "confidence": decision.confidence, "abstained": abstained,
            "model_id": model_id, "policy_version": decision.policy_version,
            "question_id": question_id,
        }

    def _decide_triage_with_model(
        self, anomaly: Mapping[str, Any], *, backend: str,
    ) -> tuple[TriageDecision | None, str, bool]:
        questions = (
            DecisionQuestion(
                "worth_asking", "noul",
                "This unresolved signal is worth interrupting the user about.",
                true_hint="The ambiguity blocks or changes a near-term answer.",
                false_hint="It can wait, or it is noise.",
            ),
            DecisionQuestion(
                "action", "choice", "What should happen to this signal?",
                options=("ignore", "keep", "ask", "investigate"),
            ),
        )
        result = self._decisions.decide(
            "anomaly.triage", str(anomaly.get("summary") or ""), questions,
            route=RoutePolicy(
                backend=backend, fallback="", timeout=20.0,
                policy_version=TRIAGE_POLICY,
            ),
        )
        if result.status is Status.FAILED:
            return None, "", False
        action = result.answers.get("action") or {}
        if action.get("abstained") or action.get("value") not in {
            "ignore", "keep", "ask", "investigate",
        }:
            return None, result.model_id, True
        return (
            TriageDecision(
                outcome=str(action["value"]),
                reason=f"model triage ({result.model_id})",
                confidence=float(action.get("confidence") or 0.0),
                policy_version=TRIAGE_POLICY,
                abstained=False,
                model_id=result.model_id,
            ),
            result.model_id,
            False,
        )

    @staticmethod
    def _question_kind(anomaly: Mapping[str, Any]) -> str:
        return {
            "contradiction": "conflict_resolution",
            "missing_profile_attribute": "missing_attribute",
            "unresolved_reference": "clarification",
        }.get(str(anomaly.get("kind") or ""), "verification")

    @staticmethod
    def _question_text(anomaly: Mapping[str, Any]) -> str:
        kind = str(anomaly.get("kind") or "")
        if kind == "contradiction":
            return "Two stored memories disagree. Which one is current?"
        if kind == "missing_profile_attribute":
            attribute = (anomaly.get("detail") or {}).get("attribute", "")
            return f"What is the missing profile attribute '{attribute}'?"
        return str(anomaly.get("summary") or "An unresolved signal needs triage.")

    def detect_profile_gaps(
        self, profile_id: str, *, required: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Turn missing required profile attributes into scoped questions."""
        self._ensure_open()
        results = detect_profile_gaps_record(self, profile_id, required)
        # Opening or retiring a gap changes curiosity; refresh the mirror so the
        # question priority and the contributing predictions agree immediately.
        refresh_curiosity_record(self, limit=200)
        return results

    def metamemory(self) -> dict[str, Any]:
        """Coverage, recall difficulty, gaps and open work in one view."""
        self._ensure_open()
        return metamemory_snapshot(self)

    def curiosity(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """Open questions ranked by expected value, with fresh estimates."""
        self._ensure_open()
        return curiosity_ranking(self, limit=limit)

    def refresh_curiosity(self, *, limit: int = 500) -> dict[str, Any]:
        """Re-score open questions and clear resolved prediction mirrors."""
        self._ensure_open()
        return refresh_curiosity_record(self, limit=limit)

    def rebuild_profile(
        self, profile_id: str, *, required: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Regenerate a profile from canonical memberships; optionally check gaps."""
        self._ensure_open()
        rebuilt = rebuild_profile_record(self._store, self.owner_id, profile_id)
        if rebuilt and required:
            rebuilt["gaps"] = detect_profile_gaps_record(self, profile_id, required)
        return rebuilt

    def profile_gaps(
        self, *, profile_id: str | None = None, status: str | None = "open",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return list_gaps(self._store, profile_id=profile_id, status=status, limit=limit)

    def profile_gap_signals(self, profile_id: str) -> list[str]:
        self._ensure_open()
        return gap_signals(self, profile_id)

    def set_self_entity(self, profile_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return set_self_entity_record(self._store, self.owner_id, profile_id)

    def self_entity(self) -> dict[str, Any] | None:
        self._ensure_open()
        return self_profile(self._store, self.owner_id)

    # -- consolidation ------------------------------------------------------

    def consolidate(
        self, *, quorum: int = 3, ttl_hours: float = 24.0, limit: int = 500,
    ) -> dict[str, Any]:
        """Group closed episodes, maintain the candidate pool, induce at quorum."""
        self._ensure_open()
        episodes = [
            item for item in self.episodes(limit=limit)
            if item.get("status") in {"completed", "failed"}
        ]
        for episode in episodes:
            upsert_candidate(
                self._store, self.owner_id, episode, ttl_hours=ttl_hours,
            )
        expired = expire_candidates(self._store, self.owner_id)
        induced: list[dict[str, Any]] = []
        updated: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for candidate in consolidation_candidates_record(
            self._store, self.owner_id, status="waiting", limit=limit,
        ):
            if int(candidate["distinct_episodes"]) < int(quorum):
                continue
            result = self._induce_consolidation(candidate, quorum=quorum)
            if result.get("record") is None:
                skipped.append(result)
            elif result.get("created"):
                induced.append(result)
            else:
                updated.append(result)
        return {
            "episodes": len(episodes), "expired": expired,
            "induced": induced, "updated": updated, "skipped": skipped,
            "status": "ok" if not skipped else "partial",
        }

    def _memory_text(self, memory_id: str) -> str:
        memory = self.get_memory(memory_id) or {}
        revisions = memory.get("revisions") or []
        current = next(
            (item for item in revisions
             if str(item.get("revision")) == str(memory.get("current_revision"))),
            revisions[-1] if revisions else {},
        )
        return str(current.get("content") or "")

    def _induce_consolidation(
        self, candidate: Mapping[str, Any], *, quorum: int = 3,
    ) -> dict[str, Any]:
        episodes = [
            item for item in (
                self.get_episode(str(episode_id))
                for episode_id in candidate.get("episode_ids") or ()
            ) if item
        ]
        parents: list[str] = []
        events: list[str] = []
        for episode in episodes:
            for row in self._store.read(
                "SELECT memory_id FROM episode_memories WHERE episode_id=?",
                (episode["episode_id"],),
            ):
                if row[0] and row[0] not in parents:
                    parents.append(str(row[0]))
            for step in episode.get("steps") or ():
                event_id = step.get("event_id")
                if event_id and event_id not in events:
                    events.append(str(event_id))
        if not parents:
            return {"status": "skipped", "reason": "no parent memories", "record": None}

        def failed(episode: Mapping[str, Any]) -> bool:
            return episode.get("status") == "failed" or any(
                step.get("outcome") == "failure" for step in episode.get("steps") or ()
            )

        failures = [item for item in episodes if failed(item)]
        exceptions = [
            {
                "episode_id": item["episode_id"], "title": item.get("title"),
                "reason": "successful exception",
            }
            for item in episodes if not failed(item)
        ]
        actions: list[str] = []
        for episode in failures:
            for step in episode.get("steps") or ():
                content = str(step.get("content") or "").strip()
                if step.get("role") == "action" and content and content not in actions:
                    actions.append(content)
        label = str(candidate.get("label") or "")
        content = (
            f"When {label}: "
            + ("; ".join(actions[:4]) if actions else "handle the failure")
            + f". Seen in {len(failures)} distinct failing episodes."
        )
        if exceptions:
            titles = ", ".join(str(item.get("title")) for item in exceptions[:3])
            content += f" Exception: {titles} succeeded."

        generalization = max(0.0, min(
            1.0,
            min(1.0, 0.4 + 0.2 * len(failures)) * (1.0 - 0.15 * len(exceptions)),
        ))
        source_length = sum(len(self._memory_text(item)) for item in parents)
        compression = max(0.0, min(1.0, 1.0 - len(content) / max(1, source_length)))
        kind = "procedural" if failures else "reflection"

        existing_row = self._store.read_one(
            "SELECT record_id FROM consolidation_records "
            "WHERE owner_id=? AND signature=? AND kind=?",
            (self.owner_id, candidate["signature"], candidate["kind"]),
        )
        created = existing_row is None
        if created:
            memory = self.derive_memory(
                parents, content=content, kind=kind, method="consolidation",
                policy_version=CONSOLIDATION_POLICY,
            )
            memory_id = str(memory["memory_id"])
        else:
            existing = get_consolidation_record(self._store, str(existing_row[0])) or {}
            memory_id = str(existing.get("memory_id") or "")
            if memory_id:
                self.revise_memory(memory_id, content, policy_version=CONSOLIDATION_POLICY)
                # A new parent joins the derivation: inherit its evidence roots
                # without rewriting the memory's own history.
                known = set(existing.get("parent_memory_ids") or [])
                for parent in parents:
                    if parent in known:
                        continue
                    for event_id, root in self._store.read(
                        "SELECT event_id, independence_root FROM evidence_links "
                        "WHERE memory_id=? ORDER BY created_at", (parent,),
                    ):
                        try:
                            self.attach_evidence(
                                memory_id, str(event_id), role="derives",
                                independence_root=str(root),
                            )
                        except RecordError:
                            continue

        record = save_consolidation_record(
            self._store, self.owner_id,
            signature=str(candidate["signature"]), label=label,
            kind=str(candidate["kind"]), memory_id=memory_id,
            parent_memory_ids=parents, parent_event_ids=events,
            source_episode_ids=list(candidate.get("episode_ids") or ()),
            exceptions=exceptions, generalization_confidence=generalization,
            compression=compression,
        )
        with self._store.transaction() as conn:
            conn.execute(
                "UPDATE consolidation_candidates SET status='induced', updated_at=? "
                "WHERE candidate_id=?",
                (_utc_iso(), candidate["candidate_id"]),
            )
        record["created"] = created
        return {
            "status": "induced" if created else "updated",
            "record": record, "created": created, "reason": "",
        }

    def consolidation_candidates(
        self, *, status: str | None = None, limit: int = 100,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return consolidation_candidates_record(
            self._store, self.owner_id, status=status, limit=limit,
        )

    def consolidation_records(
        self, *, status: str | None = None, limit: int = 100,
    ) -> list[dict[str, Any]]:
        self._ensure_open()
        return consolidation_records_record(
            self._store, self.owner_id, status=status, limit=limit,
        )

    def get_consolidation_record(self, record_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_consolidation_record(self._store, record_id)

    def get_consolidation_candidate(self, candidate_id: str) -> dict[str, Any] | None:
        self._ensure_open()
        return get_consolidation_candidate(self._store, candidate_id)

    def replay_consolidation(self, record_id: str) -> dict[str, Any] | None:
        """LTP: strengthen a replayed record. Never adds an observation."""
        self._ensure_open()
        record = get_consolidation_record(self._store, record_id)
        if record is None:
            return None
        updated = replay_record(self._store, record_id)
        self.record_memory_event(
            str(record["memory_id"]), "replayed", policy_version=CONSOLIDATION_POLICY,
            detail={"record_id": record_id, "operation": "ltp"},
        )
        return updated

    def decay_consolidation(self, record_id: str) -> dict[str, Any] | None:
        """LTD: weaken an unvisited record. Never deletes evidence."""
        self._ensure_open()
        if get_consolidation_record(self._store, record_id) is None:
            return None
        updated = decay_record(self._store, record_id)
        if updated is not None:
            self.record_memory_event(
                str(updated["memory_id"]), "decayed", policy_version=CONSOLIDATION_POLICY,
                detail={"record_id": record_id, "operation": "ltd"},
            )
        return updated

    def gc_consolidation(
        self, *, max_strength: float = 0.2, older_than_days: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Retire dormant derived records; source evidence is untouched."""
        self._ensure_open()
        cutoff = None
        if older_than_days > 0:
            cutoff = (
                datetime.now(timezone.utc) - timedelta(days=float(older_than_days))
            ).isoformat().replace("+00:00", "Z")
        retired: list[dict[str, Any]] = []
        for record in consolidation_records_record(
            self._store, self.owner_id, status="active", limit=1000,
        ):
            if float(record["strength"]) > float(max_strength):
                continue
            if cutoff is not None and str(record["updated_at"]) >= cutoff:
                continue
            updated = retire_record(self._store, str(record["record_id"]))
            if updated is not None:
                self.record_memory_event(
                    str(updated["memory_id"]), "retired",
                    policy_version=CONSOLIDATION_POLICY,
                    detail={"record_id": record["record_id"], "operation": "gc"},
                )
                retired.append(updated)
        return retired

    def invalidate_dependents(self, memory_id: str, *, reason: str = "parent revised") -> list[dict[str, Any]]:
        """Mark derived records whose parent set includes this memory."""
        self._ensure_open()
        invalidated: list[dict[str, Any]] = []
        for record in records_for_parent(self._store, memory_id):
            updated = invalidate_record(
                self._store, str(record["record_id"]),
                reason=f"{reason}: {memory_id}",
            )
            if updated is not None:
                invalidated.append(updated)
        return invalidated

    def record_outcome(
        self, memory_id: str, *, signal: str, value: float | None = None,
        note: str = "", at: datetime | None = None, session_id: str = "",
        turn: int | None = None, policy_version: str = "m5.utility.1",
    ) -> OutcomeResult:
        """Record an observed exposure, use or outcome without inventing evidence."""
        self._ensure_open()
        if self.get_memory(memory_id) is None:
            diagnostic = Diagnostic(
                "outcome.unknown_memory",
                "outcome feedback references a memory that is not in this store",
                Severity.WARNING,
                {"memory_id": memory_id, "signal": signal},
            )
            self._diagnostics.emit(diagnostic)
            return OutcomeResult(
                operation="record_outcome", status=Status.FAILED,
                diagnostics=(diagnostic,), memory_id=memory_id, recorded=False,
            )
        name = str(signal or "").strip().lower()
        recalled = name in {"exposure", "recalled", "retrieved", "seen"}
        injected = name in {"injection", "injected"}
        used = name in {"used", "use", "success", "successful", "failure", "failed"}
        successful = name in {"success", "successful"}
        failed = name in {"failure", "failed"}
        feedback = {
            "success": "success", "successful": "success",
            "failure": "failure", "failed": "failure",
            "used": "unknown", "use": "unknown", "unknown": "unknown",
            "exposure": None, "recalled": None, "retrieved": None, "seen": None,
            "injection": None, "injected": None,
        }.get(name, "__invalid__")
        if feedback == "__invalid__":
            diagnostic = Diagnostic(
                "outcome.unknown_signal",
                "unrecognised outcome signal; feedback remains unknown",
                Severity.WARNING,
                {"memory_id": memory_id, "signal": signal},
            )
            self._diagnostics.emit(diagnostic)
            return OutcomeResult(
                operation="record_outcome", status=Status.UNSUPPORTED,
                diagnostics=(diagnostic,), memory_id=memory_id, recorded=False,
            )
        access = self.record_memory_access(
            memory_id, recalled=recalled, injected=injected, used=used,
            successful=successful, failed=failed, feedback=feedback, at=at,
            session_id=session_id, turn=turn, policy_version=policy_version,
        )
        self.record_memory_event(
            memory_id, "outcome", at=at, policy_version=policy_version,
            detail={"signal": name, "value": value, "note": note, "session_id": session_id},
        )
        return OutcomeResult(
            operation="record_outcome", status=Status.OK, memory_id=memory_id,
            recorded=True, feedback=feedback or name, counters=access,
        )

    def maintain(self, *, budget_seconds: float = 1.0) -> MaintenanceResult:
        """Idle maintenance arrives in milestone 7."""
        self._ensure_open()
        started = time.monotonic()
        diagnostic = Diagnostic(
            "maintenance.not_implemented",
            "background consolidation arrives in milestone 7",
            Severity.WARNING,
            {"budget_seconds": budget_seconds},
        )
        self._diagnostics.emit(diagnostic)
        return MaintenanceResult(
            operation="maintain",
            status=Status.UNSUPPORTED,
            diagnostics=(diagnostic,),
            elapsed_ms=(time.monotonic() - started) * 1000.0,
        )

    def close(self) -> CloseResult:
        if self._closed:
            return CloseResult(operation="close", status=Status.OK, closed=False)
        self._store.close()
        self._closed = True
        self._diagnostics.emit(
            Diagnostic("engine.closed", "deployment root closed", Severity.INFO, {"root": str(self._root)})
        )
        return CloseResult(operation="close", status=Status.OK, closed=True)

    # -- context manager ----------------------------------------------------

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- internals ----------------------------------------------------------

    def _build_decision_service(self) -> DecisionService:
        """Compose the default backends once per open; routing stays mutable."""
        settings = load_decision_config()
        routes: dict[str, Any] = dict(settings.get("routes") or {})
        routes.update(dict(self._config.decision_routes or {}))
        jev_key = os.environ.get(
            str(settings.get("jev_api_key_env") or "SHIKO_JEV_API_KEY"), ""
        ).strip()
        backends: dict[str, Any] = {
            "deterministic": DeterministicBackend(),
            "jev": JevDecisionBackend(
                url=str(self._config.jev_url or settings.get("jev_url")), api_key=jev_key,
            ),
        }
        completion = backend_from_env()
        if completion is not None:
            backends["generative"] = GenerativeDecisionBackend(backend=completion)
        else:
            backends["generative"] = UnavailableBackend(
                "generative", "no completion backend is configured for this deployment",
            )
        default = RoutePolicy(
            backend=str(
                self._config.decision_default_backend
                or settings.get("default_backend")
                or "deterministic"
            ),
            fallback=str(
                self._config.decision_default_fallback
                or settings.get("default_fallback")
                or "deterministic"
            ),
            timeout=float(
                self._config.decision_timeout or settings.get("jev_timeout") or 8.0
            ),
        )
        router = DecisionRouter(backends=backends, routes=routes, default=default)
        return DecisionService(self._store, self._manifest.owner_id, router=router)

    def _decision_context(self, context: Any) -> tuple[dict[str, Any], ...]:
        """Normalise a recall result or a list of labelled evidence items."""
        if context is None:
            return ()
        if isinstance(context, RecallResult):
            items: list[dict[str, Any]] = []
            for memory_id in context.memory_ids:
                memory = self.get_memory(memory_id) or {}
                revisions = memory.get("revisions") or []
                current = next(
                    (item for item in revisions
                     if str(item.get("revision")) == str(memory.get("current_revision"))),
                    revisions[-1] if revisions else {},
                )
                items.append({
                    "id": memory_id,
                    "text": str(current.get("content") or ""),
                    "kind": memory.get("kind"),
                    "confidence": memory.get("confidence"),
                    "event_time": current.get("event_time"),
                    "source": "recalled_material",
                })
            return tuple(items)
        if isinstance(context, Mapping):
            return (dict(context),)
        return tuple(dict(item) for item in context)

    def _ensure_open(self) -> None:
        if self._closed:
            raise EngineClosedError("engine is closed", detail={"root": str(self._root)})


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _utc_iso_at(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _optional_time(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    parsed = value if isinstance(value, datetime) else _parse_iso(str(value))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _calls(extractor: object) -> int:
    backend = getattr(extractor, "backend", None)
    return int(getattr(backend, "calls", 0) or 0)


def _tokens(extractor: object) -> int | None:
    backend = getattr(extractor, "backend", None)
    tokens = getattr(backend, "tokens", None)
    return int(tokens) if isinstance(tokens, int) else None


def _model_id(extractor: object) -> str | None:
    backend = getattr(extractor, "backend", None)
    model = getattr(backend, "model_id", None)
    return str(model) if model else None
