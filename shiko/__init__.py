"""Shiko — an adaptive memory engine for AI agents.

The import surface is deliberately small and host-free. Hermes integration lives
in :mod:`shiko.adapters.hermes` and is imported only by the plugin entry point.
"""

from __future__ import annotations

from ._version import __version__
from .api import open_engine
from .engine import Engine, EngineConfig, default_root, resolve_owner_id, resolve_root
from .envelope import (
    Actor,
    ActorKind,
    SourceEnvelope,
    SourceRef,
    Subject,
    Visibility,
    build_envelope,
)
from .errors import (
    EngineClosedError,
    EnvelopeError,
    OwnershipError,
    ShikoError,
    StorageError,
)
from .owner import OwnerManifest, read_manifest, slugify_owner
from .pipeline import IngestionPipeline
from .worker import Worker
from .records import (
    Affect,
    ClassificationInput,
    EvidenceInput,
    MemoryDraft,
    RecordError,
)
from .extraction import (
    Candidate,
    ExtractionError,
    ExtractionResult,
    GenerativeExtractor,
    Rejection,
    StructuredExtractor,
)
from .episodes import EpisodeError
from .embeddings import (
    EmbeddingProvider,
    FastEmbedProvider,
    HashEmbedding,
    cosine,
)
from .properties import PropertyError
from .backends import OpenAIBackend, RecordedBackend, backend_from_env
from .decisions import (
    ALLOWED_WRITE_ACTIONS,
    DEFAULT_DECISION_POLICY,
    ComposedBackend,
    DecisionAnswer,
    DecisionError,
    DecisionQuestion,
    DecisionRequest,
    DecisionRouter,
    DecisionService,
    DeterministicBackend,
    GenerativeDecisionBackend,
    JevDecisionBackend,
    RecordedDecisionBackend,
    RoutePolicy,
    UnavailableBackend,
    decide_retention,
    decide_revision,
    decision_digest,
    load_decision_config,
    normalize_answer,
)
from .calibration import (
    DEFAULT_FLOORS,
    CalibrationReport,
    LabelledCase,
    OperationMetrics,
    choose_floor,
    evaluate,
    fit_floors,
    observe_action,
    rescore,
    split_cases,
    summarize,
    summarize_with_floors,
    sweep,
)
from .llm_config import (
    ConfigError,
    LLMSettings,
    build_backend,
    load_settings,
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
    Result,
    Severity,
    Status,
)

__all__ = [
    "__version__",
    # api / engine
    "open_engine",
    "Engine",
    "EngineConfig",
    "default_root",
    "resolve_root",
    "resolve_owner_id",
    # evidence
    "Actor",
    "ActorKind",
    "SourceEnvelope",
    "SourceRef",
    "Subject",
    "Visibility",
    "build_envelope",
    "OwnerManifest",
    "read_manifest",
    "slugify_owner",
    # canonical records
    "MemoryDraft",
    "EvidenceInput",
    "ClassificationInput",
    "Affect",
    "RecordError",
    "Worker",
    "IngestionPipeline",
    "Candidate",
    "ExtractionError",
    "ExtractionResult",
    "GenerativeExtractor",
    "Rejection",
    "StructuredExtractor",
    "EpisodeError",
    "PropertyError",
    "EmbeddingProvider",
    "FastEmbedProvider",
    "HashEmbedding",
    "cosine",
    "OpenAIBackend",
    "RecordedBackend",
    "backend_from_env",
    # bounded decisions
    "ALLOWED_WRITE_ACTIONS",
    "DEFAULT_DECISION_POLICY",
    "DecisionAnswer",
    "ComposedBackend",
    "DecisionError",
    "DecisionQuestion",
    "DecisionRequest",
    "DecisionRouter",
    "DecisionService",
    "DeterministicBackend",
    "GenerativeDecisionBackend",
    "JevDecisionBackend",
    "RecordedDecisionBackend",
    "RoutePolicy",
    "UnavailableBackend",
    "decide_retention",
    "decide_revision",
    "decision_digest",
    "load_decision_config",
    "normalize_answer",
    "CalibrationReport",
    "LabelledCase",
    "OperationMetrics",
    "DEFAULT_FLOORS",
    "choose_floor",
    "evaluate",
    "fit_floors",
    "observe_action",
    "rescore",
    "split_cases",
    "summarize",
    "summarize_with_floors",
    "sweep",
    "ConfigError",
    "LLMSettings",
    "build_backend",
    "load_settings",
    # results
    "Result",
    "Status",
    "Severity",
    "Diagnostic",
    "OpenResult",
    "CaptureResult",
    "RecallResult",
    "OutcomeResult",
    "MaintenanceResult",
    "CloseResult",
    "DecisionResult",
    "DecisionApplication",
    # errors
    "ShikoError",
    "EnvelopeError",
    "OwnershipError",
    "StorageError",
    "EngineClosedError",
]
