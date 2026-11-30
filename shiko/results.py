"""Typed operation results.

Every public operation returns a result whose ``status`` says what happened, so a
caller can tell an empty recall from an unavailable retrieval path and a durable
write from a failed one without parsing prose. Diagnostics travel in the result
and are also appended to the deployment's JSONL log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class Status(str, Enum):
    """Outcome of a public operation."""

    OK = "ok"
    """Completed; payload fields carry the answer."""

    EMPTY = "empty"
    """Completed and the answer is genuinely nothing. Never used for a broken path."""

    PENDING = "pending"
    """Accepted, durable work still outstanding; the caller may proceed."""

    DEGRADED = "degraded"
    """Completed with a reduced path; diagnostics name what was missing."""

    UNSUPPORTED = "unsupported"
    """Recognised but not implemented in this build or milestone."""

    FAILED = "failed"
    """Attempted and did not complete. Diagnostics name the failure."""


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class Diagnostic:
    """One inspectable event attached to a result or written to the log."""

    code: str
    message: str
    severity: Severity = Severity.INFO
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "detail", dict(self.detail))

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity.value,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class Result:
    """Base result; subclasses add their own payload fields."""

    operation: str
    status: Status
    diagnostics: tuple[Diagnostic, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status is Status.OK

    @property
    def empty(self) -> bool:
        return self.status is Status.EMPTY

    @property
    def degraded(self) -> bool:
        return self.status is Status.DEGRADED

    @property
    def unsupported(self) -> bool:
        return self.status is Status.UNSUPPORTED

    @property
    def failed(self) -> bool:
        return self.status is Status.FAILED

    @property
    def errors(self) -> tuple[Diagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity is Severity.ERROR)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "operation": self.operation,
            "status": self.status.value,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
        }
        payload.update(self.payload())
        return payload

    def payload(self) -> dict[str, Any]:
        """Subclass hook for the operation's own fields."""
        return {}


@dataclass(frozen=True)
class OpenResult(Result):
    root: str = ""
    owner_id: str = ""
    schema_version: int = 0
    created: bool = False

    @classmethod
    def success(
        cls, *, root: str, owner_id: str, schema_version: int, created: bool,
        diagnostics: tuple[Diagnostic, ...] = (),
    ) -> "OpenResult":
        return cls(
            operation="open", status=Status.OK, diagnostics=diagnostics,
            root=root, owner_id=owner_id, schema_version=schema_version, created=created,
        )

    def payload(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "owner_id": self.owner_id,
            "schema_version": self.schema_version,
            "created": self.created,
        }


@dataclass(frozen=True)
class CaptureResult(Result):
    event_id: str = ""
    capture_seq: int = 0
    stored: bool = False
    duplicate: bool = False
    conflict: bool = False
    archived: bool = False

    @classmethod
    def success(
        cls, event_id: str, *, capture_seq: int = 0, duplicate: bool = False, conflict: bool = False,
        archived: bool = False, diagnostics: tuple[Diagnostic, ...] = (),
    ) -> "CaptureResult":
        return cls(
            operation="capture",
            status=Status.OK,
            diagnostics=diagnostics,
            event_id=event_id,
            capture_seq=capture_seq,
            stored=not duplicate,
            duplicate=duplicate,
            conflict=conflict,
            archived=archived,
        )

    @classmethod
    def with_archive_failure(
        cls, event_id: str, *, capture_seq: int, diagnostics: tuple[Diagnostic, ...],
    ) -> "CaptureResult":
        return cls(
            operation="capture",
            status=Status.DEGRADED,
            diagnostics=diagnostics,
            event_id=event_id,
            capture_seq=capture_seq,
            stored=True,
            archived=False,
        )

    @classmethod
    def failure(cls, event_id: str, diagnostics: tuple[Diagnostic, ...]) -> "CaptureResult":
        return cls(operation="capture", status=Status.FAILED, diagnostics=diagnostics, event_id=event_id)

    def payload(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "capture_seq": self.capture_seq,
            "stored": self.stored,
            "duplicate": self.duplicate,
            "conflict": self.conflict,
            "archived": self.archived,
        }


@dataclass(frozen=True)
class RecallResult(Result):
    context: str = ""
    memory_ids: tuple[str, ...] = ()
    elapsed_ms: float = 0.0
    budget_tokens: int | None = None
    matched_count: int = 0
    included_count: int = 0
    excluded_by_budget: int = 0
    excluded_refs: tuple[dict[str, Any], ...] = ()
    minimum_budget: int | None = None
    truncated: bool = False
    tokens_estimated: int = 0
    recall_path: tuple[str, ...] = ()
    degraded_layers: tuple[str, ...] = ()
    layer_trace: tuple[dict[str, Any], ...] = ()
    candidate_trace: tuple[dict[str, Any], ...] = ()
    external_refs: tuple[dict[str, Any], ...] = ()
    baseline_order: tuple[str, ...] = ()
    injection_id: str | None = None
    recall_signal: Mapping[str, Any] = field(default_factory=dict)
    rerank_trace: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def unavailable(cls, *, reason: str, code: str = "recall.unavailable") -> "RecallResult":
        """An empty answer from a path that did not run, or could not."""
        return cls(
            operation="recall",
            status=Status.UNSUPPORTED,
            diagnostics=(Diagnostic(code, reason, Severity.WARNING),),
        )

    def payload(self) -> dict[str, Any]:
        return {
            "context": self.context,
            "memory_ids": list(self.memory_ids),
            "elapsed_ms": self.elapsed_ms,
            "budget_tokens": self.budget_tokens,
            "matched_count": self.matched_count,
            "included_count": self.included_count,
            "excluded_by_budget": self.excluded_by_budget,
            "excluded_refs": [dict(item) for item in self.excluded_refs],
            "minimum_budget": self.minimum_budget,
            "truncated": self.truncated,
            "tokens_estimated": self.tokens_estimated,
            "recall_path": list(self.recall_path),
            "degraded_layers": list(self.degraded_layers),
            "layer_trace": [dict(item) for item in self.layer_trace],
            "candidate_trace": [dict(item) for item in self.candidate_trace],
            "external_refs": [dict(item) for item in self.external_refs],
            "baseline_order": list(self.baseline_order),
            "injection_id": self.injection_id,
            "recall_signal": dict(self.recall_signal),
            "rerank_trace": dict(self.rerank_trace),
        }


@dataclass(frozen=True)
class DecisionResult(Result):
    """One bounded decision, or a replay of a recorded one.

    ``answers`` is keyed by question name; each value carries ``value``,
    ``confidence``, ``probabilities`` and ``abstained``. An abstention is a
    completed judgment, not a missing one.
    """

    decision_id: str = ""
    backend: str = ""
    model_id: str = ""
    model_version: str = ""
    policy_version: str = ""
    input_hash: str = ""
    answers: Mapping[str, Any] = field(default_factory=dict)
    abstained: tuple[str, ...] = ()
    suggested_writes: tuple[dict[str, Any], ...] = ()
    calls: int = 0
    latency_ms: float = 0.0
    fallback_from: str = ""
    fallback_reason: str = ""
    replay_of: str | None = None
    applied_action: str = ""
    applied_digest: str = ""
    context_ids: tuple[str, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "backend": self.backend,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "policy_version": self.policy_version,
            "input_hash": self.input_hash,
            "answers": {name: dict(answer) for name, answer in self.answers.items()},
            "abstained": list(self.abstained),
            "suggested_writes": [dict(item) for item in self.suggested_writes],
            "calls": self.calls,
            "latency_ms": self.latency_ms,
            "fallback_from": self.fallback_from,
            "fallback_reason": self.fallback_reason,
            "replay_of": self.replay_of,
            "applied_action": self.applied_action,
            "applied_digest": self.applied_digest,
            "context_ids": list(self.context_ids),
            "raw": dict(self.raw),
        }


@dataclass(frozen=True)
class DecisionApplication(Result):
    """The policy transition a decision produced, and the mutation it caused."""

    decision_id: str = ""
    action: str = ""
    reason: str = ""
    digest: str = ""
    policy_version: str = ""
    memory_id: str = ""
    revision: int | None = None
    replayed: bool = False
    transition: Mapping[str, Any] = field(default_factory=dict)
    mutation: Mapping[str, Any] = field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "action": self.action,
            "reason": self.reason,
            "digest": self.digest,
            "policy_version": self.policy_version,
            "memory_id": self.memory_id,
            "revision": self.revision,
            "replayed": self.replayed,
            "transition": dict(self.transition),
            "mutation": dict(self.mutation),
        }


@dataclass(frozen=True)
class OutcomeResult(Result):
    memory_id: str = ""
    recorded: bool = False
    feedback: str = ""
    counters: Mapping[str, Any] = field(default_factory=dict)

    def payload(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "recorded": self.recorded,
            "feedback": self.feedback,
            "counters": dict(self.counters),
        }


@dataclass(frozen=True)
class MaintenanceResult(Result):
    jobs_run: int = 0
    jobs_pending: int = 0
    elapsed_ms: float = 0.0

    def payload(self) -> dict[str, Any]:
        return {
            "jobs_run": self.jobs_run,
            "jobs_pending": self.jobs_pending,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass(frozen=True)
class CloseResult(Result):
    closed: bool = False

    def payload(self) -> dict[str, Any]:
        return {"closed": self.closed}
