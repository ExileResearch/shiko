"""Hermes memory-provider adapter.

Host-specific behaviour lives here and nowhere else. The adapter implements the
``MemoryProvider`` lifecycle observed on Hermes 0.23.4 (see
``agent/memory_provider.py`` in the host): initialize, prefetch, queue_prefetch,
sync_turn, on_pre_compress, on_session_end, on_memory_write, on_delegation,
on_session_switch and shutdown.

Two rules shape the implementation:

* Importing this module must work without Hermes. The host base class is
  optional, so a plain Python environment can load the adapter for inspection
  and tests.
* A host callback never raises. Every failure becomes a diagnostic on the
  deployment and on ``last_error``, because a memory plugin that breaks a turn
  is worse than one that misses a turn.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..diagnostics import Diagnostics
from ..engine import Engine, EngineConfig, resolve_owner_id
from ..envelope import Actor, ActorKind
from ..errors import ShikoError
from ..results import Diagnostic, Severity
from ..owner import slugify_owner

logger = logging.getLogger("shiko.hermes")

try:  # pragma: no cover - depends on the host being importable
    from agent.memory_provider import MemoryProvider as _MemoryProviderBase
    from agent.memory_provider import RecallStatus as _RecallStatus

    HOST_CONTRACT = True
except Exception:  # ImportError, or a host module that is not importable yet
    _MemoryProviderBase = object

    class _RecallStatus:  # local stand-in for standalone adapter tests
        def __init__(self, provider_label: str, count: int, glyph: str = "◇"):
            self.provider_label = provider_label
            self.count = count
            self.glyph = glyph

    HOST_CONTRACT = False

_DISABLED_VALUES = {"1", "true", "yes", "on"}
_NON_PRIMARY_CONTEXTS = {"subagent", "cron", "flush", "auxiliary"}
_TRIVIAL_PROMPT_RE = re.compile(
    r"^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|"
    r"hi|hey|hello|yo|sup|continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k)"
    r"[\s!?.:;,\"'~\u2018\u2019\u201c\u201d\u2014\u2013\u2026()\[\]{}<>*&^%$#@!+=`\u00a0]*$",
    re.IGNORECASE,
)
_INJECTED_BLOCK_RE = re.compile(r"<\s*shiko-memory(?:\s+[^>]*)?>[\s\S]*?<\s*/\s*shiko-memory\s*>", re.IGNORECASE)
_SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b")


def _sanitize(text: str) -> str:
    """Strip recalled blocks and obvious credentials before capture."""
    clean = _INJECTED_BLOCK_RE.sub("", str(text or ""))
    clean = _SECRET_RE.sub("[redacted]", clean)
    return clean.strip()


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _DISABLED_VALUES


def _cue_fingerprint(
    query: str, session: str, budget_tokens: int, exclude_event_ids: tuple[str, ...] = (),
) -> str:
    """Stable identity for one warm-recall cue.

    The fingerprint deliberately includes the session and the current-turn
    exclusions: the same words in another session, or with a different event
    excluded, must not reuse a cached result.
    """
    payload = {
        "query": " ".join(str(query or "").strip().lower().split()),
        "session": str(session or ""),
        "budget": int(budget_tokens),
        "exclude": sorted(str(item) for item in exclude_event_ids if item),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class _WarmRecall:
    """One queued recall, consumed at most once by a matching prefetch."""

    created: float
    fingerprint: str
    result: Any
    epoch: int


def _identity_name(identity: Any) -> str:
    if isinstance(identity, str):
        return identity.strip()
    if isinstance(identity, dict):
        for key in ("name", "id", "profile", "profile_name"):
            value = identity.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


class ShikoProvider(_MemoryProviderBase):  # type: ignore[misc, valid-type]
    """One Hermes agent's Shiko engine."""

    def __init__(self) -> None:
        self._engine: Engine | None = None
        self._root: Path | None = None
        self._session_id = ""
        self._platform = ""
        self._primary = True
        self._turn_index = 0
        self._initialized = False
        self._last_error: Diagnostic | None = None
        self._owner_hint = ""
        self._closed = False
        self._warm: dict[str, _WarmRecall] = {}
        self._warm_lock = threading.Lock()
        self._warm_epochs: dict[str, int] = {}
        self._recent_event_ids: dict[str, tuple[str, ...]] = {}
        self._last_recall_mode = ""
        self._last_recall_status = None
        self._last_recall_signal: dict[str, Any] = {}
        self._prefetch_budget = int(os.environ.get("SHIKO_BAND_TOKENS") or os.environ.get("SHIKO_PREFETCH_TOKENS", "1600") or 1600)
        self._prefetch_ttl = float(os.environ.get("SHIKO_PREFETCH_TTL", "30") or 30)
        self._inbox_path: Path | None = None

    # -- identity -----------------------------------------------------------

    @property
    def name(self) -> str:
        return "shiko"

    @property
    def engine(self) -> Engine | None:
        return self._engine

    @property
    def last_error(self) -> Diagnostic | None:
        return self._last_error

    @property
    def primary_context(self) -> bool:
        return self._primary

    @property
    def last_prefetch_mode(self) -> str:
        """``"warm"``, ``"cold"`` or ``""`` for the most recent prefetch.

        This is a diagnostic signal only; the model-facing band is unchanged
        whether it arrived from the cache or a fresh recall.
        """
        return self._last_recall_mode

    @property
    def last_recall_signal(self) -> dict[str, Any]:
        """Structured recalled affect/state; never evidence for the current turn."""
        return dict(self._last_recall_signal)

    def is_available(self) -> bool:
        """Cheap readiness check: configuration only, no directory or network work."""
        return not _truthy("SHIKO_DISABLED")

    def unavailable_reason(self) -> str:
        if _truthy("SHIKO_DISABLED"):
            return "SHIKO_DISABLED is set; unset it to activate Shiko."
        return ""

    def identity_signature(self) -> dict[str, Any]:
        return {"shiko.owner_hint": os.environ.get("SHIKO_OWNER", "").strip()}

    # -- lifecycle ----------------------------------------------------------

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = str(session_id or kwargs.get("session_id") or "hermes")
        self._platform = str(kwargs.get("platform") or "")
        context = str(kwargs.get("agent_context") or "primary")
        self._primary = context not in _NON_PRIMARY_CONTEXTS
        hermes_home = str(kwargs.get("hermes_home") or os.environ.get("HERMES_HOME") or "")
        self._owner_hint = (
            os.environ.get("SHIKO_OWNER", "").strip()
            or _identity_name(kwargs.get("agent_identity"))
            or (Path(hermes_home).name if hermes_home else "")
        )

        explicit_root = os.environ.get("SHIKO_HOME", "").strip()
        root = Path(explicit_root).expanduser() if explicit_root else (
            Path(hermes_home).expanduser() / "shiko" if hermes_home else None
        )
        owner_id = resolve_owner_id(self._owner_hint or None, root=root)
        self._inbox_path = Path(root) / "inbox.jsonl" if root is not None else None
        try:
            self._engine = Engine.open(
                root,
                owner_id,
                display_name=kwargs.get("agent_name") or self._owner_hint,
                config=EngineConfig(
                    log_diagnostics=True, embedder="auto",
                    kb_path=kwargs.get("kb_path") or os.environ.get("SHIKO_KB_PATH", "").strip() or None,
                ),
            )
            self._root = self._engine.root
            self._initialized = True
            self._drain_inbox()
            self._emit(
                Diagnostic(
                    "adapter.initialized",
                    "Shiko engine bound to Hermes session",
                    Severity.INFO,
                    {
                        "session_id": self._session_id,
                        "root": str(self._root),
                        "owner_id": self._engine.owner_id,
                        "agent_context": context,
                        "primary": self._primary,
                        "host_contract": HOST_CONTRACT,
                    },
                )
            )
        except (ShikoError, OSError) as exc:
            self._initialized = False
            self._report(
                "adapter.init_failed",
                f"Shiko could not open its data root: {exc}",
                {"root": str(root) if root else "", "owner_hint": self._owner_hint},
                Severity.ERROR,
            )

    def on_session_switch(
        self, new_session_id: str, *, parent_session_id: str = "", reset: bool = False,
        rewound: bool = False, **kwargs,
    ) -> None:
        previous = self._session_id
        self._session_id = str(new_session_id or previous)
        if reset:
            self._turn_index = 0
        # A branch starts a new session from a parent; a reset/rewind keeps the
        # id but invalidates the transcript position. In every case no queued
        # band may cross the boundary, and an in-flight queue must not repopulate
        # the old cache after it clears.
        invalidated = []
        for session in {previous, self._session_id, str(parent_session_id or "")}:
            if not session:
                continue
            if self._invalidate_warm(session, reason="session_switch"):
                invalidated.append(session)
            self._recent_event_ids.pop(session, None)
        self._last_recall_mode = ""
        self._emit(
            Diagnostic(
                "adapter.session_switch",
                "session rebound",
                Severity.INFO,
                {
                    "previous": previous,
                    "new": self._session_id,
                    "parent": parent_session_id,
                    "reset": reset,
                    "rewound": rewound,
                    "warm_invalidated": invalidated,
                },
            )
        )

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        self._turn_index = max(self._turn_index, int(turn_number or 0))

    # -- recall (milestone 4) ----------------------------------------------

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Consume a warm band or run a bounded cold recall; never inject twice."""
        self._last_recall_mode = ""
        self._last_recall_signal = {}
        if not self._engine or _TRIVIAL_PROMPT_RE.match(str(query or "").strip()):
            self._last_recall_status = None
            return ""
        session = session_id or self._session_id
        excluded = self._recent_event_ids.get(session, ())
        fingerprint = _cue_fingerprint(query, session, self._prefetch_budget, excluded)
        warm = self._take_warm(session, fingerprint)
        if warm is not None:
            self._last_recall_mode = "warm"
            result = warm
            context, count = result.context, len(result.memory_ids)
            self._last_recall_status = _RecallStatus("SHIKO", count) if count else None
            self._last_recall_signal = dict(getattr(result, "recall_signal", {}) or {})
            self._record_warm_injection(result, session)
            self._emit(Diagnostic(
                "adapter.prefetch_warm",
                "recall band consumed from the two-phase prefetch cache",
                Severity.INFO,
                {"session_id": session, "memory_count": count, "fingerprint": fingerprint},
            ))
        else:
            self._last_recall_mode = "cold"
            started = time.perf_counter()
            try:
                result = self._engine.recall(
                    query, budget_tokens=self._prefetch_budget,
                    deadline_ms=float(os.environ.get("SHIKO_RECALL_DEADLINE_MS", "1200") or 1200),
                    filters=self._prefetch_filters(session),
                    session_id=session, turn=self._turn_index, source="hermes",
                )
            except Exception as exc:
                self._report(
                    "adapter.recall_failed", str(exc),
                    {"session_id": session, "mode": "cold"},
                )
                self._last_recall_status = None
                return ""
            context, count = result.context, len(result.memory_ids)
            self._last_recall_status = _RecallStatus("SHIKO", count) if count else None
            self._last_recall_signal = dict(getattr(result, "recall_signal", {}) or {})
            self._emit(Diagnostic(
                "adapter.prefetch_cold",
                "recall band built on the bounded cold path",
                Severity.INFO,
                {
                    "session_id": session, "memory_count": count,
                    "fingerprint": fingerprint,
                    "excluded_events": len(excluded),
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                },
            ))
        if not context:
            self._last_recall_status = None
            return ""
        return f"<shiko-memory>\n{context}\n</shiko-memory>"

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        if not self._engine or _TRIVIAL_PROMPT_RE.match(str(query or "").strip()):
            return
        session = session_id or self._session_id
        excluded = self._recent_event_ids.get(session, ())
        fingerprint = _cue_fingerprint(query, session, self._prefetch_budget, excluded)
        filters = self._prefetch_filters(session)
        epoch = self._session_epoch(session)

        def run() -> None:
            try:
                result = self._engine.recall(
                    query, budget_tokens=self._prefetch_budget,
                    deadline_ms=float(os.environ.get("SHIKO_RECALL_DEADLINE_MS", "1200") or 1200),
                    filters=filters,
                    session_id=session, turn=self._turn_index, source="hermes",
                    record_injection=False,
                )
            except Exception as exc:
                self._emit(Diagnostic(
                    "adapter.prefetch_failed",
                    f"background recall failed: {exc}",
                    Severity.WARNING,
                    {"session_id": session},
                ))
                return
            with self._warm_lock:
                if self._warm_epochs.get(session, 0) != epoch:
                    self._emit(Diagnostic(
                        "adapter.prefetch_discarded",
                        "queued recall discarded after a session boundary",
                        Severity.INFO,
                        {"session_id": session, "fingerprint": fingerprint},
                    ))
                    return
                self._warm[session] = _WarmRecall(
                    created=time.monotonic(), fingerprint=fingerprint,
                    result=result, epoch=epoch,
                )

        threading.Thread(target=run, name="shiko-prefetch", daemon=True).start()

    def recall_status(self):
        return self._last_recall_status

    def system_prompt_block(self) -> str:
        return ""

    def _prefetch_filters(self, session: str) -> dict[str, Any] | None:
        excluded = self._recent_event_ids.get(session, ())
        if not excluded:
            return None
        return {"exclude_event_ids": list(excluded)}

    def _session_epoch(self, session: str) -> int:
        with self._warm_lock:
            return int(self._warm_epochs.get(session, 0))

    def _invalidate_warm(self, session: str, *, reason: str = "") -> bool:
        """Drop one session's cache and invalidate any queue still in flight."""
        with self._warm_lock:
            self._warm_epochs[session] = int(self._warm_epochs.get(session, 0)) + 1
            existed = self._warm.pop(session, None) is not None
        if existed:
            self._emit(Diagnostic(
                "adapter.prefetch_invalidated",
                "queued recall dropped at a session or transcript boundary",
                Severity.INFO,
                {"session_id": session, "reason": reason},
            ))
        return existed

    def _take_warm(self, session: str, fingerprint: str | None = None):
        with self._warm_lock:
            entry = self._warm.pop(session, None)
        if entry is None:
            return None
        age = time.monotonic() - entry.created
        if age > self._prefetch_ttl:
            self._emit(Diagnostic(
                "adapter.prefetch_stale",
                "queued recall expired before the next turn",
                Severity.INFO,
                {"session_id": session, "age_ms": round(age * 1000, 3)},
            ))
            return None
        if fingerprint is not None and entry.fingerprint != fingerprint:
            self._emit(Diagnostic(
                "adapter.prefetch_stale",
                "queued recall did not match the current cue",
                Severity.INFO,
                {"session_id": session, "reason": "fingerprint_mismatch"},
            ))
            return None
        return entry.result

    def _record_warm_injection(self, result, session: str) -> None:
        if self._engine is None:
            return
        try:
            self._engine.record_injection(
                session_id=session, turn=self._turn_index, source="hermes-warm",
                status=result.status.value,
                sections={"warm": True, "prefetch": "warm"},
                memory_ids=result.memory_ids, external_refs=result.external_refs,
                token_count=result.tokens_estimated, elapsed_ms=result.elapsed_ms,
                degraded=result.degraded_layers,
                envelope={
                    "matched_count": result.matched_count,
                    "included_count": result.included_count,
                    "excluded_by_budget": result.excluded_by_budget,
                    "recall_path": list(result.recall_path),
                },
                count_access=True, policy_version="m5.utility.1",
            )
        except Exception:
            pass

    # -- capture ------------------------------------------------------------

    def sync_turn(
        self, user_content: str, assistant_content: str, *,
        session_id: str = "", messages: list[dict[str, Any]] | None = None,
        turn_author: dict[str, Any] | None = None,
    ) -> None:
        session = session_id or self._session_id
        self._turn_index += 1
        message_count = len(messages) if messages else 0
        turn_events: list[str] = []
        if user_content:
            captured = self._capture(
                user_content,
                actor=self._actor_for_speaker(turn_author),
                session_id=session,
                source_kind="hermes.turn.user",
                metadata={"turn_index": self._turn_index, "role": "user", "message_count": message_count, "platform": self._platform},
            )
            if captured is not None and captured.event_id:
                turn_events.append(captured.event_id)
        if assistant_content:
            captured = self._capture(
                assistant_content,
                actor=Actor(id=self._owner_id(), kind=ActorKind.OWNER, display_name="assistant"),
                session_id=session,
                source_kind="hermes.turn.assistant",
                metadata={"turn_index": self._turn_index, "role": "assistant", "message_count": message_count, "platform": self._platform},
            )
            if captured is not None and captured.event_id:
                turn_events.append(captured.event_id)
        # The next prefetch belongs to the following turn. It must not retrieve
        # evidence the host has just put in front of the model.
        self._recent_event_ids[session] = tuple(turn_events)
        if user_content:
            self.queue_prefetch(user_content, session_id=session)

    def on_delegation(self, task: str, result: str, *, child_session_id: str = "", **kwargs) -> None:
        if not result:
            return
        self._capture(
            result,
            actor=Actor(
                id=child_session_id or "subagent",
                kind=ActorKind.SUBAGENT,
                display_name="subagent",
            ),
            session_id=self._session_id,
            source_kind="hermes.delegation.report",
            delegation_parent=self._session_id,
            metadata={"task": task, "child_session_id": child_session_id},
        )

    def on_pre_compress(self, messages: list[dict[str, Any]]) -> str:
        roles = [str((m or {}).get("role", "")) for m in (messages or [])]
        self._capture(
            "",
            actor=Actor(id=self._owner_id(), kind=ActorKind.SYSTEM, display_name="hermes"),
            session_id=self._session_id,
            source_kind="hermes.compaction",
            metadata={
                "message_count": len(messages or []),
                "roles": roles,
                "require_checkpoint": bool((messages or []) and isinstance(messages, list)),
            },
        )
        return ""

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        self._capture(
            "",
            actor=Actor(id=self._owner_id(), kind=ActorKind.SYSTEM, display_name="hermes"),
            session_id=self._session_id,
            source_kind="hermes.session_end",
            metadata={"message_count": len(messages or [])},
        )

    def on_memory_write(
        self, action: str, target: str, content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not content:
            return
        self._capture(
            content,
            actor=Actor(id=self._owner_id(), kind=ActorKind.OWNER, display_name="native-memory"),
            session_id=self._session_id,
            source_kind="hermes.native_memory",
            metadata={"action": action, "target": target, **(metadata or {})},
        )

    # -- tools and teardown -------------------------------------------------

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        # Memory arrives through automatic recall; explicit tools come later.
        return []

    def backup_paths(self) -> list[str]:
        # The root lives inside HERMES_HOME, so `hermes backup` already covers it.
        return []

    def shutdown(self) -> None:
        self._closed = True
        if self._engine is not None:
            try:
                self._engine.close()
            except Exception as exc:  # never raise into host teardown
                self._report("adapter.shutdown_failed", str(exc), severity=Severity.WARNING)

    # -- internals ----------------------------------------------------------

    def _owner_id(self) -> str:
        return self._engine.owner_id if self._engine else slugify_owner(self._owner_hint or "hermes")

    def _actor_for_speaker(self, turn_author: dict[str, Any] | None) -> Actor:
        if not turn_author:
            return Actor(id=self._owner_id(), kind=ActorKind.OWNER, display_name="user")
        author_id = str(turn_author.get("id") or turn_author.get("name") or "user")
        kind = ActorKind.EXTERNAL if turn_author.get("is_bot") else ActorKind.USER
        return Actor(id=author_id, kind=kind, display_name=str(turn_author.get("name") or author_id))

    def _capture(
        self,
        content: str,
        *,
        actor: Actor,
        session_id: str,
        source_kind: str,
        delegation_parent: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        if not self._primary:
            return None
        clean = _sanitize(content)
        if not clean:
            return None
        if self._engine is None:
            if self._spool(clean, actor=actor, session_id=session_id,
                           source_kind=source_kind, delegation_parent=delegation_parent,
                           metadata=metadata):
                self._report(
                    "adapter.capture_spooled",
                    "capture queued in the local inbox until the engine opens",
                    {"source_kind": source_kind},
                    Severity.WARNING,
                )
            elif not self._initialized:
                self._report(
                    "adapter.not_initialized",
                    "capture skipped: the Shiko engine is not open",
                    {"source_kind": source_kind},
                    Severity.WARNING,
                )
            return None
        try:
            result = self._engine.capture_text(
                clean,
                event_id=f"hermes:{uuid.uuid4().hex}",
                actor=actor,
                session_id=session_id or self._session_id,
                source_kind=source_kind,
                delegation_parent=delegation_parent,
                metadata=metadata or {},
            )
        except (ShikoError, OSError) as exc:
            self._report(
                "adapter.capture_failed",
                f"Shiko capture failed: {exc}",
                {"source_kind": source_kind},
                Severity.ERROR,
            )
            return None
        for diagnostic in result.diagnostics:
            if diagnostic.severity is Severity.ERROR:
                self._last_error = diagnostic
        # A newly accepted event changes what a queued band would contain. Drop
        # any in-flight result rather than injecting a pre-capture answer.
        self._invalidate_warm(session_id or self._session_id, reason="capture")
        return result

    def _spool(
        self, content: str, *, actor: Actor, session_id: str, source_kind: str,
        delegation_parent: str | None, metadata: dict[str, Any] | None,
    ) -> bool:
        if self._inbox_path is None:
            return False
        payload = {
            "event_id": f"hermes:spool:{uuid.uuid4().hex}",
            "content": content,
            "actor": {"id": actor.id, "kind": actor.kind.value, "name": actor.display_name},
            "session_id": session_id or self._session_id,
            "source_kind": source_kind,
            "delegation_parent": delegation_parent,
            "metadata": metadata or {},
        }
        try:
            self._inbox_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._inbox_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
            return True
        except OSError as exc:
            self._report("adapter.inbox_failed", str(exc), {"path": str(self._inbox_path)})
            return False

    def _drain_inbox(self) -> None:
        if self._engine is None or self._inbox_path is None or not self._inbox_path.exists():
            return
        rows: list[dict[str, Any]] = []
        try:
            for line in self._inbox_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    rows.append(item)
        except OSError:
            return
        drained = 0
        for item in rows:
            actor_data = item.get("actor") or {}
            try:
                actor = Actor(
                    str(actor_data.get("id") or self._owner_id()),
                    ActorKind(str(actor_data.get("kind") or "owner")),
                    str(actor_data.get("name") or ""),
                )
                self._engine.capture_text(
                    str(item.get("content") or ""),
                    event_id=str(item.get("event_id") or f"hermes:spool:{uuid.uuid4().hex}"),
                    actor=actor,
                    session_id=str(item.get("session_id") or self._session_id),
                    source_kind=str(item.get("source_kind") or "hermes.spool"),
                    delegation_parent=item.get("delegation_parent"),
                    metadata=item.get("metadata") or {},
                )
                drained += 1
            except (ShikoError, OSError, ValueError):
                continue
        if drained:
            try:
                self._inbox_path.unlink()
            except OSError:
                pass
            self._report(
                "adapter.inbox_drained",
                "captures from the local inbox were replayed",
                {"count": drained}, Severity.INFO,
            )

    def _emit(self, diagnostic: Diagnostic) -> None:
        if self._engine is not None:
            try:
                self._engine.diagnostics.emit(diagnostic)
                return
            except Exception:
                pass
        logger.debug("%s: %s", diagnostic.code, diagnostic.message)

    def _report(
        self, code: str, message: str, detail: dict[str, Any] | None = None,
        severity: Severity = Severity.WARNING,
    ) -> Diagnostic:
        diagnostic = Diagnostic(code, message, severity, detail or {})
        self._last_error = diagnostic
        self._emit(diagnostic)
        logger.warning("%s: %s", code, message)
        return diagnostic


def provider() -> ShikoProvider:
    """Entry-point factory (``hermes_agent.memory_providers``)."""
    return ShikoProvider()


class HookFallback:
    """Best-effort capture for hosts without ``register_memory_provider``.

    This path is deliberately conservative: it captures only text the hook
    payload actually exposes and never transforms the turn. Hermes 0.23.4 and
    later use the provider API above, so this exists for reduced hosts and for
    the 0.24 transition.
    """

    def __init__(self) -> None:
        self.hooks: tuple[str, ...] = ()
        self.engine: Engine | None = None
        self.last_error: Diagnostic | None = None
        self._session_id = "hermes-hooks"
        self._diagnostics: Diagnostics | None = None

    def _ensure(self) -> Engine | None:
        if self.engine is not None:
            return self.engine
        try:
            hermes_home = os.environ.get("HERMES_HOME", "").strip()
            root = Path(os.environ["SHIKO_HOME"]).expanduser() if os.environ.get("SHIKO_HOME") else (
                Path(hermes_home).expanduser() / "shiko" if hermes_home else None
            )
            self.engine = Engine.open(
                root,
                resolve_owner_id(os.environ.get("SHIKO_OWNER", "").strip() or None, root=root),
            )
            self._diagnostics = self.engine.diagnostics
            self._diagnostics.emit(
                Diagnostic(
                    "adapter.hook_fallback",
                    "host has no memory-provider API; capturing through hooks",
                    Severity.WARNING,
                    {"hooks": list(self.hooks)},
                )
            )
        except (ShikoError, OSError) as exc:
            self.last_error = Diagnostic("adapter.init_failed", str(exc), Severity.ERROR, {})
            logger.warning("Shiko hook fallback could not open its root: %s", exc)
        return self.engine

    def _text(self, payload: dict[str, Any], *names: str) -> str:
        for name in names:
            value = payload.get(name)
            if isinstance(value, str) and value.strip():
                return value
        return ""

    def on_post_llm_call(self, **kwargs) -> None:
        engine = self._ensure()
        if engine is None:
            return
        session = str(kwargs.get("session_id") or self._session_id)
        user_text = self._text(kwargs, "user_message", "user_content", "prompt", "query")
        assistant_text = self._text(kwargs, "response_text", "assistant_content", "content", "text")
        try:
            if user_text:
                engine.capture_text(user_text, session_id=session, source_kind="hermes.hook.user")
            if assistant_text:
                engine.capture_text(
                    assistant_text,
                    actor=Actor(id=engine.owner_id, kind=ActorKind.OWNER, display_name="assistant"),
                    session_id=session,
                    source_kind="hermes.hook.assistant",
                )
        except (ShikoError, OSError) as exc:
            self.last_error = Diagnostic("adapter.capture_failed", str(exc), Severity.ERROR, {})
            logger.warning("Shiko hook capture failed: %s", exc)

    def on_session_end(self, **kwargs) -> None:
        engine = self.engine or self._ensure()
        if engine is not None:
            try:
                engine.close()
            finally:
                self.engine = None


def register_hook_fallback(ctx: Any) -> HookFallback:
    """Register the conservative hook path and report what actually attached."""
    fallback = HookFallback()
    registered: list[str] = []
    for hook_name, callback in (
        ("post_llm_call", fallback.on_post_llm_call),
        ("on_session_end", fallback.on_session_end),
    ):
        register = getattr(ctx, "register_hook", None)
        if register is None:
            continue
        try:
            register(hook_name, callback)
            registered.append(hook_name)
        except Exception as exc:  # pragma: no cover - host-specific refusal
            logger.warning("Shiko could not register %s: %s", hook_name, exc)
    fallback.hooks = tuple(registered)
    if not registered:
        fallback.last_error = Diagnostic(
            "adapter.no_host_surface",
            "host exposes neither register_memory_provider nor usable hooks",
            Severity.ERROR,
            {},
        )
    return fallback
