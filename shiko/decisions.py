"""Bounded decision models and per-operation routing.

A decision model may judge. It may not become the evidence layer. Every
judgment produced here is an input to :mod:`shiko.policy`, which owns the
transition, and the judgment itself is recorded with its model identity, input
provenance, latency, call count and policy version so the same accepted decision
and policy replay to the same mutation.

Three backends share one contract:

* ``deterministic`` — explicit rules, the fallback that always exists;
* ``jev`` — a local Jev-Style decision server over ``POST /v1/systemone``;
* ``generative`` — an OpenAI-compatible completion backend constrained to JSON.

Routing is per operation. A route names its backend, an optional fallback, a
timeout, a call budget and a confidence floor. A backend that is slow,
unavailable or over budget degrades to the fallback with a diagnostic; a
decision that no backend could produce is a visible failure, never a silent
"no".

Question kinds mirror the Jev-Style contract so the same specification can be
sent to any backend:

* ``noul``   — a statement that is true or false of the state;
* ``choice`` — one of 1..255 named options;
* ``score``  — an ordered rating over 2..10 levels, lowest first.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

from .backends import BackendError, BackendTimeout, CompletionBackend
from .policy import TransitionDecision, decide_state_change
from .results import Diagnostic, Severity, Status

__all__ = [
    "ALLOWED_WRITE_ACTIONS",
    "DEFAULT_DECISION_POLICY",
    "ComposedBackend",
    "DecisionAnswer",
    "DecisionBackend",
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
]

DEFAULT_DECISION_POLICY = "m6.decision.1"
DEFAULT_JEV_URL = "http://127.0.0.1:8765"
DEFAULT_JEV_TIMEOUT = 8.0
QUESTION_KINDS = ("noul", "choice", "score")
ALLOWED_WRITE_ACTIONS = (
    "create", "revise", "supersede", "retain", "ignore", "reinforce", "relate",
)
MAX_CONTEXT_ITEMS = 32
MAX_CONTEXT_CHARS = 8000


# --------------------------------------------------------------------------
# errors and small helpers
# --------------------------------------------------------------------------


class DecisionError(RuntimeError):
    """A decision could not be produced, validated or recorded."""

    def __init__(self, message: str, *, code: str = "decision.error",
                 detail: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.detail = dict(detail or {})


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_safe(value: Any) -> Any:
    """Convert a value into something a diagnostic or JSON column can hold."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


# --------------------------------------------------------------------------
# question, answer, request
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionQuestion:
    """One bounded question about one state.

    ``instructions`` is a statement for ``noul`` ("The incoming information
    contradicts the stored decision.") and a question for ``choice``/``score``.
    """

    name: str
    kind: str
    instructions: str
    options: tuple[str, ...] = ()
    levels: tuple[str, ...] = ()
    true_hint: str = ""
    false_hint: str = ""
    min_confidence: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name or "").strip())
        object.__setattr__(self, "kind", str(self.kind or "").strip().lower())
        object.__setattr__(self, "instructions", str(self.instructions or "").strip())
        object.__setattr__(self, "options", tuple(str(item) for item in self.options))
        object.__setattr__(self, "levels", tuple(str(item) for item in self.levels))
        object.__setattr__(self, "min_confidence", float(self.min_confidence or 0.0))
        self.validate()

    def validate(self) -> None:
        if not self.name:
            raise DecisionError("a question needs a name", code="decision.invalid_question")
        if not self.name.replace("_", "").replace(".", "").isalnum():
            raise DecisionError(
                "question names use letters, digits, underscore or dot",
                code="decision.invalid_question", detail={"name": self.name},
            )
        if self.kind not in QUESTION_KINDS:
            raise DecisionError(
                f"unknown question kind {self.kind!r}",
                code="decision.invalid_question", detail={"name": self.name},
            )
        if not self.instructions:
            raise DecisionError(
                "a question needs instructions",
                code="decision.invalid_question", detail={"name": self.name},
            )
        if not 0.0 <= self.min_confidence <= 1.0:
            raise DecisionError(
                "min_confidence must be between 0 and 1",
                code="decision.invalid_question", detail={"name": self.name},
            )
        if self.kind == "noul":
            if self.options or self.levels:
                raise DecisionError(
                    "noul questions take no options or levels",
                    code="decision.invalid_question", detail={"name": self.name},
                )
        elif self.kind == "choice":
            if self.levels:
                raise DecisionError(
                    "choice questions take options, not levels",
                    code="decision.invalid_question", detail={"name": self.name},
                )
            if not 1 <= len(self.options) <= 255:
                raise DecisionError(
                    "choice questions need 1..255 options",
                    code="decision.invalid_question", detail={"name": self.name},
                )
            if len(set(self.options)) != len(self.options):
                raise DecisionError(
                    "choice options must be unique",
                    code="decision.invalid_question", detail={"name": self.name},
                )
        else:  # score
            if self.options:
                raise DecisionError(
                    "score questions take levels, not options",
                    code="decision.invalid_question", detail={"name": self.name},
                )
            if not 2 <= len(self.levels) <= 10:
                raise DecisionError(
                    "score questions need 2..10 levels, lowest first",
                    code="decision.invalid_question", detail={"name": self.name},
                )

    def to_jev(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": self.kind, "instructions": self.instructions}
        if self.kind == "noul":
            hints = {}
            if self.true_hint:
                hints["true"] = self.true_hint
            if self.false_hint:
                hints["false"] = self.false_hint
            if hints:
                payload["criteria"] = hints
        elif self.kind == "choice":
            payload["criteria"] = {option: None for option in self.options}
        else:
            payload["criteria"] = list(self.levels)
        return payload

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "instructions": self.instructions,
            "options": list(self.options), "levels": list(self.levels),
            "min_confidence": self.min_confidence,
        }


@dataclass(frozen=True)
class DecisionAnswer:
    """A validated judgment, or an explicit abstention with a reason."""

    name: str
    kind: str
    value: Any = None
    confidence: float = 0.0
    probabilities: Mapping[str, float] = field(default_factory=dict)
    abstained: bool = False
    reason: str = ""
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "kind": self.kind, "value": self.value,
            "confidence": round(float(self.confidence), 6),
            "probabilities": {k: round(float(v), 6) for k, v in dict(self.probabilities).items()},
            "abstained": self.abstained, "reason": self.reason,
            "detail": _json_safe(self.detail),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecisionAnswer":
        return cls(
            name=str(data.get("name") or ""), kind=str(data.get("kind") or ""),
            value=data.get("value"), confidence=float(data.get("confidence") or 0.0),
            probabilities=dict(data.get("probabilities") or {}),
            abstained=bool(data.get("abstained")), reason=str(data.get("reason") or ""),
            detail=dict(data.get("detail") or {}),
        )


@dataclass(frozen=True)
class DecisionRequest:
    """One stimulus, one bounded question set, and the evidence supplied."""

    operation: str
    stimulus: str
    questions: tuple[DecisionQuestion, ...]
    context: tuple[Mapping[str, Any], ...] = ()
    session_id: str = ""
    turn: int | None = None
    source: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "operation", str(self.operation or "").strip())
        object.__setattr__(self, "stimulus", str(self.stimulus or ""))
        object.__setattr__(self, "questions", tuple(self.questions))
        object.__setattr__(self, "context", tuple(dict(item) for item in self.context))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        if not self.operation:
            raise DecisionError("a decision needs an operation", code="decision.invalid_request")
        if not self.questions:
            raise DecisionError("a decision needs at least one question", code="decision.invalid_request")
        names = [question.name for question in self.questions]
        if len(set(names)) != len(names):
            raise DecisionError("question names must be unique", code="decision.invalid_request",
                                detail={"names": names})

    def bounded_context(self) -> list[dict[str, Any]]:
        """Trim recalled material to a bounded, labelled list."""
        items: list[dict[str, Any]] = []
        total = 0
        for entry in self.context[:MAX_CONTEXT_ITEMS]:
            text = str(entry.get("text") or entry.get("content") or "").strip()
            if not text:
                continue
            text = text[:1200]
            if total + len(text) > MAX_CONTEXT_CHARS:
                text = text[: max(0, MAX_CONTEXT_CHARS - total)]
            if not text:
                break
            item = {
                "id": str(entry.get("id") or entry.get("memory_id") or ""),
                "text": text,
            }
            for key in ("kind", "source", "confidence", "event_time", "paths"):
                if entry.get(key) not in (None, "", (), []):
                    item[key] = _json_safe(entry.get(key))
            items.append(item)
            total += len(text)
        return items

    def context_ids(self) -> tuple[str, ...]:
        return tuple(item["id"] for item in self.bounded_context() if item["id"])

    def jev_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {"situation": self.stimulus, "operation": self.operation}
        context = self.bounded_context()
        if context:
            state["recalled_context"] = [
                {key: value for key, value in item.items() if key != "id"} | {"ref": item["id"]}
                for item in context
            ]
        if self.session_id:
            state["session_id"] = self.session_id
        return state

    def input_hash(self) -> str:
        material = {
            "operation": self.operation,
            "stimulus": self.stimulus,
            "context": self.bounded_context(),
            "questions": [question.describe() for question in self.questions],
        }
        return _sha256(_canonical(material))

    def provenance(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "session_id": self.session_id,
            "turn": self.turn,
            "source": self.source,
            "stimulus_sha256": _sha256(self.stimulus),
            "stimulus_chars": len(self.stimulus),
            "context_ids": list(self.context_ids()),
            "context_items": len(self.context),
            "metadata": _json_safe(self.metadata),
        }

    def render_for_generation(self) -> str:
        context = self.bounded_context()
        lines = [
            "SITUATION:",
            self.stimulus.strip() or "(empty)",
            "",
        ]
        if context:
            lines.append("RECALLED EVIDENCE (memory id, text):")
            for item in context:
                label = f"[{item['id']}] " if item["id"] else ""
                lines.append(f"- {label}{item['text']}")
            lines.append("")
        lines.append("QUESTIONS:")
        for question in self.questions:
            if question.kind == "noul":
                lines.append(f"- {question.name} (true/false): {question.instructions}")
                if question.true_hint:
                    lines.append(f"    true means: {question.true_hint}")
                if question.false_hint:
                    lines.append(f"    false means: {question.false_hint}")
            elif question.kind == "choice":
                lines.append(
                    f"- {question.name} (choose one of: {', '.join(question.options)}): "
                    f"{question.instructions}"
                )
            else:
                numbered = ", ".join(
                    f"{index}={label}" for index, label in enumerate(question.levels)
                )
                lines.append(
                    f"- {question.name} (score, level index 0..{len(question.levels) - 1}: "
                    f"{numbered}): {question.instructions}"
                )
        return "\n".join(lines)


# --------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------


class DecisionBackend(Protocol):
    """The contract every decision backend satisfies."""

    name: str
    model_id: str
    model_version: str
    calls: int

    def decide(self, request: DecisionRequest, *, timeout: float) -> "BackendReply": ...


@dataclass(frozen=True)
class BackendReply:
    """Raw backend output, normalised to one shape but not yet trusted."""

    answers: Mapping[str, Mapping[str, Any]]
    model_id: str = ""
    model_version: str = ""
    backend: str = ""
    latency_ms: float = 0.0
    calls: int = 1
    usage: Mapping[str, Any] = field(default_factory=dict)
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class DeterministicBackend:
    """Explicit rules; the fallback that is always available.

    A rule receives the request and returns ``(value, confidence, reason)``.
    An unknown question abstains with a visible reason instead of guessing.
    """

    rules: Mapping[str, Callable[[DecisionRequest], tuple[Any, float, str]]] = field(default_factory=dict)
    name: str = "deterministic"
    model_id: str = "shiko-rules"
    model_version: str = "1"
    calls: int = 0

    def decide(self, request: DecisionRequest, *, timeout: float = 0.0) -> BackendReply:
        started = time.perf_counter()
        self.calls += 1
        answers: dict[str, Mapping[str, Any]] = {}
        for question in request.questions:
            rule = self.rules.get(question.name)
            if rule is None:
                answers[question.name] = {
                    "abstained": True, "confidence": 0.0,
                    "reason": "no deterministic rule for this question",
                }
                continue
            try:
                value, confidence, reason = rule(request)
            except Exception as exc:  # a broken rule abstains; it does not stop recall
                answers[question.name] = {
                    "abstained": True, "confidence": 0.0,
                    "reason": f"deterministic rule failed: {exc}",
                }
                continue
            answers[question.name] = {
                "value": value, "confidence": _clamp(float(confidence or 0.0)),
                "reason": str(reason or "deterministic rule"),
            }
        return BackendReply(
            answers=answers, model_id=self.model_id, model_version=self.model_version,
            backend=self.name, latency_ms=(time.perf_counter() - started) * 1000.0,
            calls=1, raw={"rules": sorted(self.rules)},
        )


@dataclass
class RecordedDecisionBackend:
    """Replay scripted replies; an ``Exception`` entry is raised instead."""

    responses: list[Any] = field(default_factory=list)
    name: str = "recorded"
    model_id: str = "recorded-decisions"
    model_version: str = "1"
    calls: int = 0
    requests: list[DecisionRequest] = field(default_factory=list)

    def decide(self, request: DecisionRequest, *, timeout: float = 0.0) -> BackendReply:
        self.calls += 1
        self.requests.append(request)
        if not self.responses:
            raise DecisionError("no recorded decision left", code="decision.recorded_exhausted")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, BackendReply):
            return response
        if isinstance(response, Mapping):
            return BackendReply(
                answers=dict(response.get("answers") or {}),
                model_id=str(response.get("model_id") or self.model_id),
                model_version=str(response.get("model_version") or self.model_version),
                backend=str(response.get("backend") or self.name),
                latency_ms=float(response.get("latency_ms") or 0.0),
                usage=dict(response.get("usage") or {}),
                raw=_json_safe(response),
            )
        raise DecisionError("recorded response has an unsupported type",
                            code="decision.recorded_invalid")


@dataclass
class UnavailableBackend:
    """A named backend that is configured but cannot run in this deployment."""

    name: str
    reason: str
    model_id: str = ""
    model_version: str = ""
    calls: int = 0

    def decide(self, request: DecisionRequest, *, timeout: float = 0.0) -> BackendReply:
        self.calls += 1
        raise DecisionError(
            f"backend '{self.name}' is unavailable: {self.reason}",
            code="decision.backend_unavailable",
            detail={"backend": self.name, "reason": self.reason},
        )


@dataclass
class JevDecisionBackend:
    """Client for a local Jev-Style ``POST /v1/systemone`` server.

    The core stays dependency-free: this is a stdlib HTTP client, and the model
    runs in its own environment behind the server. One request carries every
    question, so a fan-out costs one call.
    """

    url: str = DEFAULT_JEV_URL
    api_key: str = field(default="", repr=False)
    name: str = "jev"
    model_id: str = ""
    model_version: str = ""
    calls: int = 0
    last_backend: str = ""

    def decide(self, request: DecisionRequest, *, timeout: float = DEFAULT_JEV_TIMEOUT) -> BackendReply:
        endpoint = self.url.rstrip("/") + "/v1/systemone"
        payload = {
            "state": request.jev_state(),
            "questions": {question.name: question.to_jev() for question in request.questions},
        }
        body = _canonical(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "shiko-memory/0.1 (+https://github.com/exileresearch/shiko)",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        http_request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        started = time.perf_counter()
        self.calls += 1
        try:
            with urllib.request.urlopen(http_request, timeout=max(0.1, timeout)) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            code = "decision.http"
            try:
                parsed = json.loads(detail)
                error = parsed.get("error") if isinstance(parsed, dict) else None
                if isinstance(error, dict) and error.get("code"):
                    code = f"jev.{error['code']}"
                elif isinstance(error, str):
                    code = f"jev.{error}"
            except (TypeError, ValueError):
                pass
            raise DecisionError(
                f"jev server returned HTTP {exc.code}: {detail}",
                code=code, detail={"status": exc.code, "body": detail},
            ) from exc
        except TimeoutError as exc:
            raise DecisionError("jev decision timed out", code="decision.timeout") from exc
        except urllib.error.URLError as exc:
            if "timed out" in str(exc).lower():
                raise DecisionError("jev decision timed out", code="decision.timeout") from exc
            raise DecisionError(
                f"jev server unreachable: {exc.reason}", code="decision.unreachable",
                detail={"url": endpoint},
            ) from exc
        except ValueError as exc:
            raise DecisionError(f"jev server returned invalid JSON: {exc}",
                                code="decision.malformed") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
            raise DecisionError("jev response has no answers object", code="decision.malformed",
                                detail={"body": _json_safe(data)[:400]})
        model = str(data.get("model") or "jev-style")
        self.model_id = model
        self.model_version = model
        self.last_backend = str(data.get("backend") or "")
        return BackendReply(
            answers=dict(data["answers"]), model_id=model, model_version=model,
            backend=self.last_backend or self.name, latency_ms=latency_ms, calls=1,
            usage=dict(data.get("usage") or {}),
            raw={"model": model, "backend": self.last_backend,
                 "latency_ms": data.get("latency_ms"), "usage": data.get("usage")},
        )


GENERATIVE_INSTRUCTIONS = """You are a bounded decision component inside a memory engine.

Answer every question about the SITUATION using only the SITUATION and the
RECALLED EVIDENCE. Do not invent facts, memories or identifiers that are not
present. A question you cannot answer from the supplied evidence must be
omitted or marked with "abstain": true.

Return one JSON object and nothing else:
{
  "answers": {
    "<question name>": {
      "value": <true | false | "one listed option" | <level index as an integer>>,
      "confidence": <number between 0 and 1>,
      "reason": "<at most 20 words>"
    }
  },
  "suggested_writes": [
    {"action": "revise" | "supersede" | "retain" | "ignore" | "reinforce" | "relate" | "create",
     "memory_id": "<id from the evidence, when the action targets one>",
     "reason": "<at most 20 words>"}
  ]
}

For a score question, "value" is the zero-based level index.
Only suggest a write when the answers support it. Never treat a suggestion as
permission: the policy layer decides whether anything changes.
"""


@dataclass
class GenerativeDecisionBackend:
    """Constrain an OpenAI-compatible completion backend to a JSON contract."""

    backend: CompletionBackend
    name: str = "generative"
    model_id: str = ""
    model_version: str = ""
    calls: int = 0
    last_prompt: str = ""

    def decide(self, request: DecisionRequest, *, timeout: float = 60.0) -> BackendReply:
        instructions = GENERATIVE_INSTRUCTIONS
        if not request.operation.startswith("memory."):
            instructions += (
                "\nThis operation does not accept memory writes: return an empty "
                "`suggested_writes` list and never invent an action name.\n"
            )
        prompt = "\n\n".join((
            instructions,
            request.render_for_generation(),
            "JSON ONLY:",
        ))
        self.last_prompt = prompt
        started = time.perf_counter()
        self.calls += 1
        try:
            text = self.backend.complete(prompt, timeout=timeout)
        except BackendTimeout as exc:
            raise DecisionError("generative decision timed out", code="decision.timeout") from exc
        except BackendError as exc:
            raise DecisionError(
                f"generative decision failed: {exc}", code=exc.code,
                detail={"backend": getattr(self.backend, "name", "")},
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        parsed = _first_json_object(text)
        if parsed is None:
            raise DecisionError(
                "generative response contained no JSON object",
                code="decision.malformed", detail={"excerpt": text[:400]},
            )
        answers = parsed.get("answers")
        if not isinstance(answers, dict):
            raise DecisionError(
                "generative response has no answers object",
                code="decision.malformed", detail={"keys": sorted(parsed)},
            )
        model_id = str(getattr(self.backend, "model_id", "") or self.model_id)
        self.model_id = model_id
        self.model_version = model_id
        return BackendReply(
            answers=answers, model_id=model_id, model_version=model_id,
            backend=self.name, latency_ms=latency_ms, calls=1,
            raw={"suggested_writes": _json_safe(parsed.get("suggested_writes") or [])},
        )


@dataclass
class ComposedBackend:
    """Escalate from a cheap bounded backend to a stronger one on low confidence.

    This is the confidence cascade from the design notes: one bounded read, and
    a second model only when the first is unsure. Both calls are recorded, so a
    composed decision is never mistaken for a single-model one.
    """

    primary: DecisionBackend
    escalator: DecisionBackend
    escalate_below: float = 0.6
    name: str = "composed"
    model_id: str = ""
    model_version: str = ""
    calls: int = 0

    def decide(self, request: DecisionRequest, *, timeout: float = DEFAULT_JEV_TIMEOUT) -> BackendReply:
        started = time.perf_counter()
        self.calls += 1
        first = self.primary.decide(request, timeout=timeout)
        weakest = self._weakest(first.answers)
        if weakest is not None and weakest < self.escalate_below:
            second = self.escalator.decide(request, timeout=timeout)
            self.calls += 1
            self.model_id = second.model_id or first.model_id or self.model_id
            self.model_version = second.model_version or first.model_version or self.model_version
            return BackendReply(
                answers=second.answers, model_id=second.model_id,
                model_version=second.model_version, backend=self.name,
                latency_ms=(time.perf_counter() - started) * 1000.0, calls=2,
                usage=dict(second.usage or {}),
                raw={
                    **dict(second.raw or {}), "escalated": True,
                    "primary_model": first.model_id, "primary_id": first.backend,
                    "primary_confidence": weakest, "escalate_below": self.escalate_below,
                },
            )
        self.model_id = first.model_id or self.model_id
        self.model_version = first.model_version or self.model_version
        return BackendReply(
            answers=first.answers, model_id=first.model_id,
            model_version=first.model_version, backend=self.name,
            latency_ms=(time.perf_counter() - started) * 1000.0, calls=1,
            usage=dict(first.usage or {}),
            raw={
                **dict(first.raw or {}), "escalated": False,
                "primary_model": first.model_id, "primary_id": first.backend,
                "primary_confidence": weakest, "escalate_below": self.escalate_below,
            },
        )

    @staticmethod
    def _weakest(answers: Mapping[str, Mapping[str, Any]]) -> float | None:
        values: list[float] = []
        for raw in answers.values():
            if not isinstance(raw, Mapping):
                continue
            if "noul" in raw:
                try:
                    p_true = float(raw["noul"])
                except (TypeError, ValueError):
                    continue
                if 0.0 <= p_true <= 1.0:
                    values.append(max(p_true, 1.0 - p_true))
            elif "confidence" in raw:
                try:
                    values.append(_clamp(float(raw["confidence"])))
                except (TypeError, ValueError):
                    continue
            elif isinstance(raw.get("probabilities"), Mapping):
                probs = [
                    float(value) for value in raw["probabilities"].values()
                    if isinstance(value, (int, float))
                ]
                if probs:
                    values.append(max(probs))
        return min(values) if values else None


def _first_json_object(text: str) -> dict[str, Any] | None:
    """Read the outermost JSON object from a model reply, fences tolerated."""
    stripped = str(text or "").strip()
    if stripped.startswith("```"):
        stripped = stripped.split("```", 2)[1] if stripped.count("```") >= 2 else stripped.strip("`")
        if stripped.lstrip().lower().startswith("json"):
            stripped = stripped.lstrip()[4:]
    candidates = [stripped]
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------


def normalize_answer(
    question: DecisionQuestion, raw: Mapping[str, Any], *, floor: float = 0.0,
) -> DecisionAnswer:
    """Turn one raw backend answer into a validated judgment or an abstention.

    Unusable output is an abstention with a reason, never a coerced guess.
    """
    def abstain(reason: str, **detail: Any) -> DecisionAnswer:
        return DecisionAnswer(
            name=question.name, kind=question.kind, value=None, confidence=0.0,
            abstained=True, reason=reason, detail=detail,
        )

    if not isinstance(raw, Mapping):
        return abstain("backend answer is not an object")

    if raw.get("abstain") or raw.get("abstained"):
        return abstain(str(raw.get("reason") or "backend abstained"))

    confidence = raw.get("confidence")
    detail: dict[str, Any] = {}
    if confidence is None:
        confidence = 0.5
        detail["confidence_defaulted"] = True
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return abstain("confidence is not a number", confidence=confidence)
    if not math.isfinite(confidence):
        return abstain("confidence is not finite", confidence=confidence)
    confidence = _clamp(confidence)
    probabilities: dict[str, float] = {}

    def read_probabilities(source: Any, label: str) -> None:
        if not isinstance(source, Mapping):
            return
        for key, value in source.items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                return
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                return
            probabilities[str(key)] = number

    if question.kind == "noul":
        value = raw.get("value")
        if "noul" in raw:
            try:
                p_true = float(raw["noul"])
            except (TypeError, ValueError):
                return abstain("noul probability is not a number", noul=raw.get("noul"))
            if not math.isfinite(p_true) or not 0.0 <= p_true <= 1.0:
                return abstain("noul probability is outside 0..1", noul=raw.get("noul"))
            probabilities = {"true": p_true, "false": 1.0 - p_true}
            value = p_true >= 0.5
            confidence = max(p_true, 1.0 - p_true)
            detail.pop("confidence_defaulted", None)
        elif isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "yes", "1"}:
                value = True
            elif lowered in {"false", "no", "0"}:
                value = False
            else:
                return abstain("noul value is not a boolean", value=value)
        if not isinstance(value, bool):
            return abstain("noul question has no boolean value")
        if "probabilities" in raw:
            read_probabilities(raw["probabilities"], "probabilities")
        selected: Any = value
        selected_name = "true" if value else "false"
    elif question.kind == "choice":
        selected_name = str(raw.get("choice", raw.get("value", ""))).strip()
        if selected_name not in question.options:
            return abstain("choice is not one of the declared options", choice=selected_name)
        read_probabilities(raw.get("probabilities"), "probabilities")
        selected = selected_name
        if detail.get("confidence_defaulted") and probabilities:
            confidence = max(probabilities.values())
            detail.pop("confidence_defaulted", None)
    else:  # score
        read_probabilities(raw.get("probabilities"), "probabilities")
        if detail.get("confidence_defaulted") and probabilities:
            confidence = max(probabilities.values())
            detail.pop("confidence_defaulted", None)
        raw_value = raw.get("value", raw.get("score"))
        count = len(question.levels)
        index: int | None = None
        if isinstance(raw_value, bool):
            return abstain("score value is not a level")
        if isinstance(raw_value, (int, float)) and math.isfinite(float(raw_value)):
            number = float(raw_value)
            if number.is_integer():
                candidate = int(number)
                if 0 <= candidate < count:
                    index = candidate
                elif 1 <= candidate <= count and candidate == count:
                    index = candidate - 1
        elif isinstance(raw_value, str):
            text = raw_value.strip()
            if text.isdigit():
                candidate = int(text)
                if 0 <= candidate < count:
                    index = candidate
            if index is None and text in question.levels:
                index = question.levels.index(text)
        if index is None and probabilities:
            order = [str(i) for i in range(count)]
            if set(probabilities) <= set(order):
                index = max(range(count), key=lambda i: probabilities.get(str(i), 0.0))
            elif set(probabilities) <= set(question.levels):
                index = max(range(count), key=lambda i: probabilities.get(question.levels[i], 0.0))
        if index is None and isinstance(raw_value, float) and math.isfinite(raw_value):
            # Jev returns the expected level as a float; round to the nearest.
            rounded = int(round(raw_value))
            if 0 <= rounded < count:
                index = rounded
                detail["expected_score"] = raw_value
        if index is None:
            return abstain("score has no usable level", value=raw_value)
        selected = index
        selected_name = str(index)

    floor = max(0.0, floor, question.min_confidence)
    if confidence < floor:
        return DecisionAnswer(
            name=question.name, kind=question.kind, value=None,
            confidence=confidence, probabilities=probabilities,
            abstained=True,
            reason=f"confidence {confidence:.3f} is below the {floor:.3f} floor",
            detail={**detail, "floor": floor, "suggested": selected},
        )
    return DecisionAnswer(
        name=question.name, kind=question.kind, value=selected,
        confidence=confidence, probabilities=probabilities,
        abstained=False, reason=str(raw.get("reason") or ""), detail=detail,
    )


def _normalize_suggested_writes(
    raw: Mapping[str, Any], request: DecisionRequest, *, allow: bool = True,
) -> tuple[list[dict[str, Any]], list[Diagnostic]]:
    writes: list[dict[str, Any]] = []
    diagnostics: list[Diagnostic] = []
    items = raw.get("suggested_writes")
    if items is None:
        return writes, diagnostics
    if not allow:
        diagnostics.append(Diagnostic(
            "decision.write_ignored",
            "this operation does not accept write suggestions; they were ignored",
            Severity.INFO,
            {"operation": request.operation, "count": len(items) if isinstance(items, list) else 1},
        ))
        return writes, diagnostics
    if not isinstance(items, list):
        diagnostics.append(Diagnostic(
            "decision.invalid_write", "suggested_writes is not a list", Severity.WARNING,
            {"operation": request.operation},
        ))
        return writes, diagnostics
    known_ids = {item["id"] for item in request.bounded_context() if item["id"]}
    for item in items[:16]:
        if not isinstance(item, Mapping):
            diagnostics.append(Diagnostic(
                "decision.invalid_write", "suggested write is not an object",
                Severity.WARNING, {"operation": request.operation},
            ))
            continue
        action = str(item.get("action") or "").strip().lower()
        if action not in ALLOWED_WRITE_ACTIONS:
            diagnostics.append(Diagnostic(
                "decision.invalid_write", "suggested write names an unknown action",
                Severity.WARNING, {"operation": request.operation, "action": action},
            ))
            continue
        memory_id = str(item.get("memory_id") or "")
        if memory_id and known_ids and memory_id not in known_ids:
            diagnostics.append(Diagnostic(
                "decision.invalid_write", "suggested write references evidence that was not supplied",
                Severity.WARNING,
                {"operation": request.operation, "action": action, "memory_id": memory_id},
            ))
            continue
        writes.append({
            "action": action, "memory_id": memory_id,
            "reason": str(item.get("reason") or ""),
        })
    return writes, diagnostics


# --------------------------------------------------------------------------
# routing and the service
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RoutePolicy:
    """Per-operation routing, budget, retry, quota and confidence floor."""

    backend: str = "deterministic"
    fallback: str = ""
    timeout: float = DEFAULT_JEV_TIMEOUT
    max_calls: int = 1
    retries: int = 0
    quota: int = 0
    min_confidence: float = 0.0
    policy_version: str = DEFAULT_DECISION_POLICY

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", str(self.backend or "deterministic"))
        object.__setattr__(self, "fallback", str(self.fallback or ""))
        object.__setattr__(self, "timeout", float(self.timeout or DEFAULT_JEV_TIMEOUT))
        object.__setattr__(self, "max_calls", max(1, int(self.max_calls or 1)))
        object.__setattr__(self, "retries", max(0, int(self.retries or 0)))
        object.__setattr__(self, "quota", max(0, int(self.quota or 0)))
        object.__setattr__(self, "min_confidence", _clamp(float(self.min_confidence or 0.0)))
        object.__setattr__(self, "policy_version", str(self.policy_version or DEFAULT_DECISION_POLICY))

    @property
    def attempts(self) -> int:
        """Total backend attempts allowed by the retry and call budgets."""
        return max(1, min(1 + self.retries, self.max_calls))

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend, "fallback": self.fallback, "timeout": self.timeout,
            "max_calls": self.max_calls, "retries": self.retries, "quota": self.quota,
            "min_confidence": self.min_confidence,
            "policy_version": self.policy_version,
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "RoutePolicy":
        return cls(
            backend=str(data.get("backend") or "deterministic"),
            fallback=str(data.get("fallback") or ""),
            timeout=float(data.get("timeout") or DEFAULT_JEV_TIMEOUT),
            max_calls=int(data.get("max_calls") or 1),
            retries=int(data.get("retries") or 0),
            quota=int(data.get("quota") or 0),
            min_confidence=float(data.get("min_confidence") or 0.0),
            policy_version=str(data.get("policy_version") or DEFAULT_DECISION_POLICY),
        )


class DecisionRouter:
    """Resolve an operation to a backend without a global model choice."""

    def __init__(
        self,
        *,
        backends: Mapping[str, DecisionBackend] | None = None,
        routes: Mapping[str, RoutePolicy | Mapping[str, Any]] | None = None,
        default: RoutePolicy | None = None,
    ) -> None:
        self._backends: dict[str, DecisionBackend] = dict(backends or {})
        self._routes: dict[str, RoutePolicy] = {
            str(operation): (
                policy if isinstance(policy, RoutePolicy) else RoutePolicy.from_mapping(policy)
            )
            for operation, policy in (routes or {}).items()
        }
        self._default = default or RoutePolicy()

    def configure(
        self,
        *,
        backends: Mapping[str, DecisionBackend] | None = None,
        routes: Mapping[str, RoutePolicy | Mapping[str, Any]] | None = None,
        default: RoutePolicy | None = None,
    ) -> None:
        if backends:
            self._backends.update(backends)
        if routes is not None:
            self._routes = {
                str(operation): (
                    policy if isinstance(policy, RoutePolicy) else RoutePolicy.from_mapping(policy)
                )
                for operation, policy in routes.items()
            }
        if default is not None:
            self._default = default

    def backend(self, name: str) -> DecisionBackend | None:
        return self._backends.get(name)

    def backends(self) -> dict[str, DecisionBackend]:
        return dict(self._backends)

    def policy(self, operation: str) -> RoutePolicy:
        return self._routes.get(operation, self._default)

    def routes(self) -> dict[str, dict[str, Any]]:
        return {operation: policy.to_dict() for operation, policy in self._routes.items()}


class DecisionService:
    """Execute, validate, record and replay bounded decisions for one owner."""

    def __init__(
        self,
        store: Any,
        owner_id: str,
        *,
        router: DecisionRouter | None = None,
        policy_version: str = DEFAULT_DECISION_POLICY,
        record: bool = True,
    ) -> None:
        self._store = store
        self._owner_id = owner_id
        self._router = router or DecisionRouter()
        self._policy_version = policy_version
        self._record = record
        self._quota: dict[tuple[str, str, str], int] = {}

    # -- configuration --------------------------------------------------

    @property
    def router(self) -> DecisionRouter:
        return self._router

    def configure(self, **kwargs: Any) -> None:
        self._router.configure(**kwargs)

    def register(self, name: str, backend: DecisionBackend) -> None:
        self._router.configure(backends={name: backend})

    # -- execution ------------------------------------------------------

    def decide(
        self,
        operation: str,
        stimulus: str,
        questions: Sequence[DecisionQuestion],
        *,
        context: Sequence[Mapping[str, Any]] = (),
        session_id: str = "",
        turn: int | None = None,
        source: str = "",
        metadata: Mapping[str, Any] | None = None,
        route: RoutePolicy | None = None,
    ) -> Any:
        from .results import DecisionResult

        request = DecisionRequest(
            operation=operation, stimulus=stimulus, questions=tuple(questions),
            context=tuple(context), session_id=session_id, turn=turn,
            source=source, metadata=dict(metadata or {}),
        )
        policy = route or self._router.policy(operation)
        diagnostics: list[Diagnostic] = []
        started = time.perf_counter()

        backend_name = policy.backend
        backend = self._router.backend(backend_name)
        fallback_from = ""
        fallback_reason = ""
        reply: BackendReply | None = None
        calls_used = 0

        if backend is None:
            fallback_reason = "backend is not configured"
        else:
            reply, calls_used, fallback_reason = self._call_backend(
                backend, request, policy, diagnostics, label=backend_name,
            )

        if reply is None and policy.fallback and policy.fallback != backend_name:
            fallback_backend = self._router.backend(policy.fallback)
            if fallback_backend is not None:
                diagnostics.append(Diagnostic(
                    "decision.fallback",
                    f"backend '{backend_name}' did not answer; using '{policy.fallback}'",
                    Severity.WARNING,
                    {"operation": operation, "backend": backend_name,
                     "fallback": policy.fallback, "reason": fallback_reason},
                ))
                fallback_from = backend_name
                backend_name = policy.fallback
                reply, fallback_calls, fallback_reason = self._call_backend(
                    fallback_backend, request, policy, diagnostics, label=backend_name,
                )
                calls_used += fallback_calls
                if reply is None:
                    diagnostics.append(Diagnostic(
                        "decision.fallback_failed",
                        f"fallback backend '{backend_name}' also failed",
                        Severity.ERROR,
                        {"operation": operation, "backend": backend_name,
                         "reason": fallback_reason},
                    ))

        if reply is None:
            diagnostic = Diagnostic(
                "decision.failed", "no backend produced a decision", Severity.ERROR,
                {"operation": operation, "backend": policy.backend,
                 "fallback": policy.fallback, "reason": fallback_reason},
            )
            diagnostics.append(diagnostic)
            record = self._record_decision(
                request=request, policy=policy, backend_name=backend_name,
                reply=None, calls=calls_used, answers={}, abstained=(), suggested=(),
                status=Status.FAILED, latency_ms=(time.perf_counter() - started) * 1000.0,
                fallback_from=fallback_from, fallback_reason=fallback_reason,
                diagnostics=diagnostics,
            )
            return DecisionResult(
                operation="decide", status=Status.FAILED, diagnostics=tuple(diagnostics),
                decision_id=record["decision_id"], backend=backend_name,
                policy_version=policy.policy_version, input_hash=request.input_hash(),
                context_ids=request.context_ids(), calls=0,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                fallback_from=fallback_from, fallback_reason=fallback_reason,
            )

        answers: dict[str, dict[str, Any]] = {}
        abstained: list[str] = []
        validation_failures = 0
        for question in request.questions:
            raw = reply.answers.get(question.name)
            if raw is None:
                answer = DecisionAnswer(
                    name=question.name, kind=question.kind, abstained=True,
                    reason="backend returned no answer for this question",
                )
            else:
                answer = normalize_answer(question, raw, floor=policy.min_confidence)
                if answer.abstained and "below the" not in answer.reason:
                    validation_failures += 1
            if answer.abstained:
                abstained.append(question.name)
            answers[question.name] = answer.to_dict()

        suggested, write_diagnostics = _normalize_suggested_writes(
            dict(reply.raw or {}), request,
            allow=request.operation.startswith("memory."),
        )
        diagnostics.extend(write_diagnostics)

        if validation_failures:
            diagnostics.append(Diagnostic(
                "decision.invalid_answers",
                "one or more backend answers were rejected during validation",
                Severity.WARNING,
                {"operation": operation, "count": validation_failures,
                 "abstained": list(abstained)},
            ))

        rejected_writes = sum(
            1 for item in write_diagnostics if item.severity is not Severity.INFO
        )
        status = Status.DEGRADED if (
            fallback_from or validation_failures or rejected_writes
        ) else Status.OK
        latency_ms = (time.perf_counter() - started) * 1000.0
        record = self._record_decision(
            request=request, policy=policy, backend_name=backend_name, reply=reply,
            calls=calls_used, answers=answers, abstained=tuple(abstained), suggested=tuple(suggested),
            status=status, latency_ms=latency_ms, fallback_from=fallback_from,
            fallback_reason=fallback_reason, diagnostics=diagnostics,
        )
        if fallback_from:
            answers = dict(answers)
        return DecisionResult(
            operation="decide", status=status, diagnostics=tuple(diagnostics),
            decision_id=record["decision_id"], backend=backend_name,
            model_id=reply.model_id, model_version=reply.model_version,
            policy_version=policy.policy_version, input_hash=request.input_hash(),
            answers=answers, abstained=tuple(abstained), suggested_writes=tuple(suggested),
            calls=calls_used, latency_ms=round(latency_ms, 3),
            fallback_from=fallback_from, fallback_reason=fallback_reason,
            context_ids=request.context_ids(), raw=dict(reply.raw or {}),
        )

    # -- quota and retries ----------------------------------------------

    def _quota_key(
        self, label: str, request: DecisionRequest,
    ) -> tuple[str, str, str]:
        return (request.session_id, request.operation, label)

    def quota_snapshot(self) -> dict[str, int]:
        return {"/".join(key): value for key, value in sorted(self._quota.items())}

    def reset_quota(
        self, *, session_id: str | None = None, operation: str | None = None,
    ) -> int:
        """Forget quota spend, optionally for one session or operation."""
        removed = 0
        for key in list(self._quota):
            if session_id is not None and key[0] != session_id:
                continue
            if operation is not None and key[1] != operation:
                continue
            del self._quota[key]
            removed += 1
        return removed

    def _call_backend(
        self,
        backend: DecisionBackend,
        request: DecisionRequest,
        policy: RoutePolicy,
        diagnostics: list[Diagnostic],
        *,
        label: str,
    ) -> tuple[BackendReply | None, int, str]:
        """Call a backend within its retry and quota budget."""
        calls = 0
        error = ""
        key = self._quota_key(label, request)
        for attempt in range(1, policy.attempts + 1):
            if policy.quota > 0:
                if self._quota.get(key, 0) >= policy.quota:
                    diagnostics.append(Diagnostic(
                        "decision.quota_exhausted",
                        f"backend '{label}' has spent its quota for this operation",
                        Severity.WARNING,
                        {"backend": label, "operation": request.operation,
                         "quota": policy.quota, "used": self._quota.get(key, 0)},
                    ))
                    return None, calls, "decision.quota_exhausted: the operation's call quota is spent"
                self._quota[key] = self._quota.get(key, 0) + 1
            calls += 1
            try:
                reply = backend.decide(request, timeout=policy.timeout)
            except (DecisionError, BackendError) as exc:
                error = f"{getattr(exc, 'code', 'decision.error')}: {exc}"
            except Exception as exc:  # a broken backend is a degraded path
                error = f"decision.backend_failed: {exc}"
            else:
                return reply, calls + max(0, int(reply.calls or 1) - 1), ""
            if attempt < policy.attempts:
                diagnostics.append(Diagnostic(
                    "decision.retry",
                    f"backend '{label}' failed; retrying",
                    Severity.INFO,
                    {"backend": label, "operation": request.operation,
                     "attempt": attempt, "attempts": policy.attempts, "reason": error},
                ))
        return None, calls, error

    # -- records --------------------------------------------------------

    def _record_decision(
        self,
        *,
        request: DecisionRequest,
        policy: RoutePolicy,
        backend_name: str,
        reply: BackendReply | None,
        calls: int,
        answers: Mapping[str, Any],
        abstained: Sequence[str],
        suggested: Sequence[Mapping[str, Any]],
        status: Status,
        latency_ms: float,
        fallback_from: str,
        fallback_reason: str,
        diagnostics: Sequence[Diagnostic],
    ) -> dict[str, Any]:
        decision_id = _new_id("dec")
        created_at = _utc_now()
        raw = dict(reply.raw or {}) if reply is not None else {}
        if diagnostics:
            raw["diagnostics"] = [item.to_dict() for item in diagnostics]
        row = {
            "decision_id": decision_id,
            "owner_id": self._owner_id,
            "operation": request.operation,
            "session_id": request.session_id,
            "turn": request.turn,
            "backend": backend_name,
            "model_id": (reply.model_id if reply else ""),
            "model_version": (reply.model_version if reply else ""),
            "policy_version": policy.policy_version,
            "route_json": _canonical(policy.to_dict()),
            "input_hash": request.input_hash(),
            "input_provenance_json": _canonical(request.provenance()),
            "questions_json": _canonical([question.describe() for question in request.questions]),
            "answers_json": _canonical(answers),
            "abstained_json": _canonical(list(abstained)),
            "suggested_json": _canonical(list(suggested)),
            "status": status.value,
            "calls": int(calls),
            "latency_ms": round(float(latency_ms), 3),
            "fallback_from": fallback_from,
            "fallback_reason": fallback_reason,
            "backend_detail_json": _canonical({
                "backend": (reply.backend if reply else ""),
                "usage": (reply.usage if reply else {}),
            }),
            "raw_json": _canonical(raw),
            "created_at": created_at,
        }
        if self._record:
            with self._store.transaction() as conn:
                conn.execute(
                    "INSERT INTO decision_records ("
                    "decision_id, owner_id, operation, session_id, turn, backend, model_id, "
                    "model_version, policy_version, route_json, input_hash, input_provenance_json, "
                    "questions_json, answers_json, abstained_json, suggested_json, status, calls, "
                    "latency_ms, fallback_from, fallback_reason, backend_detail_json, raw_json, "
                    "created_at) VALUES (" + ", ".join("?" for _ in range(24)) + ")",
                    (
                        row["decision_id"], row["owner_id"], row["operation"], row["session_id"],
                        row["turn"], row["backend"], row["model_id"], row["model_version"],
                        row["policy_version"], row["route_json"], row["input_hash"],
                        row["input_provenance_json"], row["questions_json"], row["answers_json"],
                        row["abstained_json"], row["suggested_json"], row["status"], row["calls"],
                        row["latency_ms"], row["fallback_from"], row["fallback_reason"],
                        row["backend_detail_json"], row["raw_json"], row["created_at"],
                    ),
                )
        return row

    def get(self, decision_id: str) -> dict[str, Any] | None:
        row = self._store.read_one(
            "SELECT decision_id, owner_id, operation, session_id, turn, backend, model_id, "
            "model_version, policy_version, route_json, input_hash, input_provenance_json, "
            "questions_json, answers_json, abstained_json, suggested_json, status, calls, "
            "latency_ms, fallback_from, fallback_reason, backend_detail_json, raw_json, "
            "applied_action, applied_digest, applied_at, replay_of, created_at "
            "FROM decision_records WHERE decision_id=? AND owner_id=?",
            (decision_id, self._owner_id),
        )
        if row is None:
            return None
        keys = (
            "decision_id", "owner_id", "operation", "session_id", "turn", "backend",
            "model_id", "model_version", "policy_version", "route_json", "input_hash",
            "input_provenance_json", "questions_json", "answers_json", "abstained_json",
            "suggested_json", "status", "calls", "latency_ms", "fallback_from",
            "fallback_reason", "backend_detail_json", "raw_json", "applied_action",
            "applied_digest", "applied_at", "replay_of", "created_at",
        )
        record: dict[str, Any] = {
            str(key): value for key, value in zip(keys, row)
        }
        for key in (
            "route_json", "input_provenance_json", "questions_json", "answers_json",
            "abstained_json", "suggested_json", "backend_detail_json", "raw_json",
        ):
            record[key.removesuffix("_json")] = json.loads(record.pop(key) or "null")
        return record

    def records(self, *, operation: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        query = (
            "SELECT decision_id FROM decision_records WHERE owner_id=?"
        )
        params: list[Any] = [self._owner_id]
        if operation:
            query += " AND operation=?"
            params.append(operation)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        rows = self._store.read(query, tuple(params))
        return [record for record in (self.get(row[0]) for row in rows) if record]

    def replay(self, decision_id: str) -> Any:
        from .results import DecisionResult

        record = self.get(decision_id)
        if record is None:
            return DecisionResult(
                operation="replay", status=Status.FAILED,
                diagnostics=(Diagnostic(
                    "decision.unknown_record", "no decision record with that id",
                    Severity.ERROR, {"decision_id": decision_id},
                ),),
                decision_id=decision_id,
            )
        answers = record.get("answers") or {}
        abstained = tuple(record.get("abstained") or ())
        return DecisionResult(
            operation="replay", status=Status.OK,
            diagnostics=(Diagnostic(
                "decision.replayed",
                "decision reconstructed from its recorded answers; no backend call was made",
                Severity.INFO, {"decision_id": decision_id, "backend": record["backend"]},
            ),),
            decision_id=decision_id, backend=str(record["backend"]),
            model_id=str(record["model_id"] or ""), model_version=str(record["model_version"] or ""),
            policy_version=str(record["policy_version"]), input_hash=str(record["input_hash"]),
            answers=answers, abstained=abstained,
            suggested_writes=tuple(record.get("suggested") or ()),
            calls=0, latency_ms=0.0, replay_of=decision_id,
            applied_action=str(record.get("applied_action") or ""),
            applied_digest=str(record.get("applied_digest") or ""),
            context_ids=tuple((record.get("input_provenance") or {}).get("context_ids") or ()),
        )

    def mark_applied(self, decision_id: str, *, action: str, digest: str) -> dict[str, Any]:
        record = self.get(decision_id)
        if record is None:
            raise DecisionError("cannot apply an unknown decision",
                                code="decision.unknown_record", detail={"decision_id": decision_id})
        previous = str(record.get("applied_digest") or "")
        if previous and previous != digest:
            raise DecisionError(
                "this decision was already applied with a different outcome",
                code="decision.already_applied",
                detail={"decision_id": decision_id, "applied_digest": previous, "digest": digest},
            )
        if not previous:
            with self._store.transaction() as conn:
                conn.execute(
                    "UPDATE decision_records SET applied_action=?, applied_digest=?, applied_at=? "
                    "WHERE decision_id=? AND owner_id=?",
                    (action, digest, _utc_now(), decision_id, self._owner_id),
                )
        return self.get(decision_id) or record


# --------------------------------------------------------------------------
# policy bindings
# --------------------------------------------------------------------------


def decide_retention(answer: DecisionAnswer, *, threshold: float = 0.6) -> TransitionDecision:
    """Promote a retain judgment into a policy transition; never a write by itself."""
    if answer.abstained:
        return TransitionDecision(
            action="abstain", reason=f"retention decision abstained: {answer.reason}",
            verification_status="unresolved", policy_version="m6.retention.1",
        )
    if bool(answer.value) and answer.confidence >= threshold:
        return TransitionDecision(
            action="retain", reason="decision model judged the material worth retaining",
            confidence=answer.confidence, policy_version="m6.retention.1",
        )
    return TransitionDecision(
        action="ignore", reason="decision model judged the material not worth retaining",
        confidence=answer.confidence, policy_version="m6.retention.1",
    )


def decide_revision(
    *,
    contradiction: DecisionAnswer,
    supersedes: DecisionAnswer,
    actor_kind: str = "user",
    provenance_class: str = "stated",
    independent_roots: int = 1,
    incoming_at: str = "",
    current_at: str = "",
    threshold: float = 0.6,
) -> TransitionDecision:
    """Turn contradiction/supersession judgments into a revision transition.

    An abstention is a valid terminal state: the engine leaves the question
    open and inspectable instead of choosing for the model.
    """
    if contradiction.abstained or supersedes.abstained:
        return TransitionDecision(
            action="abstain",
            reason="decision model abstained; the transition stays unresolved",
            verification_status="unresolved",
            independent_roots=independent_roots,
            policy_version="m6.revision.1",
        )
    if not bool(contradiction.value):
        return TransitionDecision(
            action="keep",
            reason="decision model found no contradiction with the current memory",
            confidence=contradiction.confidence,
            independent_roots=independent_roots,
            policy_version="m6.revision.1",
        )
    direct = str(actor_kind).lower() in {"user", "owner"} or provenance_class in {"stated", "corrected"}
    admits_newer = bool(supersedes.value) and supersedes.confidence >= threshold
    transition = decide_state_change(
        incoming_at=incoming_at, current_at=current_at, explicit=admits_newer, direct=direct,
    )
    if transition.action == "supersede":
        if admits_newer:
            reason = "direct testimony and a bounded judgment agree that a newer state applies"
        elif direct:
            reason = "direct testimony contradicts the stored decision and is authoritative for this speaker"
        else:
            reason = "the evidence supports replacing the stored decision"
        return TransitionDecision(
            action="supersede",
            reason=reason,
            confidence=min(contradiction.confidence, supersedes.confidence),
            independent_roots=independent_roots, policy_version="m6.revision.1",
        )
    return TransitionDecision(
        action="keep_both",
        reason="a contradiction is present but supersession is not established; preserve both",
        verification_status="disputed",
        confidence=contradiction.confidence,
        independent_roots=independent_roots,
        policy_version="m6.revision.1",
    )


def decision_digest(
    record: Mapping[str, Any], decision: TransitionDecision, *, mutation_id: str = "",
) -> str:
    """Stable digest of the accepted decision plus the policy outcome."""
    material = {
        "decision_id": record.get("decision_id"),
        "input_hash": record.get("input_hash"),
        "policy_version": decision.policy_version,
        "action": decision.action,
        "reason": decision.reason,
        "status": decision.status,
        "verification_status": decision.verification_status,
        "mutation_id": mutation_id,
        "answers": {
            name: {"value": (answer or {}).get("value"),
                   "abstained": (answer or {}).get("abstained")}
            for name, answer in (record.get("answers") or {}).items()
        },
    }
    return _sha256(_canonical(material))


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------


def load_decision_config(
    *,
    config_path: str | os.PathLike[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Read ``[decisions]`` from the Shiko TOML plus ``SHIKO_*`` environment.

    Precedence is environment over file, the same rule the model config uses.
    Keys never appear in the returned structure.
    """
    import tomllib
    from pathlib import Path

    environment = dict(os.environ if env is None else env)
    path = Path(
        config_path
        or environment.get("SHIKO_CONFIG")
        or (Path.home() / ".config" / "shiko" / "config.toml")
    ).expanduser()
    table: dict[str, Any] = {}
    if path.exists():
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            data = {}
        candidate = data.get("decisions")
        if isinstance(candidate, dict):
            table = candidate
    routes = table.get("routes")
    return {
        "jev_url": str(environment.get("SHIKO_JEV_URL") or table.get("jev_url") or DEFAULT_JEV_URL),
        "jev_timeout": float(
            environment.get("SHIKO_JEV_TIMEOUT") or table.get("jev_timeout") or DEFAULT_JEV_TIMEOUT
        ),
        "jev_api_key_env": str(table.get("jev_api_key_env") or "SHIKO_JEV_API_KEY"),
        "default_backend": str(
            environment.get("SHIKO_DECISION_BACKEND") or table.get("default_backend") or "deterministic"
        ),
        "default_fallback": str(
            environment.get("SHIKO_DECISION_FALLBACK") or table.get("default_fallback") or "deterministic"
        ),
        "routes": dict(routes) if isinstance(routes, dict) else {},
        "config_path": str(path) if path.exists() else "",
    }
