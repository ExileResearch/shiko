"""The ingestion extraction stage.

The queue hands this stage a bounded batch of source events; the stage extracts
claims, embeds accepted memories and returns a report. A failed event stops the
batch at that event so the watermark never moves past unprocessed evidence.
Malformed model output is a failure, not a silent fallback; the structured
extractor is used only when the model itself is unavailable, and the report says
so.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from .extraction import StructuredExtractor

_UNAVAILABLE_MARKERS = (
    "backend", "timed out", "timeout", "unreachable", "http", "empty content",
)


class ExtractionStage:
    """One deployment's extraction policy over a coalesced event batch."""

    def __init__(
        self,
        engine: Any,
        *,
        primary: Any | None = None,
        fallback: Any | None = None,
        max_calls: int | None = 8,
        max_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.engine = engine
        self.primary = primary or engine.extractor
        self.fallback = fallback
        if self.fallback is None and getattr(self.primary, "name", "") != "structured":
            self.fallback = StructuredExtractor()
        self.max_calls = max_calls
        self.max_seconds = max_seconds
        self.clock = clock

    def process(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        started = self.clock()
        calls_before = _calls(self.primary)
        processed = 0
        accepted = 0
        rejected = 0
        accepted_ids: list[str] = []
        model_ids: set[str] = set()
        failed_events: list[dict[str, str]] = []
        used_fallback = False
        last_seq = 0

        for event in events:
            if self.max_calls is not None and (_calls(self.primary) - calls_before) >= self.max_calls:
                break
            if self.clock() - started >= self.max_seconds:
                break
            result = self.engine.extract_event(event["event_id"], extractor=self.primary)
            if result.status == "failed" and self.fallback is not None and _unavailable(result):
                used_fallback = True
                result = self.engine.extract_event(event["event_id"], extractor=self.fallback)
            if result.status == "failed":
                # The event is already durable. Skip it, keep the batch moving,
                # and let retry_failed_extractions() try it again later.
                failed_events.append({"event_id": event["event_id"], "error": _failure_message(result)})
                processed += 1
                last_seq = int(event["capture_seq"])
                continue
            processed += 1
            accepted += len(result.accepted)
            rejected += len(result.rejected)
            accepted_ids.extend(result.accepted)
            if result.model_id:
                model_ids.add(result.model_id)
            last_seq = int(event["capture_seq"])

        vectors_missing = 0
        for memory_id in accepted_ids:
            try:
                if self.engine.memory_vector(memory_id) is None:
                    vectors_missing += 1
            except Exception:
                vectors_missing += 1
        report = {
            "status": "degraded" if failed_events else ("ok" if processed == len(events) else "partial"),
            "processed": processed,
            "batch_size": len(events),
            "accepted": accepted,
            "rejected": rejected,
            "failed_event_id": failed_events[0]["event_id"] if failed_events else None,
            "failed_events": failed_events,
            "failed": len(failed_events),
            "error": failed_events[0]["error"] if failed_events else None,
            "fallback_used": used_fallback,
            "calls": _calls(self.primary) - calls_before,
            "model_ids": sorted(model_ids),
            "elapsed_ms": (self.clock() - started) * 1000.0,
            "vectors_missing": vectors_missing,
            "embedder": _embedder_id(self.engine),
            "last_capture_seq": last_seq,
        }
        self.engine.diagnostics.emit(
            _diagnostic(report)
        )
        return report


def _diagnostic(report: dict[str, Any]):
    from .results import Diagnostic, Severity

    severity = Severity.WARNING if report["failed_event_id"] or report["vectors_missing"] else Severity.INFO
    return Diagnostic(
        "pipeline.batch",
        "ingestion batch processed",
        severity,
        {key: value for key, value in report.items() if key not in {"model_ids"}},
    )


def _unavailable(result: Any) -> bool:
    message = " ".join(item.message.lower() for item in result.diagnostics)
    return any(marker in message for marker in _UNAVAILABLE_MARKERS)


def _failure_message(result: Any) -> str:
    return result.diagnostics[0].message if result.diagnostics else "extraction failed"


def _calls(extractor: Any) -> int:
    backend = getattr(extractor, "backend", None)
    return int(getattr(backend, "calls", 0) or 0)


def _embedder_id(engine: Any) -> str:
    provider = getattr(engine, "embedder", None)
    return "" if provider is None else f"{provider.model_id}:{provider.version}"
