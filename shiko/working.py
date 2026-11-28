"""Derived working memory for the current turn.

A frame is not a memory store. It is a compact projection of the active session:
goals, entities, recent turns, gaps, pending intentions and affect. It is
rebuilt from canonical state, carries a TTL, and is rendered into a bounded
section of the prompt band. The optional JSON checkpoint is for inspection and
restart only; it is never evidence.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .records import resolve_entity

__all__ = ["WorkingFrame", "build_working_frame"]

_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "what", "when", "where",
    "how", "need", "new", "does", "did", "was", "were", "you", "your", "about",
    "into", "have", "has", "had", "are", "its", "our", "them", "then", "than",
    "but", "not", "can", "could", "would", "still", "there", "here",
}


@dataclass
class WorkingFrame:
    session_id: str
    goal: str = ""
    tasks: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    recent: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    intentions: list[str] = field(default_factory=list)
    affect: dict[str, Any] | None = None
    state: Any = None
    injected_ids: list[str] = field(default_factory=list)
    ttl_seconds: float = 300.0
    built_at: float = field(default_factory=time.time)

    def expired(self, *, now: float | None = None) -> bool:
        return (now or time.time()) - self.built_at > self.ttl_seconds

    def render(self, *, max_tokens: int = 240) -> str:
        lines: list[str] = []
        if self.goal:
            lines.append(f"goal: {self.goal}")
        if self.tasks:
            lines.append("tasks: " + "; ".join(self.tasks[:4]))
        if self.entities:
            lines.append("entities: " + ", ".join(self.entities[:8]))
        if self.recent:
            lines.append("recent: " + " | ".join(self.recent[:3]))
        if self.affect:
            bits = [
                f"{key}={self.affect[key]:.2f}"
                for key in ("valence", "arousal", "dominance")
                if isinstance(self.affect.get(key), (int, float))
            ]
            if bits:
                lines.append("state: " + ", ".join(bits))
        if self.injected_ids:
            lines.append("already injected: " + ", ".join(self.injected_ids[:8]))
        return _fit(lines, max_tokens)

    def gaps_text(self, *, max_tokens: int = 200) -> str:
        return _fit([f"gap: {item}" for item in self.gaps] + [f"intention: {item}" for item in self.intentions], max_tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id, "goal": self.goal, "tasks": list(self.tasks),
            "entities": list(self.entities), "recent": list(self.recent),
            "gaps": list(self.gaps), "intentions": list(self.intentions),
            "affect": dict(self.affect or {}), "state": self.state,
            "injected_ids": list(self.injected_ids), "ttl_seconds": self.ttl_seconds,
        }


def _terms(value: str) -> list[str]:
    return [
        token for token in re.findall(r"[a-z0-9_]+", str(value or "").lower())
        if len(token) > 2 and token not in _STOP
    ]


def _fit(lines: list[str], max_tokens: int) -> str:
    limit = max(20, int(max_tokens)) * 4
    out: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > limit:
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)


def build_working_frame(store: Any, session_id: str, query: str = "") -> WorkingFrame:
    frame = WorkingFrame(session_id=str(session_id or ""))
    if not frame.session_id:
        return frame

    recent = store.read(
        "SELECT content FROM source_events WHERE session_id=? ORDER BY capture_seq DESC LIMIT 4",
        (frame.session_id,),
    )
    frame.recent = [" ".join(str(row[0] or "")[:220].split()) for row in recent if row[0]]

    memory_rows = store.read(
        "SELECT DISTINCT el.memory_id FROM evidence_links el "
        "JOIN source_events se ON se.event_id=el.event_id WHERE se.session_id=?",
        (frame.session_id,),
    )
    memory_ids = [str(row[0]) for row in memory_rows if row[0]]
    if memory_ids:
        placeholders = ",".join("?" for _ in memory_ids)
        params = tuple(memory_ids)
        for encoding, state, goals, tasks in store.read(
            "SELECT encoding_context, state_json, goals_json, tasks_json FROM memory_context "
            f"WHERE memory_id IN ({placeholders}) ORDER BY updated_at DESC LIMIT 4",
            params,
        ):
            if goals:
                frame.goal = frame.goal or _json_text(goals)
            if tasks:
                frame.tasks.extend(_json_list(tasks))
            if encoding and not frame.goal:
                frame.goal = str(encoding)
            if state is not None:
                frame.state = _json_value(state)
        for (intention,) in store.read(
            "SELECT intention FROM memory_intentions "
            f"WHERE memory_id IN ({placeholders}) AND status IN ('pending','active') "
            "ORDER BY priority DESC, created_at LIMIT 5",
            params,
        ):
            if intention:
                frame.intentions.append(str(intention))
        for (questions,) in store.read(
            "SELECT unresolved_questions_json FROM memory_predictions "
            f"WHERE memory_id IN ({placeholders}) AND unresolved_questions_json IS NOT NULL LIMIT 4",
            params,
        ):
            frame.gaps.extend(_json_list(questions))
        affect = store.read_one(
            "SELECT a.valence, a.arousal, a.dominance, a.confidence FROM memory_affect a "
            "JOIN evidence_links el ON el.memory_id=a.memory_id "
            "JOIN source_events se ON se.event_id=el.event_id "
            "WHERE se.session_id=? ORDER BY a.updated_at DESC LIMIT 1",
            (frame.session_id,),
        )
        if affect:
            frame.affect = {
                "valence": affect[0], "arousal": affect[1],
                "dominance": affect[2], "confidence": affect[3],
            }
        try:
            last = store.read_one(
                "SELECT memory_ids_json FROM recall_injections WHERE session_id=? "
                "ORDER BY created_at DESC LIMIT 1", (frame.session_id,),
            )
            if last:
                frame.injected_ids = [str(item) for item in json.loads(last[0] or "[]")][:8]
        except Exception:
            pass

    # Entities explicitly present in the query; ambiguity remains visible as names.
    tokens = _terms(query)
    seen: set[str] = set()
    for token in tokens:
        try:
            resolution = resolve_entity(store, token)
        except Exception:
            continue
        for match in resolution.get("matches", []):
            name = str(match.get("name") or match.get("entity_id"))
            if name and name not in seen:
                seen.add(name)
                frame.entities.append(name)
    if not frame.goal and frame.recent:
        frame.goal = frame.recent[0][:160]
    return frame


def _json_value(value: str) -> Any:
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def _json_list(value: str) -> list[str]:
    parsed = _json_value(value)
    if isinstance(parsed, list):
        return [str(item) for item in parsed if str(item).strip()]
    if isinstance(parsed, str) and parsed.strip():
        return [parsed]
    return []


def _json_text(value: str) -> str:
    parsed = _json_value(value)
    if isinstance(parsed, list):
        return "; ".join(str(item) for item in parsed if str(item).strip())
    return str(parsed or "")
