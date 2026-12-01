"""Assemble the bounded, labelled prompt band from a working frame and recall."""

from __future__ import annotations

import json
from typing import Any

from .working import WorkingFrame

__all__ = ["assemble_band"]

_QUOTAS = {
    "working": 0.15,
    "profile": 0.10,
    "episodes": 0.125,
    "questions": 0.10,
    "memory": 0.40,
    "gaps": 0.125,
}


def assemble_band(
    store: Any, *, session_id: str, frame: WorkingFrame,
    memory_lines: list[str], external_lines: list[str], budget_tokens: int,
) -> tuple[str, dict[str, Any], int]:
    budget = max(20, int(budget_tokens))
    working = frame.render(max_tokens=max(20, int(budget * _QUOTAS["working"])))
    profile = _profile_lines(store, max_tokens=max(20, int(budget * _QUOTAS["profile"])))
    episodes = _episode_lines(store, session_id, max_tokens=max(20, int(budget * _QUOTAS["episodes"])))
    questions = _question_lines(store, max_tokens=max(20, int(budget * _QUOTAS["questions"])))
    memories = _fit(memory_lines + external_lines, max_tokens=max(20, int(budget * _QUOTAS["memory"])))
    gaps = frame.gaps_text(max_tokens=max(20, int(budget * _QUOTAS["gaps"])))

    sections: dict[str, Any] = {
        "working": bool(working), "profile": bool(profile), "episodes": bool(episodes),
        "questions": bool(questions), "memory": bool(memories), "gaps": bool(gaps),
        "budget_tokens": budget,
    }
    blocks: list[str] = []
    if working:
        blocks.append(f"<shiko-working-memory>\n{working}\n</shiko-working-memory>")
    if profile:
        blocks.append(f"<shiko-profile>\n{profile}\n</shiko-profile>")
    if episodes:
        blocks.append(f"<shiko-episodes>\n{episodes}\n</shiko-episodes>")
    if memories:
        blocks.append(f"<shiko-recalled>\n{memories}\n</shiko-recalled>")
    if questions:
        blocks.append(f"<shiko-questions>\n{questions}\n</shiko-questions>")
    if gaps:
        blocks.append(f"<shiko-gaps>\n{gaps}\n</shiko-gaps>")
    text = "\n".join(blocks)
    return text, sections, (len(text) + 3) // 4


def _fit(lines: list[str], *, max_tokens: int) -> str:
    limit = max(20, int(max_tokens)) * 4
    out: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > limit:
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)


def _profile_lines(store: Any, *, max_tokens: int) -> str:
    lines: list[str] = []
    try:
        rows = store.read(
            "SELECT profile_id, name, summary FROM profiles ORDER BY updated_at DESC LIMIT 4"
        )
    except Exception:
        rows = []
    for profile_id, name, summary in rows:
        line = f"profile: {name}" + (f" — {summary}" if summary else "")
        try:
            gaps = [
                str(row[0]) for row in store.read(
                    "SELECT attribute FROM profile_gaps "
                    "WHERE profile_id=? AND status='open' ORDER BY attribute",
                    (profile_id,),
                )
            ]
        except Exception:
            gaps = []
        if gaps:
            line += f" — gaps: {', '.join(gaps)}"
        lines.append(line)
    return _fit(lines, max_tokens=max_tokens)


def _episode_lines(store: Any, session_id: str, *, max_tokens: int) -> str:
    lines: list[str] = []
    try:
        rows = store.read(
            "SELECT episode_id, title, goal, status FROM episodes WHERE session_id=? "
            "ORDER BY started_at DESC LIMIT 4",
            (session_id,),
        )
    except Exception:
        rows = []
    for episode_id, title, goal, status in rows:
        line = f"episode {episode_id}: {title} [{status}]" + (f" — {goal}" if goal else "")
        lines.append(line)
    return _fit(lines, max_tokens=max_tokens)


def _question_lines(store: Any, *, max_tokens: int) -> str:
    """Unresolved work, labelled as work rather than as a fact."""
    lines: list[str] = []
    try:
        rows = store.read(
            "SELECT text, status, priority FROM questions "
            "WHERE status IN ('open', 'investigating', 'blocked') "
            "ORDER BY priority DESC, created_at DESC LIMIT 3"
        )
    except Exception:
        rows = []
    for text, status, priority in rows:
        lines.append(f"unresolved [{status}, p={float(priority):.2f}]: {text}")
    return _fit(lines, max_tokens=max_tokens)
