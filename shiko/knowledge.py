"""Optional read-only knowledge-base search.

The KB is external context, not a canonical memory. It is searched only when the
caller opts in and provides a path, because the location is deployment-specific
(for example a mounted share). A missing path or unreadable file is a visible
disabled/degraded layer, never a silent empty result.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

__all__ = ["KnowledgeBase", "search_knowledge_base"]

_TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml"}
_SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv"}
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class KnowledgeBase:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser()

    def search(self, query: str, *, limit: int = 5, max_files: int = 500) -> list[dict[str, Any]]:
        tokens = [token for token in _TOKEN_RE.findall(str(query or "").lower()) if len(token) > 2]
        if not tokens or not self.root.is_dir():
            return []
        results: list[dict[str, Any]] = []
        visited = 0
        for base, dirs, files in os.walk(self.root, followlinks=False):
            dirs[:] = [name for name in sorted(dirs) if name not in _SKIP_DIRS and not name.startswith(".")]
            for name in sorted(files):
                if visited >= max_files:
                    break
                path = Path(base) / name
                if path.suffix.lower() not in _TEXT_SUFFIXES or not path.is_file():
                    continue
                visited += 1
                try:
                    if path.stat().st_size > 2_000_000:
                        continue
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                lowered = text.lower()
                hits = sum(lowered.count(token) for token in tokens)
                if hits <= 0:
                    continue
                first = min((lowered.find(token) for token in tokens if lowered.find(token) >= 0), default=0)
                start = max(0, first - 100)
                snippet = " ".join(text[start:start + 360].split())
                results.append({
                    "ref": f"kb:{path}:{first}",
                    "path": str(path),
                    "title": path.name,
                    "snippet": snippet,
                    "score": float(hits),
                })
            if visited >= max_files:
                break
        results.sort(key=lambda item: (-item["score"], item["path"]))
        return results[: max(1, int(limit))]


def search_knowledge_base(root: str | Path | None, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
    if root is None:
        return []
    return KnowledgeBase(root).search(query, limit=limit)
