"""Deterministic memory-policy rules for revision and conflict.

The policy layer decides *what kind of transition* the evidence supports. It is
deliberately separate from storage and from the prompt band: a decision here can
be inspected, versioned and replayed, while the canonical rows retain the
evidence and old revisions for audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "MEMORY_TYPES",
    "PROVENANCE_CLASSES",
    "TransitionDecision",
    "classify_provenance",
    "decide_correction",
    "decide_corroboration",
    "decide_state_change",
    "decide_disagreement",
    "content_fingerprint",
    "normalized_tokens",
    "similarity",
]

MEMORY_TYPES = frozenset({
    "fact", "preference", "goal", "decision", "commitment", "instruction",
    "error", "artifact", "observation", "hypothesis", "plan", "state",
})
PROVENANCE_CLASSES = frozenset({"observed", "stated", "inferred", "imported", "corrected", "unknown"})


@dataclass(frozen=True)
class TransitionDecision:
    action: str
    reason: str
    status: str = "active"
    verification_status: str | None = None
    confidence: float | None = None
    independent_roots: int = 0
    requires_corroboration: bool = False
    policy_version: str = "m5.policy.1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action, "reason": self.reason, "status": self.status,
            "verification_status": self.verification_status, "confidence": self.confidence,
            "independent_roots": self.independent_roots,
            "requires_corroboration": self.requires_corroboration,
            "policy_version": self.policy_version,
        }


def classify_provenance(source_kind: str, metadata: Mapping[str, Any] | None = None) -> str:
    """Resolve provenance from an explicit tag or an unambiguous source kind."""
    metadata = metadata or {}
    explicit = str(metadata.get("provenance_class") or "").strip().lower()
    if explicit in PROVENANCE_CLASSES:
        return explicit
    kind = str(source_kind or "").strip().lower()
    if "correction" in kind or kind.endswith(".correction"):
        return "corrected"
    if kind in {"user.message", "hermes.turn.user", "user.statement", "direct.user"}:
        return "stated"
    if kind.startswith("user.") or kind.startswith("hermes.turn.user"):
        return "stated"
    if kind.startswith("import") or kind.startswith("external.import"):
        return "imported"
    if "inferred" in kind or "derived" in kind or "reflection" in kind:
        return "inferred"
    return "unknown"


def decide_correction(
    *, provenance_class: str, actor_kind: str, independent_roots: int,
    current_status: str = "active", confidence: float | None = None,
) -> TransitionDecision:
    """A direct speaker can correct without a second independent observation."""
    direct = str(actor_kind).lower() in {"user", "owner"} or provenance_class in {"stated", "corrected"}
    if not direct:
        return TransitionDecision(
            action="abstain",
            reason="correction is not direct testimony and no independent corroboration was supplied",
            status=current_status,
            verification_status="disputed",
            independent_roots=independent_roots,
            requires_corroboration=True,
        )
    return TransitionDecision(
        action="revise",
        reason="direct testimony is authoritative for this speaker",
        status="active",
        confidence=confidence,
        independent_roots=independent_roots,
        requires_corroboration=False,
    )


def decide_corroboration(independent_roots: int) -> TransitionDecision:
    """Only genuinely independent roots can promote support."""
    if independent_roots >= 2:
        return TransitionDecision(
            action="promote", reason="two independent evidence roots",
            verification_status="supported", independent_roots=independent_roots,
        )
    return TransitionDecision(
        action="hold", reason="a single root cannot promote factual confidence",
        independent_roots=independent_roots,
    )


def decide_state_change(
    *, incoming_at: str, current_at: str | None, explicit: bool = False,
    direct: bool = False,
) -> TransitionDecision:
    """Choose a dated state change only when time or an explicit instruction supports it."""
    later = bool(current_at) and str(incoming_at) > str(current_at)
    if explicit or direct or later:
        return TransitionDecision(
            action="supersede", reason="newer or explicitly corrected state",
        )
    return TransitionDecision(
        action="keep_both", reason="state ordering is unresolved; preserve alternatives",
        verification_status="disputed",
    )


def decide_disagreement(*, independent_roots: int) -> TransitionDecision:
    """Conflicting observers remain addressable; no automatic truth selection."""
    return TransitionDecision(
        action="keep_both", reason="genuine disagreement survives retrieval",
        verification_status="disputed", independent_roots=independent_roots,
    )


def normalized_tokens(text: str) -> tuple[str, ...]:
    import re

    return tuple(
        token for token in re.findall(r"[a-z0-9_]+", str(text or "").lower())
        if len(token) > 2
    )


def content_fingerprint(text: str) -> str:
    import hashlib

    normalized = " ".join(normalized_tokens(text))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def similarity(left: str, right: str) -> dict[str, float]:
    """Deterministic lexical and containment signals; advisory only."""
    a, b = set(normalized_tokens(left)), set(normalized_tokens(right))
    if not a or not b:
        return {"jaccard": 0.0, "containment": 0.0}
    intersection = len(a & b)
    return {
        "jaccard": intersection / len(a | b),
        "containment": intersection / min(len(a), len(b)),
    }
