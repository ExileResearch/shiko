"""Ranking evaluation for recall reranking.

nDCG and false-recall numbers are computed from the same candidate sets the
engine already produced, so a reranker is compared with RRF on identical
material rather than on a regenerated list.

A candidate trace row carries ``base_final`` (the fused score before reranking)
and ``rerank.signal`` (the bounded judgment in ``[-1, 1]``). Any weight can be
replayed offline from that trace:

    score = base_final + weight * signal

That is what makes weight selection honest: the model is called once per cue,
and every candidate weight is scored from the recorded judgments instead of
re-querying the model until one looks good.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

__all__ = [
    "choose_weight",
    "dcg",
    "false_recall",
    "ndcg",
    "rerank_order",
    "sweep_weight",
]


def dcg(grades: Sequence[float]) -> float:
    """Discounted cumulative gain with the exponential gain (2^g - 1)."""
    return sum((2.0 ** float(grade) - 1.0) / math.log2(index + 2)
               for index, grade in enumerate(grades))


def ndcg(ranked: Sequence[str], grades: Mapping[str, float], k: int) -> float:
    """nDCG@k against graded relevance; 0.0 when no relevant document exists."""
    ideal = sorted((float(value) for value in grades.values()), reverse=True)[:k]
    if not ideal or ideal[0] <= 0:
        return 0.0
    actual = [float(grades.get(memory_id, 0.0)) for memory_id in ranked[:k]]
    return dcg(actual) / dcg(ideal)


def false_recall(ranked: Sequence[str], grades: Mapping[str, float], k: int) -> float:
    """1.0 when an *explicitly* irrelevant memory appears in the top k.

    Unlabelled memories are not counted: a cue labels the documents it is about,
    and treating everything else as negative would make false recall a function
    of corpus size rather than of the reranker.
    """
    return 1.0 if any(
        memory_id in grades and float(grades[memory_id]) <= 0.0
        for memory_id in ranked[:k]
    ) else 0.0


def rerank_order(
    candidates: Sequence[Mapping[str, Any]], weight: float,
) -> list[str]:
    """Replay the fused ranking at any rerank weight from a candidate trace."""
    scored: list[tuple[float, str, str]] = []
    for item in candidates:
        memory_id = str(item.get("memory_id") or "")
        base = float(item.get("base_final", item.get("final", 0.0)) or 0.0)
        rerank = item.get("rerank") or {}
        signal = float(rerank.get("signal", 0.0) or 0.0)
        scored.append((base + float(weight) * signal, memory_id, str(item.get("content") or "")))
    scored.sort(key=lambda entry: (-entry[0], entry[2], entry[1]))
    return [memory_id for _, memory_id, _ in scored]


def sweep_weight(
    cue_runs: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    *,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Mean nDCG and false recall at each rerank weight, from recorded traces."""
    table: list[dict[str, Any]] = []
    for weight in weights:
        ndcgs: list[float] = []
        false_recalls: list[float] = []
        for run in cue_runs:
            ranked = rerank_order(run["candidates"], weight)
            ndcgs.append(ndcg(ranked, run["grades"], k))
            false_recalls.append(false_recall(ranked, run["grades"], k))
        table.append({
            "weight": float(weight),
            "cues": len(ndcgs),
            "ndcg": round(sum(ndcgs) / len(ndcgs), 4) if ndcgs else 0.0,
            "false_recall": round(sum(false_recalls) / len(false_recalls), 4) if false_recalls else 0.0,
        })
    return table


def choose_weight(
    table: Sequence[Mapping[str, Any]], *, max_false_recall: float = 0.25,
) -> dict[str, Any]:
    """Highest nDCG among weights whose false recall stays under the bound.

    Ties prefer the smaller weight: less intervention for the same gain. If no
    weight satisfies the bound, return weight 0.0 (pure RRF) rather than the
    least-bad intervention.
    """
    eligible = [
        row for row in table
        if float(row["false_recall"]) <= max_false_recall
    ]
    if not eligible:
        return {"weight": 0.0, "ndcg": 0.0, "false_recall": 0.0, "cues": 0}
    return dict(max(
        eligible,
        key=lambda row: (float(row["ndcg"]), -float(row["weight"])),
    ))
