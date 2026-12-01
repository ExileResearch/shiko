"""Metamemory and curiosity: an inspectable estimate of what Shiko does not know.

Metamemory is knowledge about stored knowledge: coverage, recall difficulty,
familiarity, open gaps and unresolved questions. Curiosity is a **signal**, not
an action: it ranks unresolved work by expected value so a caller can decide
whether asking, investigating or waiting is worth it. The engine never executes
a tool from a curiosity score.

A curiosity estimate has four inputs:

* ``expected_gain`` — how load-bearing the answer is (how many memories point
  at the gap);
* ``uncertainty`` — how unknown the attribute currently is;
* ``novelty`` — how rarely the attribute appears elsewhere;
* ``cost`` — interruption or investigation cost.

    score = gain * uncertainty * (0.5 + 0.5 * novelty) / (1 + cost)

The score is written to the question's ``priority`` and mirrored onto the
contributing memories' prediction rows as ``knowledge_gap`` / ``curiosity`` /
``unresolved_questions``. When a gap is resolved the mirror is cleared, so a
later rebuild does not resurrect the signal.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

__all__ = [
    "CURIOSITY_POLICY",
    "curiosity_score",
    "estimate",
    "ranking",
    "refresh",
    "snapshot",
]

CURIOSITY_POLICY = "m7.curiosity.1"
MEMORY_KINDS = ("episodic", "semantic", "procedural", "commitment", "profile", "reflection")


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def curiosity_score(
    *, expected_gain: float, uncertainty: float, novelty: float, cost: float = 0.1,
) -> float:
    """Bounded expected-value score for one unresolved question."""
    value = _clamp(expected_gain) * _clamp(uncertainty) * (0.5 + 0.5 * _clamp(novelty))
    return _clamp(value / (1.0 + max(0.0, float(cost))))


def _attribute_prevalence(store: Any, attribute: str) -> int:
    row = store.read_one(
        "SELECT COUNT(DISTINCT profile_id) FROM profile_attributes WHERE attribute=?",
        (attribute,),
    )
    return int(row[0]) if row else 0


def _gap_for(store: Any, question_id: str) -> dict[str, Any] | None:
    row = store.read_one(
        "SELECT gap_id, profile_id, attribute, contributing_json FROM profile_gaps "
        "WHERE question_id=? AND status='open'",
        (question_id,),
    )
    if row is None:
        return None
    return {
        "gap_id": row[0], "profile_id": row[1], "attribute": row[2],
        "contributing": json.loads(row[3] or "[]"),
    }


def estimate(engine: Any, question: Mapping[str, Any]) -> dict[str, Any]:
    """Score one open question and mirror the signal onto its memories."""
    store = engine.store
    question_id = str(question["question_id"])
    gap = _gap_for(store, question_id)
    kind = str(question.get("kind") or "verification")
    if gap is not None:
        attribute = str(gap["attribute"])
        contributing = [str(item) for item in gap["contributing"]]
        prevalence = _attribute_prevalence(store, attribute)
        expected_gain = min(1.0, 0.3 + 0.1 * len(contributing))
        uncertainty = _clamp(1.0 - min(0.9, prevalence / 10.0))
        novelty = 1.0 / (1.0 + prevalence)
        cost = 0.1
        knowledge_gap = attribute
    else:
        attribute = ""
        contributing = []
        expected_gain = float(question.get("expected_gain") or 0.5)
        uncertainty = {
            "missing_attribute": 0.9, "conflict_resolution": 0.8,
            "clarification": 0.7, "preference": 0.6,
        }.get(kind, 0.55)
        novelty = 0.5
        cost = 0.5 if kind == "investigation" else 0.1
        knowledge_gap = ""
    score = curiosity_score(
        expected_gain=expected_gain, uncertainty=uncertainty,
        novelty=novelty, cost=cost,
    )
    with store.transaction() as conn:
        conn.execute(
            "UPDATE questions SET expected_gain=?, uncertainty=?, priority=?, "
            "policy_version=? WHERE question_id=?",
            (round(expected_gain, 4), round(uncertainty, 4), round(score, 4),
             CURIOSITY_POLICY, question_id),
        )
    if contributing:
        for memory_id in contributing:
            try:
                engine.set_prediction(
                    memory_id,
                    knowledge_gap=knowledge_gap,
                    curiosity=round(score, 4),
                    information_gain=round(score, 4),
                    unresolved_questions=[question_id],
                )
            except Exception:
                # A prediction on a missing/expired memory must not break ranking.
                continue
    return {
        "question_id": question_id, "kind": kind,
        "scope": question.get("scope") or "",
        "text": question.get("text") or "",
        "knowledge_gap": knowledge_gap,
        "contributing_memory_ids": contributing,
        "expected_gain": round(expected_gain, 4),
        "uncertainty": round(uncertainty, 4),
        "novelty": round(novelty, 4),
        "cost": round(cost, 4),
        "score": round(score, 4),
        "policy_version": CURIOSITY_POLICY,
    }


def refresh(engine: Any, *, limit: int = 500) -> dict[str, Any]:
    """Re-score every open question and clear stale prediction mirrors."""
    store = engine.store
    open_questions = store.read(
        "SELECT question_id, kind, scope, text, expected_gain, uncertainty "
        "FROM questions WHERE status IN ('open', 'investigating', 'blocked') "
        "ORDER BY priority DESC, created_at DESC LIMIT ?", (int(limit),),
    )
    estimates = [
        estimate(engine, {
            "question_id": row[0], "kind": row[1], "scope": row[2],
            "text": row[3], "expected_gain": row[4], "uncertainty": row[5],
        })
        for row in open_questions
    ]
    cleared = 0
    for memory_id, knowledge_gap, unresolved_json in store.read(
        "SELECT memory_id, knowledge_gap, unresolved_questions_json FROM memory_predictions "
        "WHERE knowledge_gap IS NOT NULL"
    ):
        active = False
        for row in store.read(
            "SELECT contributing_json FROM profile_gaps "
            "WHERE attribute=? AND status='open'", (knowledge_gap,),
        ):
            if str(memory_id) in json.loads(row[0] or "[]"):
                active = True
                break
        if active:
            continue
        try:
            engine.set_prediction(
                str(memory_id), knowledge_gap=None, curiosity=0.0,
                information_gain=None, unresolved_questions=[],
            )
            cleared += 1
        except Exception:
            continue
    return {
        "questions": len(estimates), "cleared_predictions": cleared,
        "highest": max((item["score"] for item in estimates), default=0.0),
        "policy_version": CURIOSITY_POLICY,
    }


def ranking(engine: Any, *, limit: int = 20) -> list[dict[str, Any]]:
    """Open questions ordered by curiosity, with a fresh estimate each."""
    rows = engine.store.read(
        "SELECT question_id, kind, scope, text, expected_gain, uncertainty, priority "
        "FROM questions WHERE status IN ('open', 'investigating', 'blocked') "
        "ORDER BY priority DESC, created_at DESC LIMIT ?", (int(limit),),
    )
    results = [
        estimate(engine, {
            "question_id": row[0], "kind": row[1], "scope": row[2],
            "text": row[3], "expected_gain": row[4], "uncertainty": row[5],
        })
        for row in rows
    ]
    results.sort(key=lambda item: (-item["score"], item["question_id"]))
    return results


def snapshot(engine: Any) -> dict[str, Any]:
    """One inspectable view of coverage, difficulty, gaps and open work."""
    store = engine.store
    total = int(store.read_one("SELECT COUNT(*) FROM canonical_memories")[0])
    by_status = {
        str(row[0]): int(row[1]) for row in store.read(
            "SELECT status, COUNT(*) FROM canonical_memories GROUP BY status"
        )
    }
    by_kind = {
        str(row[0]): int(row[1]) for row in store.read(
            "SELECT kind, COUNT(*) FROM canonical_memories GROUP BY kind"
        )
    }
    recall = store.read_one(
        "SELECT AVG(recall_difficulty), AVG(familiarity), "
        "SUM(CASE WHEN recall_difficulty > 0.6 THEN 1 ELSE 0 END), "
        "SUM(failed_recall_count) FROM memory_access"
    ) or (None, None, 0, None)
    gaps_open = int(store.read_one(
        "SELECT COUNT(*) FROM profile_gaps WHERE status='open'")[0])
    gaps_retired = int(store.read_one(
        "SELECT COUNT(*) FROM profile_gaps WHERE status='retired'")[0])
    gaps_by_attribute = {
        str(row[0]): int(row[1]) for row in store.read(
            "SELECT attribute, COUNT(*) FROM profile_gaps WHERE status='open' "
            "GROUP BY attribute ORDER BY COUNT(*) DESC"
        )
    }
    questions_by_kind = {
        str(row[0]): int(row[1]) for row in store.read(
            "SELECT kind, COUNT(*) FROM questions WHERE status='open' GROUP BY kind"
        )
    }
    open_questions = int(store.read_one(
        "SELECT COUNT(*) FROM questions WHERE status='open'")[0])
    predictions = store.read_one(
        "SELECT COUNT(*), AVG(curiosity) FROM memory_predictions WHERE knowledge_gap IS NOT NULL"
    ) or (0, None)
    highest = [
        {
            "question_id": row[0], "scope": row[1], "text": row[2],
            "priority": row[3],
        }
        for row in store.read(
            "SELECT question_id, scope, text, priority FROM questions "
            "WHERE status='open' ORDER BY priority DESC LIMIT 3"
        )
    ]
    return {
        "memories": {"total": total, "by_status": by_status, "by_kind": by_kind},
        "coverage": {
            "missing_kinds": [kind for kind in MEMORY_KINDS if not by_kind.get(kind)],
            "profiles": int(store.read_one("SELECT COUNT(*) FROM profiles")[0]),
            "profiles_with_gaps": int(store.read_one(
                "SELECT COUNT(DISTINCT profile_id) FROM profile_gaps WHERE status='open'"
            )[0]),
        },
        "recall": {
            "mean_difficulty": round(float(recall[0]), 4) if recall[0] is not None else None,
            "mean_familiarity": round(float(recall[1]), 4) if recall[1] is not None else None,
            "high_difficulty": int(recall[2] or 0),
            "failed_recalls": int(recall[3] or 0),
        },
        "gaps": {
            "open": gaps_open, "retired": gaps_retired,
            "by_attribute": gaps_by_attribute,
        },
        "questions": {
            "open": open_questions, "by_kind": questions_by_kind,
            "highest": highest,
        },
        "predictions": {
            "knowledge_gaps": int(predictions[0] or 0),
            "mean_curiosity": round(float(predictions[1]), 4) if predictions[1] is not None else None,
        },
        "policy_version": CURIOSITY_POLICY,
    }
