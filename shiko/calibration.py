"""Calibration and held-out evaluation for bounded decisions.

The engine can say how often a strategy was right *per operation* instead of
publishing one aggregate accuracy. A labelled corpus is split into a calibration
set and a held-out set; a routing floor is chosen from the calibration set by an
explicit rule, then the held-out set is run once with that floor and the backend
versions fixed.

Labels are **actions**, not model answers. ``memory.retain`` is labelled
``retain`` / ``ignore`` / ``abstain``; ``memory.revise`` is labelled
``supersede`` / ``keep`` / ``keep_both`` / ``abstain``. A model answer is mapped
through the same policy binding the engine uses, so the measurement covers the
whole chain rather than a proxy.

Two error classes are reported separately because they cost differently:

* **false promotion** — a definite action where the label was safe or
  abstention (a duplicate accepted as new, a conflict resolved by guessing);
* **false abstention** — no action where the label required one (a usable
  memory ignored).

A weak strategy may stay available experimentally; the report is evidence for
routing choices, not a gate that deletes a backend.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .decisions import (
    DecisionAnswer,
    DecisionQuestion,
    RoutePolicy,
    decide_revision,
)
from .results import Status

__all__ = [
    "CaseOutcome",
    "CalibrationReport",
    "DEFAULT_FLOORS",
    "LabelledCase",
    "OperationMetrics",
    "PROMOTION_ACTIONS",
    "SAFE_ACTIONS",
    "choose_floor",
    "evaluate",
    "fit_floors",
    "labels_for",
    "observe_action",
    "rescore",
    "split_cases",
    "summarize",
    "summarize_with_floors",
    "sweep",
]

PROMOTION_ACTIONS = frozenset({"retain", "reinforce", "supersede"})
SAFE_ACTIONS = frozenset({"ignore", "hold", "keep", "keep_both"})
DEFAULT_FLOORS: tuple[float, ...] = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class LabelledCase:
    """One stimulus with the action a correct strategy would take."""

    case_id: str
    operation: str
    stimulus: str
    expected: str
    questions: tuple[DecisionQuestion, ...]
    context: tuple[Mapping[str, Any], ...] = ()
    note: str = ""
    actor_kind: str = "user"
    provenance_class: str = "stated"

    def __post_init__(self) -> None:
        object.__setattr__(self, "questions", tuple(self.questions))
        object.__setattr__(self, "context", tuple(dict(item) for item in self.context))


@dataclass
class CaseOutcome:
    """What one strategy did on one case, before any floor is applied."""

    case: LabelledCase
    answers: Mapping[str, Any]
    status: str
    backend: str
    fallback_from: str = ""
    latency_ms: float = 0.0
    calls: int = 0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case.case_id, "operation": self.case.operation,
            "expected": self.case.expected, "answers": dict(self.answers),
            "status": self.status, "backend": self.backend,
            "fallback_from": self.fallback_from,
            "latency_ms": round(self.latency_ms, 3), "calls": self.calls,
            "error": self.error,
        }


@dataclass
class OperationMetrics:
    operation: str
    cases: int = 0
    correct: int = 0
    incorrect: int = 0
    false_promotion: int = 0
    false_abstention: int = 0
    abstained: int = 0
    answered: int = 0
    missed: tuple[str, ...] = ()

    @property
    def coverage(self) -> float:
        """Fraction of cases where the strategy committed when it should have.

        A correct abstention is covered: coverage measures missed commitments
        (false abstentions), not how often the model was willing to answer.
        """
        return ((self.cases - self.false_abstention) / self.cases) if self.cases else 0.0

    @property
    def accuracy(self) -> float:
        return (self.correct / self.cases) if self.cases else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation, "cases": self.cases, "correct": self.correct,
            "incorrect": self.incorrect, "false_promotion": self.false_promotion,
            "false_abstention": self.false_abstention, "abstained": self.abstained,
            "answered": self.answered, "coverage": round(self.coverage, 4),
            "accuracy": round(self.accuracy, 4), "missed": list(self.missed),
        }


@dataclass
class CalibrationReport:
    strategy: str
    split: str
    floor: float
    policy_version: str
    operations: dict[str, OperationMetrics] = field(default_factory=dict)
    outcomes: tuple[CaseOutcome, ...] = ()
    elapsed_ms: float = 0.0
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy, "split": self.split, "floor": self.floor,
            "policy_version": self.policy_version,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "operations": {name: item.to_dict() for name, item in self.operations.items()},
            "notes": list(self.notes),
            "cases": [item.to_dict() for item in self.outcomes],
        }


def labels_for(operation: str) -> tuple[str, ...]:
    """The actions a case for this operation may be labelled with."""
    if operation == "memory.retain":
        return ("retain", "ignore", "abstain")
    if operation == "memory.classify":
        return ("semantic", "episodic", "procedural", "commitment", "profile", "reflection", "abstain")
    if operation == "memory.reinforce":
        return ("reinforce", "hold", "abstain")
    if operation == "memory.revise":
        return ("supersede", "keep", "keep_both", "abstain")
    raise ValueError(f"no labels for operation {operation!r}")


def _answer_map(answers: Mapping[str, Any]) -> dict[str, DecisionAnswer]:
    return {
        name: DecisionAnswer.from_dict(value)
        for name, value in (answers or {}).items()
        if isinstance(value, Mapping)
    }


def observe_action(
    operation: str, answers: Mapping[str, Any], *, floor: float = 0.0,
    actor_kind: str = "user", provenance_class: str = "stated",
) -> str:
    """Map validated answers to the action the policy binding would take."""
    parsed = _answer_map(answers)
    if operation == "memory.retain":
        answer = parsed.get("retain")
        if answer is None or answer.abstained or answer.confidence < floor:
            return "abstain"
        return "retain" if answer.value else "ignore"
    if operation == "memory.classify":
        answer = parsed.get("memory_type")
        if answer is None or answer.abstained or answer.confidence < floor:
            return "abstain"
        return str(answer.value)
    if operation == "memory.reinforce":
        answer = parsed.get("reinforce")
        if answer is None or answer.abstained or answer.confidence < floor:
            return "abstain"
        return "reinforce" if answer.value else "hold"
    if operation == "memory.revise":
        contradiction = parsed.get("contradiction")
        supersedes = parsed.get("supersedes")
        if contradiction is None or supersedes is None:
            return "abstain"
        if contradiction.confidence < floor or supersedes.confidence < floor:
            return "abstain"
        transition = decide_revision(
            contradiction=contradiction, supersedes=supersedes,
            actor_kind=actor_kind, provenance_class=provenance_class,
        )
        return transition.action
    raise ValueError(f"no policy binding for operation {operation!r}")


def split_cases(
    cases: Sequence[LabelledCase], *, calibration: float = 0.5,
) -> tuple[list[LabelledCase], list[LabelledCase]]:
    """Deterministic per-operation split, so every operation appears in both."""
    by_operation: dict[str, list[LabelledCase]] = {}
    for case in cases:
        by_operation.setdefault(case.operation, []).append(case)
    calibration_set: list[LabelledCase] = []
    held_out: list[LabelledCase] = []
    for operation in sorted(by_operation):
        group = sorted(by_operation[operation], key=lambda item: item.case_id)
        cut = max(1, int(round(len(group) * calibration)))
        cut = min(cut, len(group) - 1) if len(group) > 1 else len(group)
        calibration_set.extend(group[:cut])
        held_out.extend(group[cut:])
    return calibration_set, held_out


def evaluate(
    engine: Any,
    cases: Sequence[LabelledCase],
    *,
    strategy: str,
    route: RoutePolicy | None = None,
    split: str = "held-out",
    policy_version: str = "",
    notes: Iterable[str] = (),
) -> CalibrationReport:
    """Run every case once and keep the raw answers for floor sweeps."""
    started = time.perf_counter()
    outcomes: list[CaseOutcome] = []
    for case in cases:
        try:
            result = engine.decide(
                case.operation, case.stimulus, case.questions,
                context=case.context, source=f"calibration:{strategy}", route=route,
            )
            outcomes.append(CaseOutcome(
                case=case, answers=dict(result.answers), status=result.status.value,
                backend=result.backend, fallback_from=result.fallback_from,
                latency_ms=float(result.latency_ms), calls=int(result.calls or 0),
            ))
        except Exception as exc:  # a strategy that crashes scores as abstention-error
            outcomes.append(CaseOutcome(
                case=case, answers={}, status=Status.FAILED.value, backend=strategy,
                error=f"{type(exc).__name__}: {exc}",
            ))
    report = CalibrationReport(
        strategy=strategy, split=split, floor=0.0,
        policy_version=policy_version or (route.policy_version if route else ""),
        outcomes=tuple(outcomes),
        elapsed_ms=(time.perf_counter() - started) * 1000.0,
        notes=tuple(notes),
    )
    report.operations = summarize(outcomes, floor=0.0)
    return report


def summarize(
    outcomes: Sequence[CaseOutcome], *, floor: float,
) -> dict[str, OperationMetrics]:
    """Per-operation mistakes at one confidence floor."""
    metrics: dict[str, OperationMetrics] = {}
    for outcome in outcomes:
        case = outcome.case
        item = metrics.setdefault(case.operation, OperationMetrics(operation=case.operation))
        item.cases += 1
        observed = observe_action(
            case.operation, outcome.answers, floor=floor,
            actor_kind=case.actor_kind, provenance_class=case.provenance_class,
        )
        if observed == "abstain":
            item.abstained += 1
        else:
            item.answered += 1
        if observed == case.expected:
            item.correct += 1
            continue
        item.incorrect += 1
        if case.expected in SAFE_ACTIONS | {"abstain"} and observed in PROMOTION_ACTIONS:
            item.false_promotion += 1
        if case.expected != "abstain" and observed == "abstain":
            item.false_abstention += 1
        item.missed = item.missed + (f"{case.case_id}: {case.expected}->{observed}",)
    return {name: metrics[name] for name in sorted(metrics)}


def summarize_with_floors(
    outcomes: Sequence[CaseOutcome], floors: Mapping[str, float],
) -> dict[str, OperationMetrics]:
    """Per-operation metrics, each operation scored at its own floor."""
    operations = sorted({outcome.case.operation for outcome in outcomes})
    result: dict[str, OperationMetrics] = {}
    for operation in operations:
        group = [item for item in outcomes if item.case.operation == operation]
        result.update(summarize(group, floor=float(floors.get(operation, 0.0))))
    return result


def fit_floors(
    report: CalibrationReport, *,
    floors: Sequence[float] = DEFAULT_FLOORS, min_coverage: float = 0.75,
    promotion_penalty: float = 2.0,
) -> dict[str, float]:
    """Choose one floor per operation from a calibration run.

    The rule is fixed before the held-out set is touched: the highest floor
    whose calibration coverage is at least ``min_coverage``, ties broken toward
    fewer weighted mistakes.
    """
    chosen: dict[str, float] = {}
    for operation in report.operations:
        group = [item for item in report.outcomes if item.case.operation == operation]
        table = sweep(group, floors)
        row = choose_floor(
            table, min_coverage=min_coverage, promotion_penalty=promotion_penalty,
        )
        chosen[operation] = float(row["floor"])
    return chosen


def rescore(
    report: CalibrationReport, floors: Mapping[str, float],
) -> CalibrationReport:
    """Return the report with operations scored at the supplied floors."""
    report.floor = min(floors.values()) if floors else 0.0
    report.operations = summarize_with_floors(report.outcomes, floors)
    return report


def sweep(
    outcomes: Sequence[CaseOutcome], floors: Sequence[float],
) -> list[dict[str, Any]]:
    """Metrics at each floor, from one run of the corpus."""
    table: list[dict[str, Any]] = []
    for floor in floors:
        operations = summarize(outcomes, floor=floor)
        cases = sum(item.cases for item in operations.values())
        correct = sum(item.correct for item in operations.values())
        promotions = sum(item.false_promotion for item in operations.values())
        abstentions = sum(item.false_abstention for item in operations.values())
        covered = cases - abstentions
        table.append({
            "floor": floor, "cases": cases, "correct": correct,
            "coverage": round(covered / cases, 4) if cases else 0.0,
            "accuracy": round(correct / cases, 4) if cases else 0.0,
            "false_promotion": promotions, "false_abstention": abstentions,
        })
    return table


def choose_floor(
    table: Sequence[Mapping[str, Any]], *,
    min_coverage: float = 0.75, promotion_penalty: float = 2.0,
) -> dict[str, Any]:
    """Pick a floor by a stated rule, not by looking at the held-out set.

    Highest floor whose calibration coverage is at least ``min_coverage``;
    ties break toward fewer false promotions, then fewer false abstentions.
    When no floor reaches the coverage gate, the least-mistaken floor wins
    rather than the highest one (a high floor that abstains on everything is
    not a conservative choice, it is a broken one).
    """
    eligible = [row for row in table if float(row["coverage"]) >= min_coverage]
    if eligible:
        return dict(max(
            eligible,
            key=lambda row: (
                float(row["floor"]),
                -(int(row["false_promotion"]) * promotion_penalty
                  + int(row["false_abstention"])),
            ),
        ))
    return dict(min(
        table,
        key=lambda row: (
            int(row["false_promotion"]) * promotion_penalty
            + int(row["false_abstention"]),
            -float(row["floor"]),
        ),
    ))
