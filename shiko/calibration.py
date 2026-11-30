"""Calibration and held-out evaluation for bounded decisions.

The engine can say how often a strategy was right *per operation* instead of
publishing one aggregate accuracy. A labelled corpus is split into a calibration
set and a held-out set; operating points are fitted on the calibration set by a
rule fixed before the held-out set is touched, then the held-out set is run once.

Labels are **actions**, not model answers. ``memory.retain`` is labelled
``retain`` / ``ignore`` / ``abstain``; ``memory.revise`` is labelled
``supersede`` / ``keep`` / ``keep_both`` / ``abstain``. A model answer is mapped
through the same policy binding the engine uses, so the measurement covers the
whole chain rather than a proxy.

Three problems this module exists to avoid:

* **A threshold is not portable between backends.** A deterministic rule's
  self-reported certainty, a Jev ``noul`` probability and an LLM's verbalized
  confidence are different quantities. Each ``(operation, backend)`` gets its own
  floor and its own isotonic map, and the map's raw score is blended with the
  fitted value by a count-based shrinkage so a six-case map cannot claim 0 or 1.
* **A threshold fitted on one pass overfits.** Floors are chosen by k-fold
  cross-validation *inside* the calibration split and scored by cost, not by
  "highest floor that happens to look free". A floor survives only if it works
  on cases it was not fitted on.
* **Too little data is not a small rate, it is no rate.** Below ``min_cases``
  the fit is refused with ``insufficient_calibration`` and the caller falls back
  to a stated conservative floor instead of manufacturing a point estimate.

Reliability is reported with Brier score, log loss, expected calibration error
and binned counts. Accuracy at one threshold hides exactly the miscalibration
that motivated this module.

A weak strategy may stay available experimentally; the report is evidence for
routing choices, not a gate that deletes a backend.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from .decisions import (
    DecisionAnswer,
    DecisionQuestion,
    RoutePolicy,
    decide_revision,
)
from .results import Status

__all__ = [
    "CalibrationMap",
    "CalibrationProfile",
    "CaseOutcome",
    "DEFAULT_FLOORS",
    "LabelledCase",
    "OperationMetrics",
    "PROMOTION_ACTIONS",
    "SAFE_ACTIONS",
    "apply_profile",
    "brier",
    "choose_floor",
    "confidence_of",
    "ece",
    "evaluate",
    "fit_calibration",
    "fit_floors",
    "fit_profile",
    "isotonic",
    "labels_for",
    "log_loss",
    "observe_action",
    "reliability",
    "rescore",
    "split_cases",
    "summarize",
    "summarize_with_floors",
    "sweep",
]

PROMOTION_ACTIONS = frozenset({"retain", "reinforce", "supersede"})
SAFE_ACTIONS = frozenset({"ignore", "hold", "keep", "keep_both"})
DEFAULT_FLOORS: tuple[float, ...] = (0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
DEFAULT_PRIOR = 8.0
DEFAULT_MIN_CASES = 8
DEFAULT_FOLDS = 4
DEFAULT_PENALTY = 2.0
CALIBRATION_POLICY = "m6.calibration.2"


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


# --------------------------------------------------------------------------
# calibration map
# --------------------------------------------------------------------------


def isotonic(pairs: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Pool-adjacent-violators fit of a monotone map ``raw -> P(correct)``.

    Returns breakpoints ``(raw, fitted)`` in increasing raw order. Ties on raw
    are pooled before the fit so the result is deterministic.
    """
    if not pairs:
        return ()
    ordered = sorted((float(x), float(y)) for x, y in pairs)
    pooled: list[list[float]] = []  # [sum_y, count, x_min, x_max]
    for x, y in ordered:
        if pooled and pooled[-1][3] == x:
            pooled[-1][0] += y
            pooled[-1][1] += 1
        else:
            pooled.append([y, 1.0, x, x])
        while len(pooled) > 1:
            left, right = pooled[-2], pooled[-1]
            if left[0] / left[1] <= right[0] / right[1]:
                break
            pooled[-2:] = [[
                left[0] + right[0], left[1] + right[1], left[2], right[3],
            ]]
    return tuple((block[3], block[0] / block[1]) for block in pooled)


def _interpolate(points: Sequence[tuple[float, float]], raw: float) -> float:
    """Linear interpolation between breakpoints, constant outside them."""
    if not points:
        return raw
    if raw <= points[0][0]:
        return points[0][1]
    if raw >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= raw <= x1:
            if x1 == x0:
                return y1
            share = (raw - x0) / (x1 - x0)
            return y0 + share * (y1 - y0)
    return points[-1][1]


@dataclass(frozen=True)
class CalibrationMap:
    """One ``(operation, backend)`` isotonic map with count-based shrinkage.

    ``alpha = n / (n + prior)`` blends the fitted value with the raw score, so a
    map fitted on few cases stays near what the model said. With the default
    prior of 8, eight cases move the score halfway and thirty-two move it 80%.
    """

    operation: str
    backend: str
    points: tuple[tuple[float, float], ...]
    cases: int
    correct: int
    alpha: float = 0.5
    model_id: str = ""
    model_version: str = ""
    policy_version: str = CALIBRATION_POLICY

    def calibrate(self, score: float) -> float:
        raw = _clamp(float(score))
        fitted = _clamp(_interpolate(self.points, raw))
        return _clamp(self.alpha * fitted + (1.0 - self.alpha) * raw)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation, "backend": self.backend,
            "points": [[round(x, 4), round(y, 4)] for x, y in self.points],
            "cases": self.cases, "correct": self.correct,
            "alpha": round(self.alpha, 4), "model_id": self.model_id,
            "model_version": self.model_version,
            "policy_version": self.policy_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationMap":
        return cls(
            operation=str(data.get("operation") or ""),
            backend=str(data.get("backend") or ""),
            points=tuple((float(x), float(y)) for x, y in data.get("points") or ()),
            cases=int(data.get("cases") or 0),
            correct=int(data.get("correct") or 0),
            alpha=float(data.get("alpha") or 0.5),
            model_id=str(data.get("model_id") or ""),
            model_version=str(data.get("model_version") or ""),
            policy_version=str(data.get("policy_version") or CALIBRATION_POLICY),
        )


@dataclass
class CalibrationProfile:
    """Everything a routing layer needs to apply one strategy's operating point."""

    strategy: str
    floors: dict[str, float] = field(default_factory=dict)
    maps: dict[str, CalibrationMap] = field(default_factory=dict)
    cv: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    policy_version: str = CALIBRATION_POLICY
    fitted_at: str = ""

    def calibrate(self, operation: str, score: float) -> float:
        item = self.maps.get(operation)
        return item.calibrate(score) if item else _clamp(float(score))

    def floor(self, operation: str) -> float:
        return float(self.floors.get(operation, 0.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy, "floors": dict(self.floors),
            "maps": {name: item.to_dict() for name, item in self.maps.items()},
            "cv": {name: list(rows) for name, rows in self.cv.items()},
            "notes": list(self.notes), "policy_version": self.policy_version,
            "fitted_at": self.fitted_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CalibrationProfile":
        return cls(
            strategy=str(data.get("strategy") or ""),
            floors={str(k): float(v) for k, v in (data.get("floors") or {}).items()},
            maps={
                str(k): CalibrationMap.from_dict(v)
                for k, v in (data.get("maps") or {}).items()
            },
            cv={str(k): list(v) for k, v in (data.get("cv") or {}).items()},
            notes=tuple(data.get("notes") or ()),
            policy_version=str(data.get("policy_version") or CALIBRATION_POLICY),
            fitted_at=str(data.get("fitted_at") or ""),
        )


# --------------------------------------------------------------------------
# corpus
# --------------------------------------------------------------------------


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


# --------------------------------------------------------------------------
# action mapping
# --------------------------------------------------------------------------


def _answer_map(answers: Mapping[str, Any]) -> dict[str, DecisionAnswer]:
    return {
        name: DecisionAnswer.from_dict(value)
        for name, value in (answers or {}).items()
        if isinstance(value, Mapping)
    }


def confidence_of(operation: str, answers: Mapping[str, Any]) -> float | None:
    """The confidence that decides whether this operation commits.

    For a two-question operation it is the weaker of the two, matching the rule
    that both judgments must clear the floor.
    """
    parsed = _answer_map(answers)
    if operation == "memory.revise":
        names = ("contradiction", "supersedes")
        values = [parsed[name].confidence for name in names if name in parsed and not parsed[name].abstained]
        return min(values) if len(values) == 2 else None
    name = {
        "memory.retain": "retain", "memory.classify": "memory_type",
        "memory.reinforce": "reinforce",
    }.get(operation)
    if name is None or name not in parsed or parsed[name].abstained:
        return None
    return float(parsed[name].confidence)


def observe_action(
    operation: str, answers: Mapping[str, Any], *, floor: float = 0.0,
    actor_kind: str = "user", provenance_class: str = "stated",
    calibrator: Callable[[float], float] | None = None,
) -> str:
    """Map validated answers to the action the policy binding would take."""
    parsed = _answer_map(answers)
    transform = calibrator or (lambda value: value)

    def clears(answer: DecisionAnswer) -> bool:
        return (not answer.abstained) and transform(answer.confidence) >= floor

    if operation == "memory.retain":
        answer = parsed.get("retain")
        if answer is None or not clears(answer):
            return "abstain"
        return "retain" if answer.value else "ignore"
    if operation == "memory.classify":
        answer = parsed.get("memory_type")
        if answer is None or not clears(answer):
            return "abstain"
        return str(answer.value)
    if operation == "memory.reinforce":
        answer = parsed.get("reinforce")
        if answer is None or not clears(answer):
            return "abstain"
        return "reinforce" if answer.value else "hold"
    if operation == "memory.revise":
        contradiction = parsed.get("contradiction")
        supersedes = parsed.get("supersedes")
        if contradiction is None or supersedes is None:
            return "abstain"
        if not clears(contradiction) or not clears(supersedes):
            return "abstain"
        transition = decide_revision(
            contradiction=contradiction, supersedes=supersedes,
            actor_kind=actor_kind, provenance_class=provenance_class,
        )
        return transition.action
    raise ValueError(f"no policy binding for operation {operation!r}")


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------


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
    """Run every case once and keep the raw answers for later scoring."""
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
        except Exception as exc:  # a strategy that crashes scores as an error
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
    calibrator: Callable[[float], float] | None = None,
) -> dict[str, OperationMetrics]:
    """Per-operation mistakes at one floor, optionally on calibrated scores."""
    metrics: dict[str, OperationMetrics] = {}
    for outcome in outcomes:
        case = outcome.case
        item = metrics.setdefault(case.operation, OperationMetrics(operation=case.operation))
        item.cases += 1
        observed = observe_action(
            case.operation, outcome.answers, floor=floor,
            actor_kind=case.actor_kind, provenance_class=case.provenance_class,
            calibrator=calibrator,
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
    *, calibrator: Callable[[str, float], float] | None = None,
) -> dict[str, OperationMetrics]:
    """Per-operation metrics, each operation scored at its own floor."""
    operations = sorted({outcome.case.operation for outcome in outcomes})
    result: dict[str, OperationMetrics] = {}
    for operation in operations:
        group = [item for item in outcomes if item.case.operation == operation]
        transform = (lambda value, op=operation: calibrator(op, value)) if calibrator else None
        result.update(summarize(
            group, floor=float(floors.get(operation, 0.0)), calibrator=transform,
        ))
    return result


def sweep(
    outcomes: Sequence[CaseOutcome], floors: Sequence[float],
    *, calibrator: Callable[[float], float] | None = None,
) -> list[dict[str, Any]]:
    """Metrics at each floor, from one run of the corpus."""
    table: list[dict[str, Any]] = []
    for floor in floors:
        operations = summarize(outcomes, floor=floor, calibrator=calibrator)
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
            "cost": round(promotions * DEFAULT_PENALTY + abstentions, 4),
        })
    return table


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------


def fit_calibration(
    outcomes: Sequence[CaseOutcome], operation: str, *,
    backend: str = "", model_id: str = "", prior: float = DEFAULT_PRIOR,
    min_cases: int = DEFAULT_MIN_CASES,
) -> tuple[CalibrationMap | None, str]:
    """Fit one isotonic map for ``(operation, backend)``.

    Returns ``(map, "")`` or ``(None, reason)``. A refusal is a first-class
    result: the caller must fall back to a stated floor, not invent one.
    """
    group = [item for item in outcomes if item.case.operation == operation]
    if len(group) < min_cases:
        return None, f"insufficient_calibration: {len(group)} cases, {min_cases} required"
    pairs: list[tuple[float, float]] = []
    correct = 0
    for item in group:
        confidence = confidence_of(operation, item.answers)
        if confidence is None:
            continue
        observed = observe_action(
            operation, item.answers, floor=0.0,
            actor_kind=item.case.actor_kind, provenance_class=item.case.provenance_class,
        )
        hit = observed == item.case.expected
        correct += int(hit)
        pairs.append((confidence, 1.0 if hit else 0.0))
    if len(pairs) < min_cases:
        return None, f"insufficient_calibration: {len(pairs)} scored cases, {min_cases} required"
    points = isotonic(pairs)
    cases = len(pairs)
    return CalibrationMap(
        operation=operation, backend=backend, points=points, cases=cases,
        correct=correct, alpha=cases / (cases + max(1.0, prior)),
        model_id=model_id, model_version=model_id,
    ), ""


def _folds(outcomes: Sequence[CaseOutcome], k: int) -> list[list[CaseOutcome]]:
    ordered = sorted(outcomes, key=lambda item: item.case.case_id)
    k = max(2, min(k, len(ordered)))
    return [ordered[index::k] for index in range(k)]


def select_floor_cv(
    outcomes: Sequence[CaseOutcome], operation: str, *,
    floors: Sequence[float] = DEFAULT_FLOORS, k: int = DEFAULT_FOLDS,
    penalty: float = DEFAULT_PENALTY, prior: float = DEFAULT_PRIOR,
    min_cases: int = DEFAULT_MIN_CASES,
) -> tuple[float | None, list[dict[str, Any]], str]:
    """Choose a floor by k-fold cross-validation inside the calibration set.

    Each fold is scored with a map fitted on the other folds, so a floor that
    only works because it saw a confident case is penalised. Returns
    ``(floor, table, "")`` or ``(None, [], reason)``.
    """
    group = [item for item in outcomes if item.case.operation == operation]
    if len(group) < min_cases:
        return None, [], f"insufficient_calibration: {len(group)} cases, {min_cases} required"
    folds = _folds(group, k)
    # A fold's training slice is smaller than the full set; the published fit is
    # still gated by ``min_cases``, but cross-validation must be allowed to fit
    # on the remaining cases or it could never run.
    fold_min = max(3, min(min_cases, len(group) - max(len(fold) for fold in folds)))
    table: list[dict[str, Any]] = []
    for floor in floors:
        costs: list[float] = []
        promotions = abstentions = correct = cases = 0
        for index, fold in enumerate(folds):
            train = [item for position, item in enumerate(sorted(
                group, key=lambda item: item.case.case_id,
            )) if position % len(folds) != index]
            cal_map, reason = fit_calibration(
                train, operation, prior=prior, min_cases=fold_min,
            )
            if cal_map is None:
                return None, [], reason
            metrics = summarize(fold, floor=floor, calibrator=cal_map.calibrate)[operation]
            costs.append(metrics.false_promotion * penalty + metrics.false_abstention)
            promotions += metrics.false_promotion
            abstentions += metrics.false_abstention
            correct += metrics.correct
            cases += metrics.cases
        table.append({
            "floor": floor, "folds": len(folds),
            "mean_cost": round(statistics.fmean(costs), 4) if costs else 0.0,
            "spread": round(statistics.pstdev(costs), 4) if len(costs) > 1 else 0.0,
            "false_promotion": promotions, "false_abstention": abstentions,
            "correct": correct, "cases": cases,
        })
    best = min(
        table,
        key=lambda row: (
            float(row["mean_cost"]), float(row["spread"]),
            -float(row["floor"]),
        ),
    )
    return float(best["floor"]), table, ""


def fit_profile(
    engine: Any,
    cases: Sequence[LabelledCase],
    *,
    strategy: str,
    route: RoutePolicy | None = None,
    floors: Sequence[float] = DEFAULT_FLOORS,
    folds: int = DEFAULT_FOLDS,
    penalty: float = DEFAULT_PENALTY,
    min_cases: int = DEFAULT_MIN_CASES,
    prior: float = DEFAULT_PRIOR,
    fallback_floor: float = 0.6,
) -> tuple[CalibrationProfile, CalibrationReport]:
    """Run the calibration split once and fit a profile with cross-validated floors."""
    report = evaluate(
        engine, cases, strategy=strategy, route=route, split="calibration",
        policy_version=CALIBRATION_POLICY,
    )
    profile = CalibrationProfile(
        strategy=strategy, policy_version=CALIBRATION_POLICY,
        fitted_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    notes: list[str] = []
    for operation in report.operations:
        cal_map, reason = fit_calibration(
            report.outcomes, operation, backend=strategy,
            prior=prior, min_cases=min_cases,
        )
        if cal_map is not None:
            profile.maps[operation] = cal_map
        else:
            notes.append(f"{operation}: {reason}")
        floor, table, reason = select_floor_cv(
            report.outcomes, operation, floors=floors, k=folds,
            penalty=penalty, prior=prior, min_cases=min_cases,
        )
        if floor is None:
            profile.floors[operation] = fallback_floor
            notes.append(f"{operation}: {reason}; using stated floor {fallback_floor}")
            continue
        profile.floors[operation] = floor
        profile.cv[operation] = table
    profile.notes = tuple(notes)
    return profile, report


def apply_profile(
    report: CalibrationReport, profile: CalibrationProfile,
) -> CalibrationReport:
    """Rescore a report at the profile's calibrated floors."""
    report.floor = min(profile.floors.values()) if profile.floors else 0.0
    report.operations = summarize_with_floors(
        report.outcomes, profile.floors, calibrator=profile.calibrate,
    )
    report.policy_version = profile.policy_version
    return report


def rescore(
    report: CalibrationReport, floors: Mapping[str, float],
) -> CalibrationReport:
    """Rescore at raw (uncalibrated) floors; kept for reports without a profile."""
    report.floor = min(floors.values()) if floors else 0.0
    report.operations = summarize_with_floors(report.outcomes, floors)
    return report


# --------------------------------------------------------------------------
# reliability
# --------------------------------------------------------------------------


def _scored_pairs(
    outcomes: Sequence[CaseOutcome], operation: str,
) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for item in outcomes:
        if item.case.operation != operation:
            continue
        confidence = confidence_of(operation, item.answers)
        if confidence is None:
            continue
        observed = observe_action(
            operation, item.answers, floor=0.0,
            actor_kind=item.case.actor_kind, provenance_class=item.case.provenance_class,
        )
        pairs.append((confidence, 1.0 if observed == item.case.expected else 0.0))
    return pairs


def brier(pairs: Sequence[tuple[float, float]]) -> float:
    return statistics.fmean((p - y) ** 2 for p, y in pairs) if pairs else 0.0


def log_loss(pairs: Sequence[tuple[float, float]], *, epsilon: float = 1e-6) -> float:
    if not pairs:
        return 0.0
    total = 0.0
    for p, y in pairs:
        q = _clamp(p, epsilon, 1.0 - epsilon)
        total += y * math.log(q) + (1.0 - y) * math.log(1.0 - q)
    return -total / len(pairs)


def reliability(
    pairs: Sequence[tuple[float, float]], *, bins: int = 5,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        bucket = [
            (p, y) for p, y in pairs
            if (p >= low and p < high) or (index == bins - 1 and p == 1.0)
        ]
        if not bucket:
            rows.append({"low": low, "high": high, "cases": 0})
            continue
        rows.append({
            "low": low, "high": high, "cases": len(bucket),
            "mean_confidence": round(statistics.fmean(p for p, _ in bucket), 4),
            "accuracy": round(statistics.fmean(y for _, y in bucket), 4),
        })
    return rows


def ece(pairs: Sequence[tuple[float, float]], *, bins: int = 5) -> float:
    if not pairs:
        return 0.0
    total = 0.0
    for row in reliability(pairs, bins=bins):
        if not row["cases"]:
            continue
        total += (row["cases"] / len(pairs)) * abs(
            row["mean_confidence"] - row["accuracy"]
        )
    return total


def metrics(
    outcomes: Sequence[CaseOutcome], operation: str, *, bins: int = 5,
) -> dict[str, Any]:
    """Reliability summary for one operation's raw confidences."""
    pairs = _scored_pairs(outcomes, operation)
    return {
        "operation": operation, "cases": len(pairs),
        "brier": round(brier(pairs), 4),
        "log_loss": round(log_loss(pairs), 4),
        "ece": round(ece(pairs, bins=bins), 4),
        "reliability": reliability(pairs, bins=bins),
    }


# --------------------------------------------------------------------------
# legacy single-pass helpers (kept for reports without a fitted profile)
# --------------------------------------------------------------------------


def fit_floors(
    report: CalibrationReport, *,
    floors: Sequence[float] = DEFAULT_FLOORS, min_coverage: float = 0.75,
    promotion_penalty: float = 2.0,
) -> dict[str, float]:
    """Single-pass floor choice. Prefer :func:`fit_profile`; this cannot detect overfit."""
    chosen: dict[str, float] = {}
    for operation in report.operations:
        group = [item for item in report.outcomes if item.case.operation == operation]
        table = sweep(group, floors)
        row = choose_floor(
            table, min_coverage=min_coverage, promotion_penalty=promotion_penalty,
        )
        chosen[operation] = float(row["floor"])
    return chosen


def choose_floor(
    table: Sequence[Mapping[str, Any]], *,
    min_coverage: float = 0.75, promotion_penalty: float = 2.0,
) -> dict[str, Any]:
    """Pick a floor from a sweep by the legacy coverage rule."""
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
