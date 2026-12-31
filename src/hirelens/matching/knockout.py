"""Must-have knockout criteria evaluator for hard hiring requirements.

Produces explicit ``PASS``, ``FAIL``, or ``REVIEW`` outcomes for each rule so
recruiters can distinguish verified disqualifications from missing profile data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Mapping, Sequence


class KnockoutStatus(str, Enum):
    """Outcome of evaluating a single knockout rule or full gate."""

    PASS = "pass"
    FAIL = "fail"
    REVIEW = "review"


class RuleOperator(str, Enum):
    """Supported built-in operators for declarative knockout rules."""

    EQ = "eq"
    NEQ = "neq"
    GTE = "gte"
    LTE = "lte"
    IN = "in"
    ALL_OF = "all_of"
    ANY_OF = "any_of"
    NONE_OF = "none_of"
    CUSTOM = "custom"


@dataclass(frozen=True)
class KnockoutRule:
    """Single mandatory requirement evaluated against a candidate profile."""

    rule_id: str
    field_name: str
    operator: RuleOperator
    expected: object = None
    reason: str = ""
    hard_fail_on_missing: bool = False
    case_insensitive: bool = True
    predicate: Callable[[Mapping[str, object]], bool] | None = None

    def __post_init__(self) -> None:
        if not self.rule_id.strip():
            raise ValueError("rule_id must be non-empty")
        if self.operator == RuleOperator.CUSTOM and self.predicate is None:
            raise ValueError(f"Custom rule '{self.rule_id}' requires a predicate")


@dataclass(frozen=True)
class RuleEvaluation:
    """Audit record for a single evaluated knockout rule."""

    rule_id: str
    field_name: str
    status: KnockoutStatus
    message: str
    actual_value: object = None
    expected_value: object = None


@dataclass(frozen=True)
class KnockoutReport:
    """Aggregated knockout gate verdict for one candidate."""

    candidate_id: str
    overall_status: KnockoutStatus
    eligible: bool
    evaluations: tuple[RuleEvaluation, ...]
    failed_rules: tuple[str, ...]
    review_rules: tuple[str, ...]

    def summary(self) -> str:
        """Render a concise one-line status summary."""
        if self.overall_status == KnockoutStatus.PASS:
            return f"{self.candidate_id}: PASS ({len(self.evaluations)} rules passed)"
        parts = []
        if self.failed_rules:
            parts.append(f"failed={list(self.failed_rules)}")
        if self.review_rules:
            parts.append(f"review={list(self.review_rules)}")
        return f"{self.candidate_id}: {self.overall_status.value.upper()} ({', '.join(parts)})"


def _normalize_scalar(value: object, case_insensitive: bool) -> object:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped.lower() if case_insensitive else stripped
    return value


def _normalize_set(value: object, case_insensitive: bool) -> set[object]:
    if isinstance(value, (list, tuple, set, frozenset)):
        return {_normalize_scalar(item, case_insensitive) for item in value}
    return {_normalize_scalar(value, case_insensitive)}


def _evaluate_operator(
    operator: RuleOperator,
    actual: object,
    expected: object,
    case_insensitive: bool,
) -> bool:
    if operator == RuleOperator.EQ:
        return _normalize_scalar(actual, case_insensitive) == _normalize_scalar(
            expected, case_insensitive
        )
    if operator == RuleOperator.NEQ:
        return _normalize_scalar(actual, case_insensitive) != _normalize_scalar(
            expected, case_insensitive
        )
    if operator == RuleOperator.GTE:
        return float(actual) >= float(expected)  # type: ignore[arg-type]
    if operator == RuleOperator.LTE:
        return float(actual) <= float(expected)  # type: ignore[arg-type]
    if operator == RuleOperator.IN:
        return _normalize_scalar(actual, case_insensitive) in _normalize_set(
            expected, case_insensitive
        )
    actual_set = _normalize_set(actual, case_insensitive)
    expected_set = _normalize_set(expected, case_insensitive)
    if operator == RuleOperator.ALL_OF:
        return expected_set.issubset(actual_set)
    if operator == RuleOperator.ANY_OF:
        return bool(actual_set & expected_set)
    if operator == RuleOperator.NONE_OF:
        return not bool(actual_set & expected_set)
    raise ValueError(f"Unsupported operator: {operator}")


class KnockoutChecker:
    """Evaluates candidate profiles against an ordered list of knockout rules."""

    def __init__(self, rules: Sequence[KnockoutRule]) -> None:
        ids = [r.rule_id for r in rules]
        if len(set(ids)) != len(ids):
            raise ValueError("Knockout rule IDs must be unique")
        self._rules = tuple(rules)

    def evaluate(self, candidate_id: str, profile: Mapping[str, object]) -> KnockoutReport:
        """Evaluate every rule for one candidate profile."""
        evals: list[RuleEvaluation] = []
        failed: list[str] = []
        reviews: list[str] = []

        for rule in self._rules:
            if rule.operator == RuleOperator.CUSTOM:
                assert rule.predicate is not None
                try:
                    passed = bool(rule.predicate(profile))
                    status = KnockoutStatus.PASS if passed else KnockoutStatus.FAIL
                    msg = rule.reason or ("Custom rule satisfied" if passed else "Custom rule failed")
                except Exception as exc:  # pragma: no cover - defensive boundary
                    status = KnockoutStatus.REVIEW
                    msg = f"Custom rule error: {exc}"
                evals.append(
                    RuleEvaluation(
                        rule_id=rule.rule_id,
                        field_name=rule.field_name,
                        status=status,
                        message=msg,
                    )
                )
            elif rule.field_name not in profile or profile[rule.field_name] is None:
                status = (
                    KnockoutStatus.FAIL if rule.hard_fail_on_missing else KnockoutStatus.REVIEW
                )
                msg = rule.reason or f"Missing required field '{rule.field_name}'"
                evals.append(
                    RuleEvaluation(
                        rule_id=rule.rule_id,
                        field_name=rule.field_name,
                        status=status,
                        message=msg,
                        actual_value=None,
                        expected_value=rule.expected,
                    )
                )
            else:
                actual = profile[rule.field_name]
                try:
                    passed = _evaluate_operator(
                        rule.operator, actual, rule.expected, rule.case_insensitive
                    )
                except (TypeError, ValueError) as exc:
                    status = KnockoutStatus.REVIEW
                    msg = f"Invalid value for '{rule.field_name}': {exc}"
                else:
                    status = KnockoutStatus.PASS if passed else KnockoutStatus.FAIL
                    msg = (
                        f"Satisfied '{rule.field_name}' ({rule.operator.value})"
                        if passed
                        else (rule.reason or f"Failed '{rule.field_name}' ({rule.operator.value})")
                    )
                evals.append(
                    RuleEvaluation(
                        rule_id=rule.rule_id,
                        field_name=rule.field_name,
                        status=status,
                        message=msg,
                        actual_value=actual,
                        expected_value=rule.expected,
                    )
                )

            if evals[-1].status == KnockoutStatus.FAIL:
                failed.append(rule.rule_id)
            elif evals[-1].status == KnockoutStatus.REVIEW:
                reviews.append(rule.rule_id)

        if failed:
            overall = KnockoutStatus.FAIL
        elif reviews:
            overall = KnockoutStatus.REVIEW
        else:
            overall = KnockoutStatus.PASS

        return KnockoutReport(
            candidate_id=candidate_id,
            overall_status=overall,
            eligible=overall == KnockoutStatus.PASS,
            evaluations=tuple(evals),
            failed_rules=tuple(failed),
            review_rules=tuple(reviews),
        )

    def filter_eligible(
        self,
        candidates: Mapping[str, Mapping[str, object]],
        allow_review: bool = False,
    ) -> tuple[list[KnockoutReport], list[KnockoutReport]]:
        """Partition candidate reports into (accepted, rejected)."""
        accepted: list[KnockoutReport] = []
        rejected: list[KnockoutReport] = []
        for cid, profile in candidates.items():
            report = self.evaluate(cid, profile)
            if report.overall_status == KnockoutStatus.PASS or (
                allow_review and report.overall_status == KnockoutStatus.REVIEW
            ):
                accepted.append(report)
            else:
                rejected.append(report)
        return accepted, rejected
