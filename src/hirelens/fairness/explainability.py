"""Candidate decision explainability cards and counterfactual hints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class FactorContribution:
    """Weighted influence of a single rubric factor on a candidate score."""

    name: str
    raw_value: float
    weight: float
    baseline: float
    evidence: str = ""

    @property
    def weighted_score(self) -> float:
        """Absolute weighted contribution toward final score."""
        return self.raw_value * self.weight

    @property
    def delta_from_baseline(self) -> float:
        """Weighted contribution relative to the configured baseline score."""
        return (self.raw_value - self.baseline) * self.weight

    @property
    def headroom(self) -> float:
        """Maximum additional weighted points achievable by reaching 1.0."""
        return max(0.0, (1.0 - self.raw_value) * self.weight)

    def to_dict(self) -> dict[str, object]:
        """Serialize factor details to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "raw_value": round(self.raw_value, 4),
            "weight": round(self.weight, 4),
            "baseline": round(self.baseline, 4),
            "weighted_score": round(self.weighted_score, 4),
            "delta_from_baseline": round(self.delta_from_baseline, 4),
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class CounterfactualHint:
    """Actionable hint showing which factor improvement would cross the cutoff."""

    factor_name: str
    current_value: float
    target_value: float
    projected_score: float

    def to_dict(self) -> dict[str, object]:
        """Serialize counterfactual hint."""
        return {
            "factor_name": self.factor_name,
            "current_value": round(self.current_value, 4),
            "target_value": round(self.target_value, 4),
            "projected_score": round(self.projected_score, 4),
        }


@dataclass(frozen=True)
class ExplainabilityCard:
    """Structured explanation for an individual candidate scoring decision."""

    candidate_id: str
    job_id: str
    final_score: float
    cutoff: float
    decision: str
    factors: tuple[FactorContribution, ...]
    strengths: tuple[str, ...]
    gaps: tuple[str, ...]
    counterfactuals: tuple[CounterfactualHint, ...]
    notes: tuple[str, ...] = ()

    @property
    def margin(self) -> float:
        """Signed distance between final score and decision cutoff."""
        return self.final_score - self.cutoff

    def to_dict(self) -> dict[str, object]:
        """Serialize card to a plain dictionary."""
        return {
            "candidate_id": self.candidate_id,
            "job_id": self.job_id,
            "final_score": round(self.final_score, 4),
            "cutoff": round(self.cutoff, 4),
            "margin": round(self.margin, 4),
            "decision": self.decision,
            "strengths": list(self.strengths),
            "gaps": list(self.gaps),
            "factors": [f.to_dict() for f in self.factors],
            "counterfactuals": [c.to_dict() for c in self.counterfactuals],
            "notes": list(self.notes),
        }

    def to_markdown(self) -> str:
        """Render the decision card as concise markdown for recruiter review."""
        lines = [
            f"### Decision Card: {self.candidate_id} ({self.job_id})",
            f"- **Decision:** `{self.decision}` | **Score:** `{self.final_score:.3f}` | **Cutoff:** `{self.cutoff:.3f}` (margin `{self.margin:+.3f}`)",
            "",
            "| Factor | Raw | Weight | Weighted | Delta vs Baseline |",
            "|---|---:|---:|---:|---:|",
        ]
        for f in self.factors:
            lines.append(
                f"| {f.name} | {f.raw_value:.3f} | {f.weight:.2f} | "
                f"{f.weighted_score:.3f} | {f.delta_from_baseline:+.3f} |"
            )
        if self.strengths:
            lines.append("\n**Key Strengths:** " + "; ".join(self.strengths))
        if self.gaps:
            lines.append("**Key Gaps:** " + "; ".join(self.gaps))
        if self.counterfactuals:
            hints = [
                f"{c.factor_name}: {c.current_value:.2f} -> {c.target_value:.2f} (score {c.projected_score:.3f})"
                for c in self.counterfactuals
            ]
            lines.append("**Paths to Cutoff:** " + "; ".join(hints))
        if self.notes:
            lines.append("**Notes:** " + " ".join(self.notes))
        return "\n".join(lines)


class ExplainabilityCardBuilder:
    """Constructs auditable explainability cards from factor scores and weights."""

    def __init__(
        self,
        weights: Mapping[str, float],
        baselines: Mapping[str, float] | None = None,
        top_k: int = 3,
    ) -> None:
        if not weights:
            raise ValueError("weights must not be empty")
        total_weight = sum(weights.values())
        if total_weight <= 0.0:
            raise ValueError("Sum of weights must be positive")
        self.weights: dict[str, float] = {k: v / total_weight for k, v in weights.items()}
        self.baselines: dict[str, float] = dict(baselines or {})
        self.top_k = max(1, top_k)

    def build(
        self,
        candidate_id: str,
        job_id: str,
        scores: Mapping[str, float],
        cutoff: float,
        evidence: Mapping[str, str] | None = None,
        decision_override: str | None = None,
        notes: Sequence[str] = (),
    ) -> ExplainabilityCard:
        """Build an ExplainabilityCard for one candidate evaluation."""
        ev_map = evidence or {}
        factors: list[FactorContribution] = []
        for name, weight in self.weights.items():
            raw = min(max(float(scores.get(name, 0.0)), 0.0), 1.0)
            baseline = min(max(float(self.baselines.get(name, 0.5)), 0.0), 1.0)
            factors.append(
                FactorContribution(
                    name=name,
                    raw_value=raw,
                    weight=weight,
                    baseline=baseline,
                    evidence=ev_map.get(name, ""),
                )
            )

        final_score = sum(f.weighted_score for f in factors)
        decision = decision_override or ("advance" if final_score >= cutoff else "hold")
        sorted_by_delta = sorted(factors, key=lambda f: f.delta_from_baseline, reverse=True)
        strengths = tuple(f.name for f in sorted_by_delta[: self.top_k] if f.delta_from_baseline > 0.0)
        gaps = tuple(f.name for f in reversed(sorted_by_delta) if f.delta_from_baseline < 0.0)[: self.top_k]

        counterfactuals = self._build_counterfactuals(factors, final_score, cutoff)
        return ExplainabilityCard(
            candidate_id=candidate_id,
            job_id=job_id,
            final_score=final_score,
            cutoff=cutoff,
            decision=decision,
            factors=tuple(sorted_by_delta),
            strengths=strengths,
            gaps=gaps,
            counterfactuals=counterfactuals,
            notes=tuple(notes),
        )

    def _build_counterfactuals(
        self,
        factors: Sequence[FactorContribution],
        final_score: float,
        cutoff: float,
    ) -> tuple[CounterfactualHint, ...]:
        deficit = cutoff - final_score
        if deficit <= 0.0:
            return ()
        hints: list[CounterfactualHint] = []
        for factor in sorted(factors, key=lambda f: f.headroom, reverse=True):
            if factor.weight <= 0.0 or factor.headroom < deficit:
                continue
            target = min(1.0, factor.raw_value + (deficit / factor.weight))
            projected = final_score + (target - factor.raw_value) * factor.weight
            hints.append(
                CounterfactualHint(
                    factor_name=factor.name,
                    current_value=factor.raw_value,
                    target_value=target,
                    projected_score=projected,
                )
            )
            if len(hints) >= self.top_k:
                break
        return tuple(hints)
