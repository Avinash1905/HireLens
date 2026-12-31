import React from "react";
import type { Candidate, PipelineStage } from "../types";

export const ACTIVE_STAGES: PipelineStage[] = [
  "applied",
  "screening",
  "technical",
  "onsite",
  "offer",
  "hired",
];

const STAGE_LABELS: Record<PipelineStage, string> = {
  applied: "Applied",
  screening: "Screening",
  technical: "Technical",
  onsite: "Onsite",
  offer: "Offer",
  hired: "Hired",
  rejected: "Rejected",
};

export interface PipelineBoardProps {
  candidates: Candidate[];
  selectedCandidateId?: string | null;
  blindMode?: boolean;
  onSelectCandidate?: (candidate: Candidate) => void;
  onMoveStage?: (candidateId: string, nextStage: PipelineStage) => void;
}

export const PipelineBoard: React.FC<PipelineBoardProps> = ({
  candidates,
  selectedCandidateId,
  blindMode = false,
  onSelectCandidate,
  onMoveStage,
}) => {
  return (
    <section aria-label="Job pipeline board" className="pipeline-board">
      {ACTIVE_STAGES.map((stage) => {
        const members = candidates.filter((c) => c.stage === stage);
        const stageIdx = ACTIVE_STAGES.indexOf(stage);
        const nextStage = stageIdx < ACTIVE_STAGES.length - 1 ? ACTIVE_STAGES[stageIdx + 1] : null;

        return (
          <div key={stage} data-testid={`stage-${stage}`} className="pipeline-column">
            <header>
              <h3>{STAGE_LABELS[stage]}</h3>
              <span aria-label={`${STAGE_LABELS[stage]} count`}>{members.length}</span>
            </header>
            <ul>
              {members.map((candidate) => {
                const isSelected = candidate.candidate_id === selectedCandidateId;
                const displayName =
                  blindMode || candidate.blind_mode
                    ? `Candidate ${candidate.candidate_id}`
                    : candidate.full_name;
                return (
                  <li key={candidate.candidate_id} data-selected={isSelected ? "true" : "false"}>
                    <button
                      type="button"
                      onClick={() => onSelectCandidate?.(candidate)}
                      className="candidate-card"
                    >
                      <strong>{displayName}</strong>
                      <span>{candidate.years_experience} yrs</span>
                    </button>
                    {nextStage && onMoveStage && (
                      <button
                        type="button"
                        aria-label={`Advance ${candidate.candidate_id} to ${STAGE_LABELS[nextStage]}`}
                        onClick={() => onMoveStage(candidate.candidate_id, nextStage)}
                      >
                        Advance
                      </button>
                    )}
                  </li>
                );
              })}
              {members.length === 0 && <li className="empty-stage">No candidates</li>}
            </ul>
          </div>
        );
      })}
    </section>
  );
};
