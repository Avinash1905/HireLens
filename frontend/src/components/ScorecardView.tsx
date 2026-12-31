import React from "react";
import type { Scorecard } from "../types";

export interface ScorecardViewProps {
  scorecards: Scorecard[];
}

export const ScorecardView: React.FC<ScorecardViewProps> = ({ scorecards }) => {
  if (scorecards.length === 0) {
    return (
      <section aria-label="Interview scorecards" className="scorecard-view">
        <p>No scorecards submitted yet.</p>
      </section>
    );
  }

  return (
    <section aria-label="Interview scorecards" className="scorecard-view">
      <h3>Interview Scorecards ({scorecards.length})</h3>
      {scorecards.map((card) => (
        <article key={card.scorecard_id} className="scorecard-card">
          <header>
            <strong>Interviewer: {card.interviewer_id}</strong>
            <span data-testid={`rec-${card.scorecard_id}`}>
              {card.recommendation.replace(/_/g, " ").toUpperCase()}
            </span>
            <span>Avg: {card.average_rating.toFixed(2)} / 4.00</span>
          </header>
          <ul>
            {card.criteria.map((criterion) => (
              <li key={criterion.competency}>
                <strong>{criterion.competency}</strong>: {criterion.rating}/4
                {criterion.evidence ? ` — ${criterion.evidence}` : ""}
              </li>
            ))}
          </ul>
          {card.notes && <p>{card.notes}</p>}
        </article>
      ))}
    </section>
  );
};
