import React from "react";
import type { MatchResultItem } from "../types";

export interface MatchBreakdownProps {
  match: MatchResultItem | null;
}

export const MatchBreakdown: React.FC<MatchBreakdownProps> = ({ match }) => {
  if (!match) {
    return (
      <section aria-label="Match breakdown" className="match-breakdown">
        <p>Select a candidate to inspect their match breakdown.</p>
      </section>
    );
  }

  const pct = Math.round(match.total_score * 100);

  return (
    <section aria-label="Match breakdown" className="match-breakdown">
      <header>
        <h3>Match Breakdown: {match.candidate_id}</h3>
        <span data-testid="match-score">{pct}%</span>
        <span data-testid="match-band">{match.band.replace(/_/g, " ")}</span>
      </header>

      <div className="match-dimensions">
        <h4>Score Dimensions</h4>
        <ul>
          {match.dimensions.map((dim) => (
            <li key={dim.name}>
              <span>{dim.name}</span>
              <progress value={dim.score} max={1} aria-label={`${dim.name} score`} />
              <span>
                {Math.round(dim.score * 100)}% (weight {Math.round(dim.weight * 100)}%)
              </span>
            </li>
          ))}
        </ul>
      </div>

      <div className="match-skills">
        <div>
          <h4>Matched Skills</h4>
          <p>{match.matched_skills.length > 0 ? match.matched_skills.join(", ") : "None"}</p>
        </div>
        <div>
          <h4>Missing Skills</h4>
          <p>{match.missing_skills.length > 0 ? match.missing_skills.join(", ") : "None"}</p>
        </div>
      </div>
    </section>
  );
};
