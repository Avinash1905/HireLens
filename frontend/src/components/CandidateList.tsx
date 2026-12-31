import React, { useMemo, useState } from "react";
import type { Candidate } from "../types";

export interface CandidateListProps {
  candidates: Candidate[];
  selectedCandidateId?: string | null;
  blindMode?: boolean;
  onSelectCandidate?: (candidate: Candidate) => void;
}

export const CandidateList: React.FC<CandidateListProps> = ({
  candidates,
  selectedCandidateId,
  blindMode = false,
  onSelectCandidate,
}) => {
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return candidates;
    return candidates.filter(
      (c) =>
        c.candidate_id.toLowerCase().includes(q) ||
        (!blindMode && !c.blind_mode && c.full_name.toLowerCase().includes(q)) ||
        c.skills.some((skill) => skill.toLowerCase().includes(q)),
    );
  }, [candidates, query, blindMode]);

  return (
    <section aria-label="Candidate list" className="candidate-list">
      <div className="candidate-list-controls">
        <label htmlFor="candidate-search">Filter candidates</label>
        <input
          id="candidate-search"
          type="search"
          placeholder="Search by skill or ID..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>
      <table>
        <thead>
          <tr>
            <th>Candidate</th>
            <th>Stage</th>
            <th>Experience</th>
            <th>Skills</th>
          </tr>
        </thead>
        <tbody>
          {filtered.map((candidate) => {
            const label =
              blindMode || candidate.blind_mode
                ? `Candidate ${candidate.candidate_id}`
                : candidate.full_name;
            const active = candidate.candidate_id === selectedCandidateId;
            return (
              <tr
                key={candidate.candidate_id}
                aria-selected={active}
                onClick={() => onSelectCandidate?.(candidate)}
              >
                <td>{label}</td>
                <td>{candidate.stage}</td>
                <td>{candidate.years_experience} yrs</td>
                <td>{candidate.skills.join(", ")}</td>
              </tr>
            );
          })}
          {filtered.length === 0 && (
            <tr>
              <td colSpan={4}>No matching candidates.</td>
            </tr>
          )}
        </tbody>
      </table>
    </section>
  );
};
