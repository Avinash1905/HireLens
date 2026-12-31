import React, { useState } from "react";
import { CandidateList } from "./components/CandidateList";
import { FairnessAudit } from "./components/FairnessAudit";
import { JdLinter } from "./components/JdLinter";
import { MatchBreakdown } from "./components/MatchBreakdown";
import { PipelineBoard } from "./components/PipelineBoard";
import { ScorecardView } from "./components/ScorecardView";
import type {
  Candidate,
  FairnessAuditResponse,
  JdLintResponse,
  MatchResultItem,
  PipelineStage,
  Scorecard,
} from "./types";

type TabId = "pipeline" | "candidates" | "fairness" | "linter";

export interface AppProps {
  initialCandidates?: Candidate[];
  initialMatches?: Record<string, MatchResultItem>;
  initialScorecards?: Scorecard[];
  initialAudit?: FairnessAuditResponse | null;
  onLintJd?: (text: string, roleTitle: string) => Promise<JdLintResponse> | JdLintResponse;
}

export const App: React.FC<AppProps> = ({
  initialCandidates = [],
  initialMatches = {},
  initialScorecards = [],
  initialAudit = null,
  onLintJd,
}) => {
  const [activeTab, setActiveTab] = useState<TabId>("pipeline");
  const [candidates, setCandidates] = useState<Candidate[]>(initialCandidates);
  const [selectedId, setSelectedId] = useState<string | null>(
    initialCandidates[0]?.candidate_id ?? null,
  );
  const [blindMode, setBlindMode] = useState(false);

  const handleMoveStage = (candidateId: string, nextStage: PipelineStage) => {
    setCandidates((prev) =>
      prev.map((c) => (c.candidate_id === candidateId ? { ...c, stage: nextStage } : c)),
    );
  };

  const selectedMatch = selectedId ? (initialMatches[selectedId] ?? null) : null;
  const selectedScorecards = selectedId
    ? initialScorecards.filter((s) => s.candidate_id === selectedId)
    : initialScorecards;

  return (
    <div className="hirelens-app">
      <header className="app-header">
        <h1>HireLens</h1>
        <label>
          <input
            type="checkbox"
            checked={blindMode}
            onChange={(e) => setBlindMode(e.target.checked)}
          />
          Blind review mode
        </label>
        <nav aria-label="Primary navigation">
          {(["pipeline", "candidates", "fairness", "linter"] as TabId[]).map((tab) => (
            <button
              key={tab}
              type="button"
              aria-pressed={activeTab === tab}
              onClick={() => setActiveTab(tab)}
            >
              {tab.charAt(0).toUpperCase() + tab.slice(1)}
            </button>
          ))}
        </nav>
      </header>

      <main>
        {activeTab === "pipeline" && (
          <>
            <PipelineBoard
              candidates={candidates}
              selectedCandidateId={selectedId}
              blindMode={blindMode}
              onSelectCandidate={(c) => setSelectedId(c.candidate_id)}
              onMoveStage={handleMoveStage}
            />
            <MatchBreakdown match={selectedMatch} />
            <ScorecardView scorecards={selectedScorecards} />
          </>
        )}
        {activeTab === "candidates" && (
          <CandidateList
            candidates={candidates}
            selectedCandidateId={selectedId}
            blindMode={blindMode}
            onSelectCandidate={(c) => setSelectedId(c.candidate_id)}
          />
        )}
        {activeTab === "fairness" && <FairnessAudit audit={initialAudit} />}
        {activeTab === "linter" && <JdLinter onLint={onLintJd} />}
      </main>
    </div>
  );
};

export default App;
