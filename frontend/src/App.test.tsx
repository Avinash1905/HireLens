import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";
import type { Candidate, FairnessAuditResponse, MatchResultItem, Scorecard } from "./types";

const sampleCandidates: Candidate[] = [
  {
    candidate_id: "c-1",
    full_name: "Jordan Rivera",
    email: "jordan@example.com",
    job_id: "job-1",
    stage: "applied",
    skills: ["python", "fastapi", "postgresql"],
    years_experience: 6,
    resume_text: "Senior Python engineer",
    blind_mode: false,
    metadata: {},
    created_at: "2026-01-01T00:00:00Z",
  },
];

const sampleMatches: Record<string, MatchResultItem> = {
  "c-1": {
    candidate_id: "c-1",
    job_id: "job-1",
    total_score: 0.88,
    band: "strong_match",
    matched_skills: ["python", "fastapi"],
    missing_skills: ["kubernetes"],
    dimensions: [
      { name: "skills", score: 0.85, weight: 0.55, contribution: 0.4675 },
      { name: "lexical", score: 0.91, weight: 0.45, contribution: 0.4095 },
    ],
    rank: 1,
  },
};

const sampleScorecards: Scorecard[] = [
  {
    scorecard_id: "sc-1",
    interview_id: "int-1",
    candidate_id: "c-1",
    interviewer_id: "rev-1",
    recommendation: "strong_yes",
    average_rating: 3.5,
    criteria: [{ competency: "system_design", rating: 4, evidence: "Clean architecture" }],
    notes: "Strong hire",
    submitted_at: "2026-01-02T00:00:00Z",
  },
];

const sampleAudit: FairnessAuditResponse = {
  job_id: "job-1",
  overall_status: "pass",
  reports: [
    {
      auditor_name: "disparate_impact_four_fifths",
      status: "pass",
      summary: "All evaluated groups satisfy the four-fifths threshold.",
      metrics: {},
      findings: [],
      evaluated_at: "2026-01-03T00:00:00Z",
    },
  ],
  summary: { overall_status: "pass", report_count: 1, failing_auditors: [] },
  evaluated_at: "2026-01-03T00:00:00Z",
};

describe("HireLens App", () => {
  it("renders pipeline board, match breakdown, and supports blind mode toggle", () => {
    render(
      <App
        initialCandidates={sampleCandidates}
        initialMatches={sampleMatches}
        initialScorecards={sampleScorecards}
        initialAudit={sampleAudit}
      />,
    );

    expect(screen.getByText("Jordan Rivera")).toBeTruthy();
    expect(screen.getByTestId("match-score").textContent).toBe("88%");
    expect(screen.getByTestId("rec-sc-1").textContent).toBe("STRONG YES");

    fireEvent.click(screen.getByLabelText("Blind review mode"));
    expect(screen.queryByText("Jordan Rivera")).toBeNull();
    expect(screen.getByText("Candidate c-1")).toBeTruthy();
  });

  it("advances candidate stage across pipeline columns", () => {
    render(<App initialCandidates={sampleCandidates} />);
    const appliedColumn = screen.getByTestId("stage-applied");
    expect(appliedColumn.textContent).toContain("Jordan Rivera");

    fireEvent.click(screen.getByLabelText("Advance c-1 to Screening"));
    const screeningColumn = screen.getByTestId("stage-screening");
    expect(screeningColumn.textContent).toContain("Jordan Rivera");
  });

  it("switches to fairness and linter tabs and runs JD bias lint", async () => {
    const onLintJd = vi.fn().mockResolvedValue({
      role_title: "Backend Engineer",
      inclusivity_score: 90,
      issue_count: 1,
      issues: [
        {
          term: "rockstar",
          category: "exclusionary",
          suggestion: "skilled engineer",
          severity: "medium",
        },
      ],
    });

    render(<App initialAudit={sampleAudit} onLintJd={onLintJd} />);

    fireEvent.click(screen.getByRole("button", { name: "Fairness" }));
    expect(screen.getByTestId("fairness-status").textContent).toBe("PASS");

    fireEvent.click(screen.getByRole("button", { name: "Linter" }));
    fireEvent.change(screen.getByLabelText("Job description"), {
      target: { value: "Looking for a rockstar developer" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Scan Job Description" }));

    await waitFor(() => {
      expect(onLintJd).toHaveBeenCalledTimes(1);
      expect(screen.getByTestId("jd-lint-result").textContent).toContain("90/100");
    });
  });
});
