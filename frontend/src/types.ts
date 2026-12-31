export type PipelineStage =
  | "applied"
  | "screening"
  | "technical"
  | "onsite"
  | "offer"
  | "hired"
  | "rejected";

export type Recommendation = "strong_no" | "no" | "yes" | "strong_yes";

export interface Candidate {
  candidate_id: string;
  full_name: string;
  email: string;
  job_id: string;
  stage: PipelineStage;
  skills: string[];
  years_experience: number;
  resume_text: string;
  blind_mode: boolean;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface MatchDimensionScore {
  name: string;
  score: number;
  weight: number;
  contribution: number;
}

export interface MatchResultItem {
  candidate_id: string;
  job_id: string;
  total_score: number;
  band: string;
  matched_skills: string[];
  missing_skills: string[];
  dimensions: MatchDimensionScore[];
  rank: number;
}

export interface MatchResponse {
  job_id: string;
  total_candidates: number;
  results: MatchResultItem[];
}

export interface ScorecardCriterion {
  competency: string;
  rating: number;
  evidence: string;
}

export interface Scorecard {
  scorecard_id: string;
  interview_id: string;
  candidate_id: string;
  interviewer_id: string;
  recommendation: Recommendation;
  average_rating: number;
  criteria: ScorecardCriterion[];
  notes: string;
  submitted_at: string;
}

export interface FairnessFinding {
  code: string;
  message: string;
  severity: "info" | "low" | "medium" | "high" | "critical";
  attribute: string | null;
  group: string | null;
  metric_value: number | null;
  threshold: number | null;
  recommendation: string;
}

export interface FairnessReport {
  auditor_name: string;
  status: "pass" | "warn" | "fail" | "insufficient_data";
  summary: string;
  metrics: Record<string, unknown>;
  findings: FairnessFinding[];
  evaluated_at: string;
}

export interface FairnessAuditResponse {
  job_id: string;
  overall_status: "pass" | "warn" | "fail" | "insufficient_data";
  reports: FairnessReport[];
  summary: {
    overall_status: string;
    report_count: number;
    failing_auditors: string[];
  };
  evaluated_at: string;
}

export interface JdLintIssue {
  term: string;
  category: string;
  suggestion: string;
  severity: "low" | "medium" | "high";
}

export interface JdLintResponse {
  role_title: string;
  inclusivity_score: number;
  issue_count: number;
  issues: JdLintIssue[];
}
