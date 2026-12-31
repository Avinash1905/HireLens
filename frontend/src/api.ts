import type {
  Candidate,
  FairnessAuditResponse,
  JdLintResponse,
  MatchResponse,
  PipelineStage,
  Scorecard,
} from "./types";

export class HireLensApiError extends Error {
  public readonly status: number;
  public readonly payload: unknown;

  constructor(status: number, message: string, payload?: unknown) {
    super(message);
    this.name = "HireLensApiError";
    this.status = status;
    this.payload = payload;
  }
}

export interface ApiClientOptions {
  baseUrl?: string;
  apiKey?: string;
  fetchImpl?: typeof fetch;
}

export class HireLensApiClient {
  private readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly fetchImpl: typeof fetch;

  constructor(options: ApiClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8000").replace(/\/+$/, "");
    this.apiKey = options.apiKey;
    this.fetchImpl = options.fetchImpl ?? fetch.bind(globalThis);
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers: Record<string, string> = {
      Accept: "application/json",
      "Content-Type": "application/json",
      ...(init.headers as Record<string, string> | undefined),
    };
    if (this.apiKey) {
      headers.Authorization = `Bearer ${this.apiKey}`;
    }

    const response = await this.fetchImpl(`${this.baseUrl}${path}`, {
      ...init,
      headers,
    });

    if (!response.ok) {
      let body: unknown = null;
      try {
        body = await response.json();
      } catch {
        body = await response.text();
      }
      const message =
        typeof body === "object" && body !== null && "detail" in body
          ? String((body as { detail: unknown }).detail)
          : `Request failed with status ${response.status}`;
      throw new HireLensApiError(response.status, message, body);
    }

    if (response.status === 204) {
      return undefined as T;
    }
    return (await response.json()) as T;
  }

  listCandidates(params?: { job_id?: string; stage?: PipelineStage }): Promise<Candidate[]> {
    const query = new URLSearchParams();
    if (params?.job_id) query.set("job_id", params.job_id);
    if (params?.stage) query.set("stage", params.stage);
    const suffix = query.toString() ? `?${query.toString()}` : "";
    return this.request<Candidate[]>(`/api/v1/candidates${suffix}`);
  }

  updateCandidateStage(candidateId: string, stage: PipelineStage): Promise<Candidate> {
    return this.request<Candidate>(`/api/v1/candidates/${encodeURIComponent(candidateId)}`, {
      method: "PATCH",
      body: JSON.stringify({ stage }),
    });
  }

  runMatch(payload: {
    job_id: string;
    job_description: string;
    required_skills?: string[];
    top_k?: number;
  }): Promise<MatchResponse> {
    return this.request<MatchResponse>("/api/v1/match", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  listScorecards(candidateId?: string): Promise<Scorecard[]> {
    const suffix = candidateId ? `?candidate_id=${encodeURIComponent(candidateId)}` : "";
    return this.request<Scorecard[]>(`/api/v1/scorecards${suffix}`);
  }

  runFairnessAudit(payload: {
    job_id: string;
    protected_attributes: string[];
    outcomes: Array<{
      candidate_id: string;
      selected: boolean;
      score: number;
      attributes: Record<string, string>;
      qualified?: boolean;
    }>;
  }): Promise<FairnessAuditResponse> {
    return this.request<FairnessAuditResponse>("/api/v1/admin/fairness/audit", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  lintJobDescription(text: string, roleTitle = ""): Promise<JdLintResponse> {
    return this.request<JdLintResponse>("/api/v1/admin/jd/lint", {
      method: "POST",
      body: JSON.stringify({ text, role_title: roleTitle }),
    });
  }
}

export const defaultApiClient = new HireLensApiClient();
