import React from "react";
import type { FairnessAuditResponse } from "../types";

export interface FairnessAuditProps {
  audit: FairnessAuditResponse | null;
}

export const FairnessAudit: React.FC<FairnessAuditProps> = ({ audit }) => {
  if (!audit) {
    return (
      <section aria-label="Fairness audit" className="fairness-audit">
        <p>Run a fairness audit to inspect four-fifths ratios and parity metrics.</p>
      </section>
    );
  }

  return (
    <section aria-label="Fairness audit" className="fairness-audit">
      <header>
        <h3>Fairness Audit: {audit.job_id}</h3>
        <span data-testid="fairness-status">{audit.overall_status.toUpperCase()}</span>
      </header>

      {audit.reports.map((report) => (
        <article key={report.auditor_name} className="audit-report-card">
          <h4>
            {report.auditor_name} — {report.status.toUpperCase()}
          </h4>
          <p>{report.summary}</p>
          {report.findings.length > 0 && (
            <ul>
              {report.findings.map((finding, index) => (
                <li key={`${finding.code}-${index}`}>
                  <strong>[{finding.severity.toUpperCase()}]</strong> {finding.message}
                  {finding.recommendation ? ` (${finding.recommendation})` : ""}
                </li>
              ))}
            </ul>
          )}
        </article>
      ))}
    </section>
  );
};
