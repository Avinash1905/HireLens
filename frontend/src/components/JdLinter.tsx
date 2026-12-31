import React, { useState } from "react";
import type { JdLintResponse } from "../types";

export interface JdLinterProps {
  onLint?: (text: string, roleTitle: string) => Promise<JdLintResponse> | JdLintResponse;
  initialResult?: JdLintResponse | null;
}

export const JdLinter: React.FC<JdLinterProps> = ({ onLint, initialResult = null }) => {
  const [roleTitle, setRoleTitle] = useState("");
  const [text, setText] = useState("");
  const [result, setResult] = useState<JdLintResponse | null>(initialResult);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!text.trim() || !onLint) return;
    setSubmitting(true);
    try {
      const lintResult = await onLint(text, roleTitle);
      setResult(lintResult);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section aria-label="Job description linter" className="jd-linter">
      <h3>JD Bias Linter</h3>
      <form onSubmit={handleSubmit}>
        <label htmlFor="jd-role-title">Role title</label>
        <input
          id="jd-role-title"
          type="text"
          value={roleTitle}
          onChange={(e) => setRoleTitle(e.target.value)}
          placeholder="Senior Backend Engineer"
        />

        <label htmlFor="jd-body">Job description</label>
        <textarea
          id="jd-body"
          rows={5}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste job description text to scan for biased language..."
        />

        <button type="submit" disabled={submitting || !text.trim()}>
          {submitting ? "Scanning..." : "Scan Job Description"}
        </button>
      </form>

      {result && (
        <div data-testid="jd-lint-result">
          <p>
            Inclusivity score: <strong>{result.inclusivity_score}/100</strong> (
            {result.issue_count} issues)
          </p>
          {result.issues.length > 0 && (
            <ul>
              {result.issues.map((issue) => (
                <li key={`${issue.term}-${issue.category}`}>
                  <strong>{issue.term}</strong> ({issue.category}, {issue.severity}) — consider{" "}
                  <em>{issue.suggestion}</em>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
};
