import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { apiClient, ApiError, isAbortError } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type {
  AuditLogItem,
  AuthenticationReportData,
  SessionHistoryData,
} from "../types/api";
import { ErrorPage } from "./ErrorPage";

export function SessionReportPage() {
  const { sessionId } = useParams<{ sessionId: string }>();
  const [report, setReport] = useState<AuthenticationReportData | null>(null);
  const [history, setHistory] = useState<SessionHistoryData | null>(null);
  const [audits, setAudits] = useState<AuditLogItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [accessDenied, setAccessDenied] = useState(false);
  const [notFound, setNotFound] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    const controller = new AbortController();
    setAccessDenied(false);
    setNotFound(false);
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [rep, hist, aud] = await Promise.all([
          apiClient.getSessionReport(sessionId!, controller.signal),
          apiClient.getSessionHistory(sessionId!, controller.signal),
          apiClient.listAuditLogs({ resourceReference: sessionId!, skip: 0, limit: 50 }, controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setReport(rep);
        setHistory(hist);
        setAudits(aud.items);
      } catch (err) {
        if (controller.signal.aborted || isAbortError(err)) return;
        if (err instanceof ApiError) {
          if (err.status === 403) setAccessDenied(true);
          else if (err.status === 404) setNotFound(true);
          else setError(err.message);
        } else {
          setError("Failed to load session report.");
        }
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    load();
    return () => {
      controller.abort();
    };
  }, [sessionId]);

  if (accessDenied) {
    return (
      <ErrorPage
        code={403}
        title="Access Denied"
        message="You are not authorized to view this session report or audit trail."
      />
    );
  }

  if (notFound) {
    return (
      <ErrorPage
        code={404}
        title="Report Not Found"
        message="No verification session or report was found for this identifier."
      />
    );
  }

  if (loading) {
    return (
      <div className="card" role="status" aria-live="polite">
        <span className="tech-label">Compiling Persisted Report</span>
        <p className="muted" style={{ margin: "0.35rem 0 0" }}>Loading structured assessment report...</p>
      </div>
    );
  }

  if (error || !report) {
    return (
      <div className="alert alert-error" role="alert">
        {error || "Report unavailable."}
      </div>
    );
  }

  const isConflict = report.report_status === "INCONCLUSIVE_RECORD_CONFLICT";
  const modalities = Object.values(report.evidence_by_modality);

  return (
    <div className="page-container">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <span className="tech-label">Structured Verification Assessment</span>
          <h1 className="editorial-title">Assessment Report: {report.session_reference}</h1>
          <p className="muted" style={{ margin: "0.35rem 0 0" }}>
            Report ID: <code>{report.report_id}</code> · Generated:{" "}
            {new Date(report.generated_at).toLocaleString()}
          </p>
        </div>
        <Link className="btn btn-secondary" to={`/sessions/${report.session_id}`}>
          Back to Session Workflow
        </Link>
      </div>

      {isConflict && (
        <div className="alert alert-error" role="alert">
          <strong>Record Conflict Detected:</strong> The persisted decision record disagrees with
          its linked audit snapshot. Manual analyst review is required.
        </div>
      )}

      <section className="card-light" aria-labelledby="summary-heading">
        <span className="tech-label">Executive Verification Summary</span>
        <h2 id="summary-heading" className="section-title" style={{ marginTop: "0.3rem", color: "var(--text-dark)" }}>
          Decision Summary
        </h2>
        <p>
          <strong>Report Status:</strong> <StatusBadge status={report.report_status} /> ·{" "}
          <strong>Safe Next Action:</strong> {report.safe_next_action || "N/A"}
        </p>
        <p>
          <strong>Calibrated Risk Score:</strong>{" "}
          {report.is_calibrated && report.risk_score_100 !== null
            ? `${report.risk_score_100}`
            : "Uncalibrated / Experimental (Not a probability)"}
        </p>
        <p className="muted">
          Experimental={String(report.is_experimental)} · Calibrated=
          {String(report.is_calibrated)} · Production Approved=
          {String(report.is_production_approved)}
        </p>
        {report.explanations.length > 0 && (
          <ul>
            {report.explanations.map((ex, i) => (
              <li key={i}>{ex}</li>
            ))}
          </ul>
        )}
        <div className="alert alert-warning" style={{ marginTop: "0.75rem" }}>
          {report.disclaimer}
        </div>
      </section>

      <section className="card" aria-labelledby="modality-heading">
        <span className="tech-label">Per-Modality Breakdown</span>
        <h2 id="modality-heading" className="section-title" style={{ marginTop: "0.25rem" }}>
          Modality Evidence Summary
        </h2>
        {modalities.length === 0 ? (
          <p className="muted">No modality evidence recorded.</p>
        ) : (
          <div className="grid-modules">
            {modalities.map((m) => (
              <div key={m.modality} className="module-card">
                <div className="module-card-header">
                  <strong style={{ textTransform: "uppercase" }}>{m.modality}</strong>
                  <StatusBadge status={m.latest_status || m.availability} />
                </div>
                <div className="module-meta">
                  <div>Availability: {m.availability}</div>
                  <div>Predicted: {m.latest_predicted_class || "N/A"}</div>
                  <div>
                    Calibration: {m.is_calibrated ? "Calibrated" : "Experimental / Uncalibrated"}
                  </div>
                  {m.notes && m.notes.length > 0 && (
                    <ul style={{ margin: "0.35rem 0 0", paddingLeft: "1.1rem", fontSize: "0.82rem" }}>
                      {m.notes.map((n, idx) => (
                        <li key={idx}>{n}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="card" aria-labelledby="audit-heading">
        <span className="tech-label">Append-Only Security Ledger</span>
        <h2 id="audit-heading" className="section-title" style={{ marginTop: "0.25rem" }}>
          Session Audit Trail ({audits.length || history?.audit_events.length || 0})
        </h2>
        {(audits.length > 0 ? audits : history?.audit_events || []).length === 0 ? (
          <p className="muted">No audit events recorded for this session.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Event Type</th>
                  <th>Outcome</th>
                  <th>Resource Ref</th>
                </tr>
              </thead>
              <tbody>
                {(audits.length > 0 ? audits : history?.audit_events || []).map((ev) => (
                  <tr key={ev.audit_id}>
                    <td>{new Date(ev.timestamp).toLocaleString()}</td>
                    <td><code>{ev.event_type}</code></td>
                    <td>{ev.outcome}</td>
                    <td><code>{ev.resource_reference || "N/A"}</code></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
