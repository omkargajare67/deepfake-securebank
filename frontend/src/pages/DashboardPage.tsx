import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiClient, ApiError, isAbortError } from "../api/client";
import { HalftoneIdentityVisual } from "../components/HalftoneIdentityVisual";
import { StatusBadge } from "../components/StatusBadge";
import type {
  DecisionHistoryItem,
  HealthLiveness,
  HealthReadiness,
  VerificationSessionItem,
} from "../types/api";

export function DashboardPage() {
  const [liveness, setLiveness] = useState<HealthLiveness | null>(null);
  const [readiness, setReadiness] = useState<HealthReadiness | null>(null);
  const [sessions, setSessions] = useState<VerificationSessionItem[]>([]);
  const [decisions, setDecisions] = useState<DecisionHistoryItem[]>([]);
  const [sessionTotal, setSessionTotal] = useState(0);
  const [decisionTotal, setDecisionTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    async function loadDashboard() {
      setLoading(true);
      setError(null);
      try {
        const [liveRes, readyRes, sessRes, decRes] = await Promise.all([
          apiClient.getLiveness(controller.signal),
          apiClient.getReadiness(controller.signal).catch((err) => {
            if (err instanceof ApiError && err.status === 503) {
              return {
                status: "not_ready" as const,
                service: "deepfake-securebank-api",
                version: "0.5.0",
                database: "unavailable" as const,
                timestamp: new Date().toISOString(),
              };
            }
            throw err;
          }),
          apiClient.listSessions(0, 5, controller.signal),
          apiClient.listDecisions({ skip: 0, limit: 5 }, controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setLiveness(liveRes);
        setReadiness(readyRes);
        setSessions(sessRes.items);
        setSessionTotal(sessRes.total);
        setDecisions(decRes.items);
        setDecisionTotal(decRes.total);
      } catch (err) {
        if (controller.signal.aborted || isAbortError(err)) return;
        setError(err instanceof ApiError ? err.message : "Failed to load dashboard.");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    loadDashboard();
    return () => {
      controller.abort();
    };
  }, []);

  return (
    <div className="page-container">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <span className="tech-label">DeepFake SecureBank Command Center</span>
          <h1 className="editorial-title">Identity Intelligence</h1>
          <p className="editorial-subtitle">
            Real-time KYC verification telemetry, system readiness, and persisted policy decisions.
          </p>
        </div>
        <Link to="/sessions/new" className="btn btn-primary">
          + New Verification Session
        </Link>
      </div>

      {error && (
        <div className="alert alert-error" role="alert">
          {error}
        </div>
      )}

      {loading ? (
        <div className="card" role="status" aria-live="polite">
          <span className="tech-label">Synchronizing Telemetry</span>
          <p className="muted" style={{ margin: "0.35rem 0 0" }}>Loading dashboard...</p>
          <div className="progress-track">
            <div className="progress-bar-indeterminate" />
          </div>
        </div>
      ) : (
        <>
          <div className="grid-3-command">
            {/* Left Column: System Readiness & Capabilities */}
            <section className="card" aria-labelledby="health-heading" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
              <div>
                <span className="tech-label">Infrastructure Probes</span>
                <h2 id="health-heading" className="section-title" style={{ marginTop: "0.35rem" }}>
                  System Readiness
                </h2>

                <div className="module-meta" style={{ marginBottom: "0.75rem" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.4rem" }}>
                    <span>API PROCESS</span>
                    <StatusBadge status={liveness?.status || "unknown"} />
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <span>DATABASE</span>
                    <span>
                      <StatusBadge status={readiness?.database || "unknown"} />{" "}
                      <StatusBadge status={readiness?.status || "unknown"} />
                    </span>
                  </div>
                </div>

                {readiness?.capabilities && (
                  <div className="muted">
                    <p style={{ margin: "0 0 0.45rem" }}>
                      <strong>Core Engines:</strong> Decision ({readiness.capabilities.decision_engine}),
                      Reports ({readiness.capabilities.reports_history})
                    </p>
                    <p style={{ margin: 0 }}>
                      Optional AI Models: Video ({readiness.capabilities.video_model}), Audio (
                      {readiness.capabilities.audio_model}), Liveness ({readiness.capabilities.liveness_model})
                      — <em>experimental / not production-approved</em>.
                    </p>
                  </div>
                )}
              </div>

              <div>
                <hr className="divider-line" />
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <div>
                    <span className="tech-label">Sessions</span>
                    <div style={{ fontSize: "1.45rem", fontWeight: 700 }}>{sessionTotal}</div>
                  </div>
                  <div>
                    <span className="tech-label">Decisions</span>
                    <div style={{ fontSize: "1.45rem", fontWeight: 700 }}>{decisionTotal}</div>
                  </div>
                </div>
              </div>
            </section>

            {/* Center Column: Halftone Identity Visual Panel */}
            <section className="card-light" aria-label="Digital Identity Analysis Visual" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "1rem" }}>
              <HalftoneIdentityVisual label="MULTIMODAL VERIFICATION CORE" />
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
                <div>
                  <span className="tech-label">Abstention-First Policy</span>
                  <div style={{ fontWeight: 700, fontSize: "1rem" }}>
                    Video · Audio · Liveness · Behaviour
                  </div>
                </div>
                <Link to="/sessions/new" className="btn btn-primary">
                  Start KYC Check
                </Link>
              </div>
            </section>

            {/* Right Column: Recent Decisions */}
            <section className="card" aria-labelledby="recent-dec-heading">
              <span className="tech-label">Policy Ledger</span>
              <h2 id="recent-dec-heading" className="section-title" style={{ marginTop: "0.35rem" }}>
                Recent Decisions
              </h2>
              {decisions.length === 0 ? (
                <p className="muted">No authentication decisions recorded yet.</p>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Session</th>
                        <th>Status</th>
                        <th>Score</th>
                      </tr>
                    </thead>
                    <tbody>
                      {decisions.map((d) => (
                        <tr key={d.decision_id}>
                          <td>
                            <Link to={`/sessions/${d.session_id}/report`}>
                              {d.session_reference || d.session_id.slice(0, 8)}
                            </Link>
                          </td>
                          <td>
                            <StatusBadge status={d.decision_status} />
                          </td>
                          <td>
                            {d.is_calibrated && d.risk_score_100 !== null
                              ? `${d.risk_score_100}`
                              : "Uncalibrated (N/A)"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <div style={{ marginTop: "0.85rem" }}>
                <Link to="/decisions" className="btn btn-secondary" style={{ width: "100%" }}>
                  View Decision History
                </Link>
              </div>
            </section>
          </div>

          <section className="card" aria-labelledby="recent-sess-heading">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.75rem" }}>
              <div>
                <span className="tech-label">Active &amp; Completed Workflows</span>
                <h2 id="recent-sess-heading" className="section-title" style={{ margin: "0.2rem 0 0" }}>
                  Recent Verification Sessions
                </h2>
              </div>
              <Link to="/reports" className="btn btn-secondary">
                All Reports
              </Link>
            </div>
            {sessions.length === 0 ? (
              <p className="muted">No verification sessions found. Start a new verification session above.</p>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Reference</th>
                      <th>Type</th>
                      <th>Status</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sessions.map((s) => (
                      <tr key={s.session_id}>
                        <td><code>{s.session_reference}</code></td>
                        <td>{s.verification_type}</td>
                        <td>
                          <StatusBadge status={s.session_status} />
                        </td>
                        <td style={{ display: "flex", gap: "0.5rem" }}>
                          <Link className="btn btn-secondary" to={`/sessions/${s.session_id}`}>
                            Workflow
                          </Link>
                          <Link className="btn btn-secondary" to={`/sessions/${s.session_id}/report`}>
                            Report
                          </Link>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
