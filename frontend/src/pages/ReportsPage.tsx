import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiClient, ApiError, isAbortError } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { VerificationSessionItem } from "../types/api";

const PAGE_SIZE = 20;

export function ReportsPage() {
  const [sessions, setSessions] = useState<VerificationSessionItem[]>([]);
  const [total, setTotal] = useState(0);
  const [skip, setSkip] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const res = await apiClient.listSessions(skip, PAGE_SIZE, controller.signal);
        if (controller.signal.aborted) return;
        setSessions(res.items);
        setTotal(res.total);
      } catch (err) {
        if (controller.signal.aborted || isAbortError(err)) return;
        setError(err instanceof ApiError ? err.message : "Failed to load verification reports.");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    load();
    return () => {
      controller.abort();
    };
  }, [skip]);

  return (
    <div className="page-container">
      <div>
        <span className="tech-label">Persisted Verification Records</span>
        <h1 className="editorial-title">Verification Reports</h1>
        <p className="editorial-subtitle">
          Inspect structured session assessment reports, modality evidence, and scoped audit trails.
        </p>
      </div>

      <div className="card">
        {error && (
          <div className="alert alert-error" role="alert" style={{ marginBottom: "1rem" }}>
            {error}
          </div>
        )}

        {loading ? (
          <p className="muted" role="status">
            Loading verification sessions...
          </p>
        ) : sessions.length === 0 ? (
          <p className="muted">No verification sessions found.</p>
        ) : (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Session Reference</th>
                    <th>Verification Type</th>
                    <th>Status</th>
                    <th>Created</th>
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
                      <td>{new Date(s.created_at).toLocaleString()}</td>
                      <td style={{ display: "flex", gap: "0.5rem" }}>
                        <Link className="btn btn-primary" to={`/sessions/${s.session_id}/report`}>
                          Open Report
                        </Link>
                        <Link className="btn btn-secondary" to={`/sessions/${s.session_id}`}>
                          Workflow
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: "1rem" }}>
              <span className="muted">
                Showing {skip + 1}–{Math.min(skip + PAGE_SIZE, total)} of {total}
              </span>
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={skip === 0}
                  onClick={() => setSkip(Math.max(0, skip - PAGE_SIZE))}
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={skip + PAGE_SIZE >= total}
                  onClick={() => setSkip(skip + PAGE_SIZE)}
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
