import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { apiClient, ApiError, isAbortError } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { DecisionHistoryItem } from "../types/api";

const PAGE_SIZE = 20;

export function DecisionsPage() {
  const [items, setItems] = useState<DecisionHistoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [skip, setSkip] = useState(0);
  const [statusFilter, setStatusFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const res = await apiClient.listDecisions(
          {
            decisionStatus: statusFilter || undefined,
            skip,
            limit: PAGE_SIZE,
          },
          controller.signal
        );
        if (controller.signal.aborted) return;
        setItems(res.items);
        setTotal(res.total);
      } catch (err) {
        if (controller.signal.aborted || isAbortError(err)) return;
        setError(err instanceof ApiError ? err.message : "Failed to load decision history.");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    }
    load();
    return () => {
      controller.abort();
    };
  }, [skip, statusFilter]);

  return (
    <div className="page-container">
      <div>
        <span className="tech-label">Policy Audit Ledger</span>
        <h1 className="editorial-title">Authentication Decision History</h1>
        <p className="editorial-subtitle">
          Bounded, newest-first persisted policy decisions scoped to your RBAC permissions.
        </p>
      </div>

      <div className="card">
        <div className="form-group" style={{ maxWidth: 280 }}>
          <label htmlFor="status-filter">Filter by Decision Status</label>
          <select
            id="status-filter"
            value={statusFilter}
            onChange={(e) => {
              setSkip(0);
              setStatusFilter(e.target.value);
            }}
          >
            <option value="">All Statuses</option>
            <option value="ABSTAIN">ABSTAIN</option>
            <option value="REVIEW_REQUIRED">REVIEW_REQUIRED</option>
            <option value="STEP_UP_REQUIRED">STEP_UP_REQUIRED</option>
            <option value="APPROVED">APPROVED</option>
            <option value="REJECTED">REJECTED</option>
          </select>
        </div>

        {error && (
          <div className="alert alert-error" role="alert">
            {error}
          </div>
        )}

        {loading ? (
          <p className="muted" role="status">
            Loading decision history...
          </p>
        ) : items.length === 0 ? (
          <p className="muted">No authentication decisions match the selected filter.</p>
        ) : (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Session</th>
                    <th>Decision Status</th>
                    <th>Next Action</th>
                    <th>Evidence Quality</th>
                    <th>Calibrated Risk</th>
                    <th>Timestamp</th>
                    <th>Report</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((d) => (
                    <tr key={d.decision_id}>
                      <td><code>{d.session_reference || d.session_id.slice(0, 8)}</code></td>
                      <td>
                        <StatusBadge status={d.decision_status} />
                      </td>
                      <td>{d.safe_next_action}</td>
                      <td>{d.evidence_quality}</td>
                      <td>
                        {d.is_calibrated && d.risk_score_100 !== null
                          ? `${d.risk_score_100}`
                          : "Uncalibrated (N/A)"}
                      </td>
                      <td>{new Date(d.created_at).toLocaleString()}</td>
                      <td>
                        <Link className="btn btn-secondary" to={`/sessions/${d.session_id}/report`}>
                          View Report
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
