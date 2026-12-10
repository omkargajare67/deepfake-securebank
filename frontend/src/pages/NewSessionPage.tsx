import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { apiClient, ApiError } from "../api/client";

export function NewSessionPage() {
  const navigate = useNavigate();
  const [verificationType, setVerificationType] = useState<"multimodal_auth" | "video_kyc">(
    "multimodal_auth"
  );
  const [sessionReference, setSessionReference] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      const created = await apiClient.createSession(verificationType, sessionReference.trim());
      if (!created?.session_id) {
        throw new ApiError("Server returned an invalid session identifier.", 502);
      }
      navigate(`/sessions/${created.session_id}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not create verification session.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="page-container">
      <div>
        <span className="tech-label">KYC Session Initiation</span>
        <h1 className="editorial-title">New Verification Session</h1>
        <p className="editorial-subtitle">
          Initialize a server-tracked verification session before submitting biometric media.
        </p>
      </div>

      <div className="grid-2" style={{ alignItems: "start" }}>
        <div className="card">
          {error && (
            <div className="alert alert-error" role="alert" style={{ marginBottom: "1rem" }}>
              {error}
            </div>
          )}

          <form onSubmit={handleCreate}>
            <div className="form-group">
              <label htmlFor="verification-type">Verification Type</label>
              <select
                id="verification-type"
                value={verificationType}
                onChange={(e) =>
                  setVerificationType(e.target.value as "multimodal_auth" | "video_kyc")
                }
              >
                <option value="multimodal_auth">Multimodal Authentication</option>
                <option value="video_kyc">Video KYC</option>
              </select>
            </div>

            <div className="form-group">
              <label htmlFor="session-ref">Session Reference (Optional)</label>
              <input
                id="session-ref"
                type="text"
                maxLength={128}
                value={sessionReference}
                onChange={(e) => setSessionReference(e.target.value)}
                placeholder="Auto-generated if left blank"
              />
            </div>

            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? "Creating Session..." : "Create Session & Continue"}
            </button>
          </form>
        </div>

        <aside className="card">
          <span className="tech-label">Workflow Protocol</span>
          <h2 className="section-title" style={{ marginTop: "0.35rem" }}>
            Verification Pipeline
          </h2>
          <div className="module-meta" style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
            <div>01. CREATE SERVER SESSION (RBAC SCOPED)</div>
            <div>02. UPLOAD VALIDATED VIDEO &amp; AUDIO</div>
            <div>03. EXECUTE MODALITY &amp; LIVENESS CHECKS</div>
            <div>04. EVALUATE ABSTENTION-FIRST POLICY</div>
            <div>05. INSPECT PERSISTED REPORT &amp; AUDIT TRAIL</div>
          </div>
        </aside>
      </div>
    </div>
  );
}
