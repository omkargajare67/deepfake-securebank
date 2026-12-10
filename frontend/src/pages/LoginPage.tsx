import React, { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { ApiError } from "../api/client";
import { EdiBrandMark } from "../components/EdiBrandMark";
import { HalftoneIdentityVisual } from "../components/HalftoneIdentityVisual";
import { useAuth } from "../context/AuthContext";

export function LoginPage() {
  const { login, register } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const from = (location.state as { from?: { pathname?: string } } | null)?.from?.pathname || "/";

  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setInfo(null);
    setSubmitting(true);

    try {
      if (mode === "register") {
        await register(email, password);
        setInfo("Analyst account registered. You may now sign in.");
        setMode("login");
        setPassword("");
      } else {
        await login(email, password);
        navigate(from, { replace: true });
      }
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError("Authentication request failed. Please try again.");
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="split-auth-grid">
      <section className="card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "1.25rem" }}>
        <div>
          <EdiBrandMark />
          <h2 className="editorial-title" style={{ fontSize: "clamp(1.8rem, 3vw, 2.5rem)", marginTop: "1rem" }}>
            Adaptive Identity Security
          </h2>
          <p className="editorial-subtitle">
            Multimodal KYC verification, deepfake detection, liveness checks, and abstention-first
            authentication decisions.
          </p>
        </div>

        <HalftoneIdentityVisual compact label="SECUREBANK BIOMETRIC TELEMETRY" />

        <div className="module-meta">
          IDENTITY · INTELLIGENCE · VERIFICATION · RBAC ENFORCED
        </div>
      </section>

      <section className="card-light" style={{ display: "flex", flexDirection: "column", justifyContent: "center" }}>
        <span className="tech-label">Zero-Trust Operator Access</span>
        <h1 className="editorial-title" style={{ color: "var(--text-dark)", fontSize: "2rem", marginTop: "0.35rem" }}>
          {mode === "login" ? "Operator Sign In" : "Register Analyst Account"}
        </h1>
        <p className="muted" style={{ marginBottom: "1.25rem" }}>
          Authorized DeepFake SecureBank staff access only. Backend RBAC enforces all permissions.
        </p>

        {error && (
          <div className="alert alert-error" role="alert" style={{ marginBottom: "1rem" }}>
            {error}
          </div>
        )}
        {info && (
          <div className="alert alert-info" role="status" style={{ marginBottom: "1rem" }}>
            {info}
          </div>
        )}

        <form onSubmit={handleSubmit}>
          <div className="form-group">
            <label htmlFor="email">Work Email</label>
            <input
              id="email"
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="analyst@securebank.local"
            />
          </div>

          <div className="form-group">
            <label htmlFor="password">Password</label>
            <input
              id="password"
              type="password"
              required
              minLength={mode === "register" ? 12 : 1}
              autoComplete={mode === "login" ? "current-password" : "new-password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
            {mode === "register" && (
              <span className="muted">Minimum 12 characters required by password policy.</span>
            )}
          </div>

          <button type="submit" className="btn btn-primary" disabled={submitting} style={{ width: "100%" }}>
            {submitting
              ? "Please wait..."
              : mode === "login"
                ? "Sign In"
                : "Create Analyst Account"}
          </button>
        </form>

        <div style={{ marginTop: "1.25rem", textAlign: "center" }}>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => {
              setMode(mode === "login" ? "register" : "login");
              setError(null);
              setInfo(null);
            }}
          >
            {mode === "login" ? "Need an analyst account? Register" : "Back to Sign In"}
          </button>
        </div>
      </section>
    </div>
  );
}
