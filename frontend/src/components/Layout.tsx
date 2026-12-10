import React from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { EdiBrandMark } from "./EdiBrandMark";

export function Layout({ children }: { children: React.ReactNode }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = async () => {
    await logout();
    navigate("/login", { replace: true });
  };

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <header className="topbar">
        <div className="topbar-inner">
          <Link to="/" className="brand" aria-label="DeepFake SecureBank Home">
            <EdiBrandMark />
          </Link>

          {user && (
            <nav className="nav-links" aria-label="Primary navigation">
              <NavLink to="/" end>
                Dashboard
              </NavLink>
              <NavLink to="/sessions/new">New Verification</NavLink>
              <NavLink to="/decisions">Decision History</NavLink>
              <NavLink to="/reports">Reports</NavLink>
            </nav>
          )}

          {user && (
            <div className="user-controls">
              <span className="user-pill" title={user.email}>
                {user.email} ({user.role})
              </span>
              <button type="button" className="btn btn-secondary" onClick={handleLogout}>
                Sign out
              </button>
            </div>
          )}
        </div>
      </header>

      <div className="experimental-banner" role="note">
        <strong>Experimental AI Notice</strong>
        <span>
          Deepfake, liveness, and fusion signals in DeepFake SecureBank are experimental and uncalibrated.
          Automated approval and rejection are disabled; human review or step-up verification is required.
        </span>
      </div>

      <main id="main-content" className="main-content">
        {children}
      </main>
    </div>
  );
}
