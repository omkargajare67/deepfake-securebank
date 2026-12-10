import React from "react";
import { Link } from "react-router-dom";

export function ErrorPage({
  code = 404,
  title = "Resource Not Found",
  message = "The requested verification resource could not be found.",
}: {
  code?: number;
  title?: string;
  message?: string;
}) {
  return (
    <div className="page-container" style={{ maxWidth: 580, margin: "2.5rem auto" }}>
      <div className="card">
        <span className="tech-label">HTTP {code}</span>
        <h1 className="editorial-title" style={{ fontSize: "2rem", marginTop: "0.35rem" }}>
          {code} — {title}
        </h1>
        <p className="muted" style={{ marginBottom: "1.25rem" }}>
          {message}
        </p>
        <Link to="/" className="btn btn-primary">
          Return to Dashboard
        </Link>
      </div>
    </div>
  );
}
