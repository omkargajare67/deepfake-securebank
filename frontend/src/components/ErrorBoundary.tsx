import React from "react";
import { Link } from "react-router-dom";

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string | null;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, errorMessage: null };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || "An unexpected rendering error occurred.",
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error("Application rendering error:", error.name, error.message, info.componentStack);
  }

  resetError = (): void => {
    this.setState({ hasError: false, errorMessage: null });
  };

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div className="page-container" style={{ maxWidth: 600, margin: "2rem auto" }}>
          <div className="card" role="alert">
            <span className="tech-label">Runtime Recovery</span>
            <h1 className="editorial-title" style={{ fontSize: "1.9rem", marginTop: "0.35rem" }}>
              Something went wrong
            </h1>
            <p className="muted">
              A rendering error prevented this view from displaying. Your verification session has
              not been modified.
            </p>
            {this.state.errorMessage && (
              <div className="alert alert-error" style={{ marginBottom: "1rem" }}>
                {this.state.errorMessage}
              </div>
            )}
            <Link to="/" className="btn btn-primary" onClick={this.resetError}>
              Return to Dashboard
            </Link>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
