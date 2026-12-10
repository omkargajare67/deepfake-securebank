import React from "react";

const STATUS_CLASS: Record<string, string> = {
  APPROVED: "badge badge-success",
  COMPLETED: "badge badge-success",
  completed: "badge badge-success",
  ready: "badge badge-success",
  connected: "badge badge-success",
  REJECTED: "badge badge-danger",
  FAILED: "badge badge-danger",
  failed: "badge badge-danger",
  unavailable: "badge badge-danger",
  not_ready: "badge badge-danger",
  model_unavailable: "badge badge-danger",
  INCONCLUSIVE_RECORD_CONFLICT: "badge badge-danger",
  ABSTAIN: "badge badge-warning",
  REVIEW_REQUIRED: "badge badge-warning",
  STEP_UP_REQUIRED: "badge badge-warning",
  inconclusive: "badge badge-warning",
  processing: "badge badge-violet",
  NO_DECISION_AVAILABLE: "badge badge-neutral",
  pending: "badge badge-neutral",
};

export function StatusBadge({ status }: { status?: string | null }) {
  const label = status || "UNKNOWN";
  const cls = STATUS_CLASS[label] || "badge badge-neutral";
  return <span className={cls}>{label}</span>;
}
