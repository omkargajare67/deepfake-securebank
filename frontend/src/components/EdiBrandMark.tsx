import React from "react";

export function EdiBrandMark({ compact = false }: { compact?: boolean }) {
  return (
    <span className="edi-brand-lockup">
      <svg
        width="26"
        height="26"
        viewBox="0 0 32 32"
        fill="none"
        aria-hidden="true"
        className="edi-brand-svg"
      >
        <polygon
          points="16,2 28,9 28,23 16,30 4,23 4,9"
          stroke="currentColor"
          strokeWidth="2"
          fill="none"
        />
        <rect x="12" y="12" width="8" height="8" rx="1.5" fill="#5B3DF5" />
        <circle cx="16" cy="16" r="1.75" fill="#FFFFFF" />
      </svg>
      <span className="edi-brand-text">DeepFake SecureBank</span>
      {!compact && <span className="edi-brand-sub">IDENTITY INTEL</span>}
    </span>
  );
}
