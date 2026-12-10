import React, { useMemo } from "react";

/**
 * Deterministic halftone dotted facial-identity matrix visual inspired by the
 * editorial AI security reference. Uses pure SVG with zero external assets.
 */
export function HalftoneIdentityVisual({
  compact = false,
  label = "BIOMETRIC IDENTITY MATRIX",
}: {
  compact?: boolean;
  label?: string;
}) {
  const dots = useMemo(() => {
    const cols = 34;
    const rows = 38;
    const items: Array<{ cx: number; cy: number; r: number; fill: string }> = [];

    for (let row = 0; row < rows; row++) {
      for (let col = 0; col < cols; col++) {
        const nx = (col / (cols - 1)) * 2 - 1; // -1..1
        const ny = (row / (rows - 1)) * 2 - 1; // -1..1

        // Head silhouette mask (oval)
        const headDist = (nx * nx) / 0.62 + ((ny + 0.04) * (ny + 0.04)) / 0.85;
        if (headDist > 1.0) continue;

        // Facial shading features: brow, eye sockets, nose bridge, mouth
        const leftEye = Math.hypot(nx + 0.28, ny + 0.16);
        const rightEye = Math.hypot(nx - 0.28, ny + 0.16);
        const browBand = Math.exp(-Math.pow((ny + 0.3) * 7, 2)) * (1 - Math.abs(nx) * 0.6);
        const noseBridge = Math.exp(-Math.pow(nx * 9, 2)) * (ny > -0.18 && ny < 0.24 ? 0.65 : 0);
        const mouthBand = Math.exp(-Math.pow((ny - 0.42) * 10, 2)) * (Math.abs(nx) < 0.3 ? 0.8 : 0);

        let density = 0.32 + (1 - headDist) * 0.28 + browBand * 0.42 + mouthBand * 0.45 - noseBridge * 0.22;
        if (leftEye < 0.16 || rightEye < 0.16) {
          density = leftEye < 0.06 || rightEye < 0.06 ? 0.98 : 0.72;
        }

        const radius = Math.max(0.7, Math.min(3.5, density * 3.3));
        const isVioletHighlight =
          (Math.abs(nx) < 0.12 && Math.abs(ny + 0.05) < 0.12) ||
          (row % 9 === 0 && col % 7 === 0);

        items.push({
          cx: 20 + col * 8.2,
          cy: 16 + row * 8.2,
          r: Number(radius.toFixed(2)),
          fill: isVioletHighlight ? "#5B3DF5" : "#0B0B0F",
        });
      }
    }
    return items;
  }, []);

  return (
    <div className={`halftone-panel${compact ? " halftone-panel-compact" : ""}`}>
      <div className="halftone-meta-row">
        <span className="tech-label">{label}</span>
        <span className="tech-label halftone-status-dot">ACTIVE ANALYSIS SURFACE</span>
      </div>
      <svg
        viewBox="0 0 310 336"
        className="halftone-svg"
        role="img"
        aria-label="Halftone digital identity verification matrix"
      >
        {dots.map((d, idx) => (
          <circle key={idx} cx={d.cx} cy={d.cy} r={d.r} fill={d.fill} />
        ))}
        {/* Minimal geometric scan reticle */}
        <rect
          x="52"
          y="78"
          width="206"
          height="182"
          fill="none"
          stroke="#5B3DF5"
          strokeWidth="1"
          strokeDasharray="4 4"
          opacity="0.55"
        />
      </svg>
    </div>
  );
}
