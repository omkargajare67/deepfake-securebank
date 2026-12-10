import React, { useCallback, useEffect, useRef, useState } from "react";

const REVEAL_AT_MS = 4100;
const TOTAL_ANIMATION_MS = 6300;
const FADE_DURATION_MS = 600;

interface MatrixNode {
  ring: number;
  baseAngle: number;
  radiusRatio: number;
  speed: number;
  digit: string;
  phase: number;
  size: number;
}

function createMatrixSphere(): MatrixNode[] {
  const nodes: MatrixNode[] = [];
  const rings = [
    { r: 0.22, count: 8, size: 11 },
    { r: 0.4, count: 14, size: 10 },
    { r: 0.58, count: 22, size: 9.5 },
    { r: 0.74, count: 28, size: 9 },
    { r: 0.88, count: 34, size: 8 },
  ];
  rings.forEach((ringCfg, rIdx) => {
    for (let i = 0; i < ringCfg.count; i++) {
      nodes.push({
        ring: rIdx,
        baseAngle: (i / ringCfg.count) * Math.PI * 2 + rIdx * 0.35,
        radiusRatio: ringCfg.r,
        speed: (rIdx % 2 === 0 ? 1 : -1) * (0.12 + rIdx * 0.03),
        digit: String((i * 7 + rIdx * 3 + 1) % 10),
        phase: (i * 0.73 + rIdx * 1.1) % (Math.PI * 2),
        size: ringCfg.size,
      });
    }
  });
  return nodes;
}

function easeOutCubic(x: number): number {
  return 1 - Math.pow(1 - Math.max(0, Math.min(1, x)), 3);
}

function easeInOutQuad(x: number): number {
  const c = Math.max(0, Math.min(1, x));
  return c < 0.5 ? 2 * c * c : 1 - Math.pow(-2 * c + 2, 2) / 2;
}

export function StartupSplash({ onComplete }: { onComplete?: () => void }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const emblemRef = useRef<SVGSVGElement | null>(null);
  const [phase, setPhase] = useState<"playing" | "revealing" | "fading" | "done">("playing");
  const fadeTimerRef = useRef<number | null>(null);
  const revealTimerRef = useRef<number | null>(null);
  const endTimerRef = useRef<number | null>(null);

  const finishImmediately = useCallback(() => {
    if (revealTimerRef.current !== null) window.clearTimeout(revealTimerRef.current);
    if (endTimerRef.current !== null) window.clearTimeout(endTimerRef.current);
    if (fadeTimerRef.current !== null) window.clearTimeout(fadeTimerRef.current);
    setPhase("done");
    onComplete?.();
  }, [onComplete]);

  useEffect(() => {
    revealTimerRef.current = window.setTimeout(() => {
      setPhase((prev) => (prev === "playing" ? "revealing" : prev));
    }, REVEAL_AT_MS);

    endTimerRef.current = window.setTimeout(() => {
      setPhase((prev) => {
        if (prev === "done" || prev === "fading") return prev;
        fadeTimerRef.current = window.setTimeout(() => {
          setPhase("done");
          onComplete?.();
        }, FADE_DURATION_MS);
        return "fading";
      });
    }, TOTAL_ANIMATION_MS);

    return () => {
      if (revealTimerRef.current !== null) window.clearTimeout(revealTimerRef.current);
      if (endTimerRef.current !== null) window.clearTimeout(endTimerRef.current);
      if (fadeTimerRef.current !== null) window.clearTimeout(fadeTimerRef.current);
    };
  }, [onComplete]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = canvas.getContext("2d");
    } catch {
      ctx = null;
    }
    if (!ctx) return;

    const nodes = createMatrixSphere();
    const startTime = performance.now();
    let rafId = 0;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(window.innerWidth * dpr);
      canvas.height = Math.floor(window.innerHeight * dpr);
      ctx?.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener("resize", resize);

    const drawFrame = (now: number) => {
      if (!ctx) return;
      const elapsed = now - startTime;
      const t = Math.min(elapsed / TOTAL_ANIMATION_MS, 1);
      const w = window.innerWidth;
      const h = window.innerHeight;
      const baseCx = w / 2;
      const baseCy = h / 2;
      const orbitRadius = Math.min(w, h) * 0.23;

      // Measure emblem center so converging core & flare end right on the logo in front of the name
      let targetX = baseCx;
      let targetY = baseCy;
      if (emblemRef.current) {
        const rect = emblemRef.current.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          targetX = rect.left + rect.width / 2;
          targetY = rect.top + rect.height / 2;
        }
      }

      const converge = t > 0.46 ? easeInOutQuad((t - 0.46) / 0.2) : 0;
      const cx = baseCx + (targetX - baseCx) * converge;
      const cy = baseCy + (targetY - baseCy) * converge;

      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, w, h);

      // Fade out canvas geometry cleanly as the DeepFake SecureBank lockup reveals
      const canvasAlpha = t < 0.63 ? 1 : Math.max(0, 1 - (t - 0.63) / 0.14);

      if (canvasAlpha > 0.01) {
        ctx.save();
        ctx.globalAlpha = canvasAlpha;

        // 1. Volumetric radial starburst rays (strongest at Phase 1 & Phase 3 flash)
        const flashPeak =
          t < 0.22
            ? 1 - t * 1.4
            : t > 0.48 && t < 0.68
              ? Math.sin(((t - 0.48) / 0.2) * Math.PI) * 1.25
              : 0.38;
        const rayCount = 24;
        for (let i = 0; i < rayCount; i++) {
          const ang = (i / rayCount) * Math.PI * 2 + elapsed * 0.00018;
          const rayLen =
            orbitRadius *
            (0.9 + 0.65 * flashPeak) *
            (0.85 + 0.2 * Math.sin(i * 1.7 + elapsed * 0.003));
          const grad = ctx.createLinearGradient(
            cx,
            cy,
            cx + Math.cos(ang) * rayLen,
            cy + Math.sin(ang) * rayLen
          );
          grad.addColorStop(0, `rgba(255, 255, 255, ${0.42 * flashPeak})`);
          grad.addColorStop(0.35, `rgba(225, 238, 255, ${0.14 * flashPeak})`);
          grad.addColorStop(1, "rgba(0, 0, 0, 0)");

          ctx.strokeStyle = grad;
          ctx.lineWidth = i % 3 === 0 ? 3.5 : 1.5;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cx + Math.cos(ang) * rayLen, cy + Math.sin(ang) * rayLen);
          ctx.stroke();
        }

        // 2. Dense circular matrix of glowing digits (Phase 2: ~0.16 -> 0.56)
        const matrixAlpha =
          t < 0.15
            ? 0
            : t < 0.27
              ? easeOutCubic((t - 0.15) / 0.12)
              : t < 0.46
                ? 1
                : Math.max(0, 1 - easeInOutQuad((t - 0.46) / 0.11));

        if (matrixAlpha > 0.01) {
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          const implode = t > 0.45 ? Math.max(0.05, 1 - easeInOutQuad((t - 0.45) / 0.14)) : 1;
          for (const node of nodes) {
            const ang = node.baseAngle + (elapsed / 1000) * node.speed;
            const r = orbitRadius * 0.72 * node.radiusRatio * implode;
            const px = cx + Math.cos(ang) * r;
            const py = cy + Math.sin(ang) * r;
            const twinkle = 0.45 + 0.55 * Math.sin(elapsed * 0.007 + node.phase);
            ctx.font = `700 ${node.size}px "Plus Jakarta Sans", Inter, sans-serif`;
            ctx.fillStyle = `rgba(255, 255, 255, ${matrixAlpha * twinkle * 0.9})`;
            ctx.fillText(node.digit, px, py);
          }
        }

        // 3. Three crisp intersecting atomic orbital ellipses
        const rx = orbitRadius * (1.0 - converge * 0.52);
        const ry = orbitRadius * (0.33 + converge * 0.11);
        const tilts = [Math.PI / 2, Math.PI / 6, -Math.PI / 6];

        ctx.shadowColor = "rgba(255, 255, 255, 0.85)";
        ctx.shadowBlur = 10;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.82)";
        ctx.lineWidth = 1.4;

        tilts.forEach((tilt, idx) => {
          const drawStart = idx * 0.07;
          const drawProg = easeOutCubic((t - drawStart) / 0.22);
          if (drawProg <= 0) return;

          ctx.save();
          ctx.translate(cx, cy);
          ctx.rotate(tilt + (elapsed / 1000) * 0.28 * (idx === 0 ? 1 : idx === 1 ? -0.8 : 0.65));
          ctx.beginPath();
          ctx.ellipse(0, 0, rx, ry, 0, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * drawProg);
          ctx.stroke();
          ctx.restore();
        });

        // 4. Horizontal flare sparkles during Phase 3 convergence (0.48 -> 0.64)
        if (t > 0.48 && t < 0.66) {
          const flareStrength = Math.sin(((t - 0.48) / 0.18) * Math.PI);
          const flareW = orbitRadius * 0.85 * flareStrength;
          const hGrad = ctx.createLinearGradient(cx - flareW, cy, cx + flareW, cy);
          hGrad.addColorStop(0, "rgba(255,255,255,0)");
          hGrad.addColorStop(0.5, `rgba(255,255,255,${0.9 * flareStrength})`);
          hGrad.addColorStop(1, "rgba(255,255,255,0)");
          ctx.strokeStyle = hGrad;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.moveTo(cx - flareW, cy);
          ctx.lineTo(cx + flareW, cy);
          ctx.stroke();
        }

        // 5. Crisp central white core orb
        const coreRadius = 15 + 22 * flashPeak;
        const coreGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, coreRadius * 2.2);
        coreGrad.addColorStop(0, "rgba(255, 255, 255, 1)");
        coreGrad.addColorStop(0.28, "rgba(255, 255, 255, 0.92)");
        coreGrad.addColorStop(0.55, "rgba(215, 232, 255, 0.28)");
        coreGrad.addColorStop(1, "rgba(0, 0, 0, 0)");
        ctx.fillStyle = coreGrad;
        ctx.beginPath();
        ctx.arc(cx, cy, coreRadius * 2.2, 0, Math.PI * 2);
        ctx.fill();

        ctx.restore();
      }

      if (t < 1) {
        rafId = window.requestAnimationFrame(drawFrame);
      }
    };

    rafId = window.requestAnimationFrame(drawFrame);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    };
  }, []);

  if (phase === "done") {
    return null;
  }

  return (
    <div
      className={`startup-splash${phase === "fading" ? " startup-splash-fading" : ""}`}
      data-testid="startup-splash"
      role="dialog"
      aria-modal="true"
      aria-label="DeepFake SecureBank startup animation"
    >
      <canvas ref={canvasRef} className="startup-splash-canvas" aria-hidden="true" />

      <div
        className={`brand-reveal-lockup${
          phase === "revealing" || phase === "fading" ? " brand-reveal-visible" : ""
        }`}
      >
        <svg
          ref={emblemRef}
          className="brand-reveal-emblem"
          viewBox="0 0 120 120"
          width="74"
          height="74"
          aria-hidden="true"
        >
          {/* Crisp geometric orbital crescent + 4-point star emblem matching reference aesthetic */}
          <circle cx="60" cy="60" r="34" fill="none" stroke="#ffffff" strokeWidth="6" />
          <path
            d="M20 82 C12 68, 30 42, 62 28 C84 18, 104 18, 106 27 C108 35, 92 48, 72 56 C92 44, 98 33, 94 28 C89 23, 72 28, 52 40 C30 53, 21 69, 27 78 C32 85, 50 84, 70 74 C49 89, 28 94, 20 82 Z"
            fill="#ffffff"
          />
          <path
            d="M60 33 C62.5 50, 70 57.5, 87 60 C70 62.5, 62.5 70, 60 87 C57.5 70, 50 62.5, 33 60 C50 57.5, 57.5 50, 60 33 Z"
            fill="#ffffff"
          />
        </svg>

        <span className="brand-reveal-wordmark">DeepFake SecureBank</span>
      </div>

      <button
        type="button"
        className="startup-splash-skip"
        onClick={finishImmediately}
      >
        Skip Intro
      </button>
    </div>
  );
}
